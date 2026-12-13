pub mod bn_buffer;

pub use bn_buffer::{
    BnBuffer, BnBufferError, DitPreset, BN_DIM, BN_UP_FRAMES, MAX_COND_WINDOWS_PER_CHUNK,
};

use ndarray::{Array2, Array3};
use ort::{session::Session, value::Tensor};
use std::path::Path;

#[derive(Debug, thiserror::Error)]
pub enum DecoderError {
    #[error("ONNX Runtime error: {0}")]
    Ort(#[from] ort::Error),
    #[error("invalid decoder preset: {0}")]
    InvalidPreset(String),
    #[error("invalid tensor shape: {0}")]
    Shape(String),
}

pub struct DitSession {
    session: Session,
}

impl DitSession {
    pub fn load(path: &Path) -> Result<Self, DecoderError> {
        let env = ort::init().with_name("exvc1-decoder").build()?;
        let session = Session::builder(&env)?.commit_from_file(path)?;
        Ok(Self { session })
    }

    /// Loads a DiT graph into an existing ONNX Runtime environment.
    ///
    /// ONNX Runtime allows one environment per process. Callers that also load
    /// another graph (for example the ASR session) must use this constructor with
    /// the shared environment instead of [`DitSession::load`].
    pub fn load_with_environment(
        path: &Path,
        environment: &ort::environment::Environment,
    ) -> Result<Self, DecoderError> {
        let session = Session::builder(environment)?.commit_from_file(path)?;
        Ok(Self { session })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn infer(
        &mut self,
        preset_ms: u32,
        x: &[f32],
        t: f32,
        r: f32,
        cond: &[f32],
        spks: &[f32],
        offset: i64,
    ) -> Result<Vec<f32>, DecoderError> {
        let (frames, cond_frames) = match preset_ms {
            40 => (8usize, 8usize),
            120 => (16usize, 16usize),
            other => return Err(DecoderError::InvalidPreset(other.to_string())),
        };
        if x.len() != frames * 80 {
            return Err(DecoderError::Shape(format!(
                "x length {} != {}",
                x.len(),
                frames * 80
            )));
        }
        if cond.len() != cond_frames * 256 {
            return Err(DecoderError::Shape(format!(
                "cond length {} != {}",
                cond.len(),
                cond_frames * 256
            )));
        }
        if spks.len() != 256 {
            return Err(DecoderError::Shape(format!(
                "spks length {} != 256",
                spks.len()
            )));
        }

        let x = Array3::from_shape_vec((1, frames, 80), x.to_vec())
            .map_err(|error| DecoderError::Shape(error.to_string()))?;
        let cond = Array3::from_shape_vec((1, cond_frames, 256), cond.to_vec())
            .map_err(|error| DecoderError::Shape(error.to_string()))?;
        let spks = Array2::from_shape_vec((1, 256), spks.to_vec())
            .map_err(|error| DecoderError::Shape(error.to_string()))?;

        let outputs = self.session.run(ort::inputs! {
            "x" => Tensor::from_array(x)?.upcast(),
            "t" => Tensor::from_array((vec![1], vec![t]))?.upcast(),
            "r" => Tensor::from_array((vec![1], vec![r]))?.upcast(),
            "cond" => Tensor::from_array(cond)?.upcast(),
            "spks" => Tensor::from_array(spks)?.upcast(),
            "offset" => Tensor::from_array(((), vec![offset]))?.upcast()
        })?;
        let (_, data) = outputs["velocity"].try_extract_tensor::<f32>()?;
        Ok(data.to_vec())
    }
}

/// Runs the upstream two-step DiT ODE for one streaming condition window.
///
/// This is the R1 integration boundary between [`BnBuffer`] and the DiT graph.
/// It deliberately implements only the no-cache graph already present in the
/// repository: no KV cache is created or advanced. The noise-cache and offset
/// state match `run_rt.py::_vc_step`; the caller supplies the raw 80-channel
/// noise draw for each condition window instead of relying on a RNG.
pub struct DitOde {
    session: DitSession,
    preset: DitPreset,
    offset: i64,
    noise_cache: Option<Vec<f32>>,
}

impl DitOde {
    /// Loads a no-cache DiT graph in its own ONNX Runtime environment.
    pub fn load(path: &Path, preset: DitPreset) -> Result<Self, DecoderError> {
        Ok(Self {
            session: DitSession::load(path)?,
            preset,
            offset: 0,
            noise_cache: None,
        })
    }

    /// Loads a no-cache DiT graph into an existing ONNX Runtime environment.
    pub fn load_with_environment(
        path: &Path,
        preset: DitPreset,
        environment: &ort::environment::Environment,
    ) -> Result<Self, DecoderError> {
        Ok(Self {
            session: DitSession::load_with_environment(path, environment)?,
            preset,
            offset: 0,
            noise_cache: None,
        })
    }

    pub fn preset(&self) -> DitPreset {
        self.preset
    }

    /// The DiT offset that will be passed to the next ODE call.
    pub fn offset(&self) -> i64 {
        self.offset
    }

    /// Whether a previous condition window's last `block_size` noise frames are
    /// available to seed the next draw, matching upstream `noise_cache`.
    pub fn has_noise_cache(&self) -> bool {
        self.noise_cache.is_some()
    }

    /// Clears the offset and the noise cache.
    ///
    /// This is not sufficient for a stream reset: the caller must also reset the
    /// ASR, fbank, interpolation and BN-buffer state.
    pub fn reset(&mut self) {
        self.offset = 0;
        self.noise_cache = None;
    }

    /// Runs the two ODE calls for one condition window.
    ///
    /// `cond` is `[cond_frames, 256]`, `noise` is the caller's raw draw for this
    /// window as `[cond_frames, 80]`, and `spks` is `[256]`. Returns the final ODE
    /// state as `[cond_frames, 80]`, row-major.
    ///
    /// Upstream consumes the condition before inference and does not restore it on
    /// failure. This method performs its shape checks before touching the offset or
    /// noise cache, so a rejected call is side-effect free; a failure inside ONNX
    /// Runtime leaves the DiT offset unchanged as well.
    ///
    /// The first `chunk_size` rows of the returned state are the vocoder mel input
    /// (transposed relative to upstream's `[1, 80, chunk_size]`).
    pub fn step(
        &mut self,
        cond: &[f32],
        noise: &[f32],
        spks: &[f32],
    ) -> Result<Vec<f32>, DecoderError> {
        let cond_frames = self.preset.cond_frames();
        let chunk_size = self.preset.chunk_size();
        let block_floats = self.preset.block_size() * 80;

        if cond.len() != cond_frames * 256 {
            return Err(DecoderError::Shape(format!(
                "cond length {} != {} ({} frames x 256)",
                cond.len(),
                cond_frames * 256,
                cond_frames
            )));
        }
        if noise.len() != cond_frames * 80 {
            return Err(DecoderError::Shape(format!(
                "noise length {} != {} ({} frames x 80)",
                noise.len(),
                cond_frames * 80,
                cond_frames
            )));
        }
        if spks.len() != 256 {
            return Err(DecoderError::Shape(format!(
                "spks length {} != 256",
                spks.len()
            )));
        }

        // Upstream `_vc_step`: reset the offset and the KV cache at 4000. This
        // graph has no KV cache, and upstream does not clear `noise_cache` here.
        if self.offset >= 4000 {
            self.offset = 0;
        }

        let mut x = noise.to_vec();
        if let Some(cache) = &self.noise_cache {
            x[..block_floats].copy_from_slice(cache);
        }
        self.noise_cache = Some(x[x.len() - block_floats..].to_vec());

        for step in 0..2 {
            let t = if step == 0 { 1.0 } else { 0.5 };
            let r = if step == 0 { 0.5 } else { 0.0 };
            let velocity =
                self.session
                    .infer(self.preset.ms(), &x, t, r, cond, spks, self.offset)?;
            if velocity.len() != x.len() {
                return Err(DecoderError::Shape(format!(
                    "velocity length {} != {}",
                    velocity.len(),
                    x.len()
                )));
            }
            for (value, delta) in x.iter_mut().zip(&velocity) {
                *value -= 0.5 * delta;
            }
        }

        self.offset += chunk_size as i64;
        Ok(x)
    }
}
