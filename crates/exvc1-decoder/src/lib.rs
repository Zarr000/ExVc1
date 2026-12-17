pub mod bn_buffer;
pub mod gtm;
pub mod kv_cache;

#[cfg(test)]
mod b4_parity_tests;

pub use bn_buffer::{
    BnBuffer, BnBufferError, DitPreset, BN_DIM, BN_UP_FRAMES, MAX_COND_WINDOWS_PER_CHUNK,
};
pub use gtm::{GtmKv, GtmWeights, GTM_DIM, GTM_ELEMENTS, GTM_SLOTS};
pub use kv_cache::{
    caps, CacheError, FreshKv, KvCache, KvSnapshot, LayerCache, OdeKvEvaluation, PostStepKv,
    StepState, KV_DEPTH, KV_DIM_HEAD, KV_HEADS, RESET_THRESHOLD, T_P,
};

use ndarray::{Array2, Array3, Array4};
use ort::session::{Session, SessionOutputs};
use ort::value::{DynTensor, Tensor};
use std::path::Path;

#[derive(Debug, thiserror::Error)]
pub enum DecoderError {
    #[error("ONNX Runtime error: {0}")]
    Ort(#[from] ort::Error),
    #[error("failed to read decoder asset: {0}")]
    Io(#[from] std::io::Error),
    #[error("failed to deserialize safetensors checkpoint: {0}")]
    Safetensors(#[from] safetensors::SafeTensorError),
    #[error(transparent)]
    Cache(#[from] CacheError),
    #[error("invalid decoder preset: {0}")]
    InvalidPreset(String),
    #[error("invalid tensor shape: {0}")]
    Shape(String),
    #[error("invalid cache graph contract: {0}")]
    InvalidGraph(String),
    #[error("GTM projection error: {0}")]
    Gtm(String),
}

const CACHE_INPUT_NAMES: [&str; 16] = [
    "x", "t", "r", "cond", "spks", "gtm_k", "gtm_v", "offset", "k1", "v1", "k2", "v2", "k3", "v3",
    "k4", "v4",
];

const CACHE_OUTPUT_NAMES: [&str; 9] = [
    "velocity", "k1_out", "v1_out", "k2_out", "v2_out", "k3_out", "v3_out", "k4_out", "v4_out",
];

fn validate_cache_graph(session: &Session) -> Result<(), DecoderError> {
    if session.inputs().len() != CACHE_INPUT_NAMES.len() {
        return Err(DecoderError::InvalidGraph(format!(
            "cache graph has {} inputs; expected {}",
            session.inputs().len(),
            CACHE_INPUT_NAMES.len()
        )));
    }
    if session.outputs().len() != CACHE_OUTPUT_NAMES.len() {
        return Err(DecoderError::InvalidGraph(format!(
            "cache graph has {} outputs; expected {}",
            session.outputs().len(),
            CACHE_OUTPUT_NAMES.len()
        )));
    }
    for expected in CACHE_INPUT_NAMES {
        if !session
            .inputs()
            .iter()
            .any(|input| input.name() == expected)
        {
            return Err(DecoderError::InvalidGraph(format!(
                "missing cache graph input `{expected}`"
            )));
        }
    }
    for expected in CACHE_OUTPUT_NAMES {
        if !session
            .outputs()
            .iter()
            .any(|output| output.name() == expected)
        {
            return Err(DecoderError::InvalidGraph(format!(
                "missing cache graph output `{expected}`"
            )));
        }
    }
    Ok(())
}

/// One cache-aware DiT evaluation: velocity plus the graph's complete
/// post-step K/V cache for all four layers.
#[derive(Debug, Clone, PartialEq)]
pub struct DitCacheStep {
    pub velocity: Vec<f32>,
    pub cache: PostStepKv,
}

pub struct DitSession {
    session: Session,
}

fn cache_tensor(layer: &LayerCache, values: &[f32]) -> Result<DynTensor, DecoderError> {
    let want = KV_HEADS * layer.frames() * KV_DIM_HEAD;
    if values.len() != want {
        return Err(DecoderError::Shape(format!(
            "cached tensor length {} != {} ({} frames x {} heads x {})",
            values.len(),
            want,
            layer.frames(),
            KV_HEADS,
            KV_DIM_HEAD
        )));
    }
    let array = Array4::from_shape_vec((1, KV_HEADS, layer.frames(), KV_DIM_HEAD), values.to_vec())
        .map_err(|error| DecoderError::Shape(error.to_string()))?;
    Ok(Tensor::from_array(array)?.upcast())
}

fn extract_cache_output(
    outputs: &SessionOutputs<'_>,
    name: &str,
) -> Result<Vec<f32>, DecoderError> {
    let value = outputs
        .get(name)
        .ok_or_else(|| DecoderError::InvalidGraph(format!("missing output `{name}`")))?;
    let (shape, data) = value.try_extract_tensor::<f32>()?;
    if shape.len() != 4
        || shape[0] != 1
        || shape[1] != KV_HEADS as i64
        || shape[2] < 0
        || shape[3] != KV_DIM_HEAD as i64
    {
        return Err(DecoderError::Shape(format!(
            "{name} shape {shape:?} is not [1, {}, frames, {}]",
            KV_HEADS, KV_DIM_HEAD
        )));
    }
    Ok(data.to_vec())
}

impl DitSession {
    pub fn load(path: &Path) -> Result<Self, DecoderError> {
        let env = ort::init().with_name("exvc1-decoder").build()?;
        let session = Session::builder(&env)?.commit_from_file(path)?;
        Ok(Self { session })
    }

    pub fn load_with_environment(
        path: &Path,
        environment: &ort::environment::Environment,
    ) -> Result<Self, DecoderError> {
        let session = Session::builder(environment)?.commit_from_file(path)?;
        Ok(Self { session })
    }

    /// Load a B2-B streaming cache graph (16 inputs, 9 outputs) and verify its
    /// contract up front. The legacy static cache graph and the no-cache graph
    /// are rejected here rather than failing later with a missing binding.
    pub fn load_cached(path: &Path) -> Result<Self, DecoderError> {
        let env = ort::init().with_name("exvc1-decoder").build()?;
        Self::load_cached_with_environment(path, &env)
    }

    pub fn load_cached_with_environment(
        path: &Path,
        environment: &ort::environment::Environment,
    ) -> Result<Self, DecoderError> {
        let session = Session::builder(environment)?.commit_from_file(path)?;
        validate_cache_graph(&session)?;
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

    /// Run one ODE evaluation against the immutable pre-step snapshot.
    ///
    /// The offset and all eight cache inputs come from `snapshot`, so two calls
    /// with the same snapshot see the same cache and RoPE position even after
    /// the first velocity updates `x`. The graph owns concatenation, trimming,
    /// caps, masking, and RoPE; its returned K/V are stored unrotated and
    /// untrimmed by the caller.
    #[allow(clippy::too_many_arguments)]
    pub fn infer_cached(
        &mut self,
        preset_ms: u32,
        x: &[f32],
        t: f32,
        r: f32,
        cond: &[f32],
        spks: &[f32],
        gtm_k: &[f32],
        gtm_v: &[f32],
        snapshot: &KvSnapshot,
    ) -> Result<DitCacheStep, DecoderError> {
        let preset = DitPreset::from_ms(preset_ms)
            .ok_or_else(|| DecoderError::InvalidPreset(preset_ms.to_string()))?;
        if snapshot.preset() != preset {
            return Err(DecoderError::Shape(format!(
                "snapshot preset {:?} != preset_ms {preset_ms}",
                snapshot.preset()
            )));
        }
        let frames = preset.cond_frames();
        if x.len() != frames * 80 {
            return Err(DecoderError::Shape(format!(
                "x length {} != {}",
                x.len(),
                frames * 80
            )));
        }
        if cond.len() != frames * 256 {
            return Err(DecoderError::Shape(format!(
                "cond length {} != {}",
                cond.len(),
                frames * 256
            )));
        }
        if spks.len() != 256 {
            return Err(DecoderError::Shape(format!(
                "spks length {} != 256",
                spks.len()
            )));
        }
        if gtm_k.len() != GTM_ELEMENTS || gtm_v.len() != GTM_ELEMENTS {
            return Err(DecoderError::Shape(format!(
                "GTM K/V lengths ({}, {}) != {GTM_ELEMENTS}",
                gtm_k.len(),
                gtm_v.len()
            )));
        }
        if gtm_k.iter().chain(gtm_v).any(|value| !value.is_finite()) {
            return Err(DecoderError::Shape(
                "GTM K/V contains NaN or infinity".to_string(),
            ));
        }

        let k1 = cache_tensor(snapshot.layer(0), snapshot.layer(0).k())?;
        let v1 = cache_tensor(snapshot.layer(0), snapshot.layer(0).v())?;
        let k2 = cache_tensor(snapshot.layer(1), snapshot.layer(1).k())?;
        let v2 = cache_tensor(snapshot.layer(1), snapshot.layer(1).v())?;
        let k3 = cache_tensor(snapshot.layer(2), snapshot.layer(2).k())?;
        let v3 = cache_tensor(snapshot.layer(2), snapshot.layer(2).v())?;
        let k4 = cache_tensor(snapshot.layer(3), snapshot.layer(3).k())?;
        let v4 = cache_tensor(snapshot.layer(3), snapshot.layer(3).v())?;

        let x = Array3::from_shape_vec((1, frames, 80), x.to_vec())
            .map_err(|error| DecoderError::Shape(error.to_string()))?;
        let cond = Array3::from_shape_vec((1, frames, 256), cond.to_vec())
            .map_err(|error| DecoderError::Shape(error.to_string()))?;
        let spks = Array2::from_shape_vec((1, 256), spks.to_vec())
            .map_err(|error| DecoderError::Shape(error.to_string()))?;
        let gtm_k = Array3::from_shape_vec((1, GTM_SLOTS, GTM_DIM), gtm_k.to_vec())
            .map_err(|error| DecoderError::Shape(error.to_string()))?;
        let gtm_v = Array3::from_shape_vec((1, GTM_SLOTS, GTM_DIM), gtm_v.to_vec())
            .map_err(|error| DecoderError::Shape(error.to_string()))?;

        let outputs = self.session.run(ort::inputs! {
            "x" => Tensor::from_array(x)?.upcast(),
            "t" => Tensor::from_array((vec![1], vec![t]))?.upcast(),
            "r" => Tensor::from_array((vec![1], vec![r]))?.upcast(),
            "cond" => Tensor::from_array(cond)?.upcast(),
            "spks" => Tensor::from_array(spks)?.upcast(),
            "gtm_k" => Tensor::from_array(gtm_k)?.upcast(),
            "gtm_v" => Tensor::from_array(gtm_v)?.upcast(),
            "offset" => Tensor::from_array(((), vec![snapshot.offset()]))?.upcast(),
            "k1" => k1,
            "v1" => v1,
            "k2" => k2,
            "v2" => v2,
            "k3" => k3,
            "v3" => v3,
            "k4" => k4,
            "v4" => v4
        })?;

        let velocity_value = outputs
            .get("velocity")
            .ok_or_else(|| DecoderError::InvalidGraph("missing output `velocity`".to_string()))?;
        let (velocity_shape, velocity_data) = velocity_value.try_extract_tensor::<f32>()?;
        if velocity_shape[..] != [1_i64, frames as i64, 80] {
            return Err(DecoderError::Shape(format!(
                "velocity shape {velocity_shape:?} != [1, {frames}, 80]"
            )));
        }
        let velocity = velocity_data.to_vec();

        let k = vec![
            extract_cache_output(&outputs, "k1_out")?,
            extract_cache_output(&outputs, "k2_out")?,
            extract_cache_output(&outputs, "k3_out")?,
            extract_cache_output(&outputs, "k4_out")?,
        ];
        let v = vec![
            extract_cache_output(&outputs, "v1_out")?,
            extract_cache_output(&outputs, "v2_out")?,
            extract_cache_output(&outputs, "v3_out")?,
            extract_cache_output(&outputs, "v4_out")?,
        ];
        let cache = PostStepKv::from_layers(k, v)?;

        Ok(DitCacheStep { velocity, cache })
    }
}

enum DitKvMode {
    NoCache,
    Cached { gtm_k: Vec<f32>, gtm_v: Vec<f32> },
}

pub struct DitOde {
    session: DitSession,
    preset: DitPreset,
    cache: KvCache,
    mode: DitKvMode,
    noise_cache: Option<Vec<f32>>,
}

impl DitOde {
    fn new(session: DitSession, preset: DitPreset, mode: DitKvMode) -> Self {
        Self {
            session,
            preset,
            cache: KvCache::new(preset),
            mode,
            noise_cache: None,
        }
    }

    pub fn load(path: &Path, preset: DitPreset) -> Result<Self, DecoderError> {
        Ok(Self::new(
            DitSession::load(path)?,
            preset,
            DitKvMode::NoCache,
        ))
    }

    pub fn load_with_environment(
        path: &Path,
        preset: DitPreset,
        environment: &ort::environment::Environment,
    ) -> Result<Self, DecoderError> {
        Ok(Self::new(
            DitSession::load_with_environment(path, environment)?,
            preset,
            DitKvMode::NoCache,
        ))
    }

    /// Load a B2-B cache graph for Option B streaming with precomputed GTM K/V.
    pub fn load_cached(
        path: &Path,
        preset: DitPreset,
        gtm_k: &[f32],
        gtm_v: &[f32],
    ) -> Result<Self, DecoderError> {
        let env = ort::init().with_name("exvc1-decoder").build()?;
        Self::load_cached_with_environment(path, preset, gtm_k, gtm_v, &env)
    }

    pub fn load_cached_with_environment(
        path: &Path,
        preset: DitPreset,
        gtm_k: &[f32],
        gtm_v: &[f32],
        environment: &ort::environment::Environment,
    ) -> Result<Self, DecoderError> {
        let gtm = GtmKv::new(gtm_k.to_vec(), gtm_v.to_vec())?;
        Ok(Self::new(
            DitSession::load_cached_with_environment(path, environment)?,
            preset,
            DitKvMode::Cached {
                gtm_k: gtm.k,
                gtm_v: gtm.v,
            },
        ))
    }

    pub fn preset(&self) -> DitPreset {
        self.preset
    }

    pub fn offset(&self) -> i64 {
        self.cache.offset()
    }

    pub fn has_noise_cache(&self) -> bool {
        self.noise_cache.is_some()
    }

    pub fn kv_cache(&self) -> &KvCache {
        &self.cache
    }

    pub fn uses_kv_cache(&self) -> bool {
        matches!(self.mode, DitKvMode::Cached { .. })
    }

    pub fn reset(&mut self) {
        self.cache.reset();
        self.noise_cache = None;
    }

    pub fn step(
        &mut self,
        cond: &[f32],
        noise: &[f32],
        spks: &[f32],
    ) -> Result<Vec<f32>, DecoderError> {
        let cond_frames = self.preset.cond_frames();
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

        // Upstream order: update the separate 4-frame noise cache, then check
        // and reset the K/V cache and RoPE offset together before snapshotting.
        // Work on a private copy of the state so any failure after validation
        // (for example an ONNX Runtime error in either evaluation) leaves the
        // committed K/V cache, offset, revision, and noise cache untouched.
        let mut x = noise.to_vec();
        if let Some(cache) = &self.noise_cache {
            x[..block_floats].copy_from_slice(cache);
        }
        let next_noise_cache = x[x.len() - block_floats..].to_vec();
        let mut working_cache = self.cache.clone();
        let step = working_cache.begin_step();

        match &self.mode {
            DitKvMode::NoCache => {
                let offset = step.snapshot().offset();
                for eval in 0..2 {
                    let t = if eval == 0 { 1.0 } else { 0.5 };
                    let r = if eval == 0 { 0.5 } else { 0.0 };
                    let velocity =
                        self.session
                            .infer(self.preset.ms(), &x, t, r, cond, spks, offset)?;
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
                working_cache.advance_offset();
            }
            DitKvMode::Cached { gtm_k, gtm_v } => {
                let mut commit_evals = Vec::with_capacity(2);
                for eval in 0..2 {
                    let t = if eval == 0 { 1.0 } else { 0.5 };
                    let r = if eval == 0 { 0.5 } else { 0.0 };
                    let output = self.session.infer_cached(
                        self.preset.ms(),
                        &x,
                        t,
                        r,
                        cond,
                        spks,
                        gtm_k,
                        gtm_v,
                        step.snapshot(),
                    )?;
                    if output.velocity.len() != x.len() {
                        return Err(DecoderError::Shape(format!(
                            "velocity length {} != {}",
                            output.velocity.len(),
                            x.len()
                        )));
                    }
                    for (value, delta) in x.iter_mut().zip(&output.velocity) {
                        *value -= 0.5 * delta;
                    }
                    commit_evals.push(output.cache);
                }
                let evals: [PostStepKv; 2] = commit_evals
                    .try_into()
                    .map_err(|_| DecoderError::Shape("expected two ODE evaluations".to_string()))?;
                working_cache.commit_ode_step(step, &evals)?;
                working_cache.advance_offset();
            }
        }
        self.cache = working_cache;
        self.noise_cache = Some(next_noise_cache);
        Ok(x)
    }
}
