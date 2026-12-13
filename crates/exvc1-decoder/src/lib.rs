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
