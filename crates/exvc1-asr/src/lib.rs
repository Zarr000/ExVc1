use ndarray::{Array3, Array4};
use ort::{session::Session, value::Tensor};
use std::path::Path;

#[derive(Debug, thiserror::Error)]
pub enum AsrError {
    #[error("ONNX Runtime error: {0}")]
    Ort(#[from] ort::Error),
    #[error("invalid ASR preset: {0}")]
    InvalidPreset(String),
    #[error("unexpected ASR output shape: {0:?}")]
    UnexpectedShape(Vec<usize>),
}

pub struct AsrSession {
    session: Session,
}

impl AsrSession {
    pub fn load(path: &Path) -> Result<Self, AsrError> {
        let env = ort::init().with_name("exvc1").build()?;
        let session = Session::builder(&env)?.commit_from_file(path)?;
        Ok(Self { session })
    }

    pub fn infer(
        &mut self,
        preset_ms: u32,
        fbanks: &[f32],
        offset: i64,
    ) -> Result<Vec<f32>, AsrError> {
        let (window, req_cache) = match preset_ms {
            80 => (11usize, 4usize),
            160 => (19usize, 8usize),
            other => return Err(AsrError::InvalidPreset(other.to_string())),
        };
        if fbanks.len() != window * 80 {
            return Err(AsrError::UnexpectedShape(vec![fbanks.len()]));
        }
        let fbanks = Array3::from_shape_vec((1, window, 80), fbanks.to_vec())
            .map_err(|error| AsrError::UnexpectedShape(vec![error.to_string().len()]))?;
        let att_cache = Array4::<f32>::zeros((6, 4, req_cache, 128));
        let cnn_cache = Array4::<f32>::zeros((6, 1, 256, 8));

        let outputs = self.session.run(ort::inputs! {
            "fb" => Tensor::from_array(fbanks)?.upcast(),
            "offset" => Tensor::from_array(((), vec![offset]))?.upcast(),
            "req" => Tensor::from_array(((), vec![req_cache as i64]))?.upcast(),
            "att" => Tensor::from_array(att_cache)?.upcast(),
            "cnn" => Tensor::from_array(cnn_cache)?.upcast()
        })?;

        let bn = &outputs["bn"];
        let (shape, data) = bn.try_extract_tensor::<f32>()?;
        let shape = shape.as_ref().to_vec();
        if shape.len() != 3 {
            return Err(AsrError::UnexpectedShape(
                shape.iter().map(|&v| v as usize).collect(),
            ));
        }
        Ok(data.to_vec())
    }
}
