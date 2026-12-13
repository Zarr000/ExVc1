use ndarray::Array3;
use ort::{session::Session, value::Tensor};
use std::path::Path;

#[derive(Debug, thiserror::Error)]
pub enum SpeakerError {
    #[error("ONNX Runtime error: {0}")]
    Ort(#[from] ort::Error),
    #[error("invalid WavLM feature shape: {0}")]
    Shape(String),
}

pub struct EcapaSession {
    session: Session,
}

impl EcapaSession {
    pub fn load(path: &Path) -> Result<Self, SpeakerError> {
        let env = ort::init().with_name("exvc1-speaker").build()?;
        let session = Session::builder(&env)?.commit_from_file(path)?;
        Ok(Self { session })
    }

    pub fn infer(&mut self, features: &[f32], frames: usize) -> Result<Vec<f32>, SpeakerError> {
        if features.len() != 1024 * frames {
            return Err(SpeakerError::Shape(format!(
                "features length {} != {}",
                features.len(),
                1024 * frames
            )));
        }
        let features = Array3::from_shape_vec((1, 1024, frames), features.to_vec())
            .map_err(|error| SpeakerError::Shape(error.to_string()))?;
        let outputs = self.session.run(ort::inputs! {
            "wavlm_features" => Tensor::from_array(features)?.upcast()
        })?;
        let (shape, data) = outputs["speaker_embedding"].try_extract_tensor::<f32>()?;
        if shape.num_elements() != 256 {
            return Err(SpeakerError::Shape(format!(
                "embedding element count {} != 256",
                shape.num_elements()
            )));
        }
        Ok(data.to_vec())
    }
}
