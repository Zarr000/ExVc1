use ndarray::{Array2, Array3};
use ort::environment::Environment;
use ort::session::builder::{GraphOptimizationLevel, SessionBuilder};
use ort::session::{Session, SessionOutputs};
use ort::value::{Tensor, TensorElementType, ValueType};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

pub const WAVLM_MANIFEST_KEY: &str = "wavlm_ecapa_v1_onnx";
pub const WAVLM_MANIFEST_FILENAME: &str = "../onnx/wavlm_ecapa_v1.onnx";
pub const WAVLM_INPUT_NAME: &str = "wav";
pub const WAVLM_FEATURES_NAME: &str = "wavlm_features";
pub const WAVLM_SPEAKER_EMBEDDING_NAME: &str = "speaker_embedding";
pub const WAVLM_NUM_HIDDEN_STATES: usize = 25;
pub const WAVLM_HIDDEN_DIM: usize = 1024;
pub const WAVLM_SPEAKER_DIM: usize = 256;
/// WavLM-Large feature extractor receptive field: one output frame needs at
/// least this many waveform samples.
pub const WAVLM_RECEPTIVE_FIELD: usize = 400;
/// WavLM-Large feature extractor hop: adjacent frames advance by this many
/// waveform samples.
pub const WAVLM_FRAME_STRIDE: usize = 320;
const HASH_CHUNK_BYTES: usize = 1024 * 1024;

#[derive(Debug, thiserror::Error)]
pub enum SpeakerError {
    #[error("ONNX Runtime error: {0}")]
    Ort(#[from] ort::Error),
    #[error("invalid WavLM feature shape: {0}")]
    Shape(String),
    #[error("asset manifest not found: {path}")]
    ManifestMissing { path: PathBuf },
    #[error("failed to read asset manifest {path}: {source}")]
    ManifestRead {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("invalid asset manifest {path}: {source}")]
    InvalidManifest {
        path: PathBuf,
        source: serde_json::Error,
    },
    #[error("manifest {path} has no `{key}` entry for the WavLM+ECAPA model")]
    MissingManifestEntry { path: PathBuf, key: String },
    #[error("manifest entry `{key}` filename {actual:?} does not match expected {expected:?}")]
    FilenameMismatch {
        key: String,
        expected: String,
        actual: String,
    },
    #[error(
        "WavLM+ECAPA ONNX model not found: {path} (generate it with scripts/export_wavlm_onnx.py from the manifest-pinned source assets)"
    )]
    ModelMissing { path: PathBuf },
    #[error("failed to read WavLM+ECAPA ONNX model {path}: {source}")]
    ModelRead {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error(
        "WavLM+ECAPA ONNX size mismatch for {path}: manifest expects {expected} bytes, file has {actual}"
    )]
    ModelSizeMismatch {
        path: PathBuf,
        expected: u64,
        actual: u64,
    },
    #[error(
        "WavLM+ECAPA ONNX SHA-256 mismatch for {path}: manifest expects {expected}, file has {actual}"
    )]
    ModelHashMismatch {
        path: PathBuf,
        expected: String,
        actual: String,
    },
    #[error("invalid WavLM+ECAPA ONNX graph: {0}")]
    InvalidGraph(String),
    #[error("ONNX Runtime session option error: {0}")]
    SessionOptions(String),
    #[error("invalid waveform: {0}")]
    InvalidWaveform(String),
    #[error("waveform contains non-finite value at index {index}: {value}")]
    NonFiniteInput { index: usize, value: f32 },
    #[error("missing ONNX output `{0}`")]
    MissingOutput(String),
    #[error("unexpected ONNX output shape for `{name}`: got {actual:?}, expected {expected}")]
    OutputShape {
        name: String,
        expected: String,
        actual: Vec<i64>,
    },
    #[error("ONNX output `{name}` contains non-finite values")]
    NonFiniteOutput { name: String },
}

pub struct EcapaSession {
    session: Session,
}

impl EcapaSession {
    pub fn load(path: &Path) -> Result<Self, SpeakerError> {
        let env = shared_environment()?;
        let session = Session::builder(env)?.commit_from_file(path)?;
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

fn shared_environment() -> Result<&'static Environment, SpeakerError> {
    static ENV: OnceLock<Result<Environment, ort::Error>> = OnceLock::new();
    ENV.get_or_init(|| ort::init().with_name("exvc1-speaker").build())
        .as_ref()
        .map_err(|error| SpeakerError::Ort(ort::Error::new(error.to_string())))
}

/// Return the shared ONNX Runtime environment used by the speaker crate.
pub fn ort_environment() -> Result<&'static Environment, SpeakerError> {
    shared_environment()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WavlmEcapaOptions {
    pub intra_threads: usize,
    pub inter_threads: usize,
}

impl Default for WavlmEcapaOptions {
    fn default() -> Self {
        // Matches the A2 validation configuration: CPUExecutionProvider with
        // 4 intra-op threads and 1 inter-op thread.
        Self {
            intra_threads: 4,
            inter_threads: 1,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedWavlmEcapaModel {
    pub path: PathBuf,
    pub size: u64,
    pub sha256: String,
}

#[derive(Debug, Deserialize)]
struct ManifestDocument {
    assets: HashMap<String, ManifestEntry>,
}

#[derive(Debug, Deserialize)]
struct ManifestEntry {
    filename: String,
    size: u64,
    sha256: String,
}

fn read_manifest(path: &Path) -> Result<ManifestDocument, SpeakerError> {
    if !path.is_file() {
        return Err(SpeakerError::ManifestMissing {
            path: path.to_owned(),
        });
    }
    let bytes = fs::read(path).map_err(|source| SpeakerError::ManifestRead {
        path: path.to_owned(),
        source,
    })?;
    serde_json::from_slice(&bytes).map_err(|source| SpeakerError::InvalidManifest {
        path: path.to_owned(),
        source,
    })
}

fn sha256_streaming(path: &Path) -> Result<String, SpeakerError> {
    let mut file = File::open(path).map_err(|source| SpeakerError::ModelRead {
        path: path.to_owned(),
        source,
    })?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0_u8; HASH_CHUNK_BYTES];
    loop {
        let read = file
            .read(&mut buffer)
            .map_err(|source| SpeakerError::ModelRead {
                path: path.to_owned(),
                source,
            })?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(format!("{:X}", hasher.finalize()))
}

/// Verify the manifest-pinned WavLM+ECAPA ONNX artifact by filename, size and
/// streaming SHA-256 without loading the full model into memory.
pub fn verify_wavlm_ecapa_model(
    manifest_path: &Path,
    asset_dir: &Path,
) -> Result<VerifiedWavlmEcapaModel, SpeakerError> {
    let manifest = read_manifest(manifest_path)?;
    let entry = manifest
        .assets
        .get(WAVLM_MANIFEST_KEY)
        .ok_or_else(|| SpeakerError::MissingManifestEntry {
            path: manifest_path.to_owned(),
            key: WAVLM_MANIFEST_KEY.to_owned(),
        })?;
    if entry.filename != WAVLM_MANIFEST_FILENAME {
        return Err(SpeakerError::FilenameMismatch {
            key: WAVLM_MANIFEST_KEY.to_owned(),
            expected: WAVLM_MANIFEST_FILENAME.to_owned(),
            actual: entry.filename.clone(),
        });
    }
    let path = asset_dir.join(&entry.filename);
    if !path.is_file() {
        return Err(SpeakerError::ModelMissing { path });
    }
    let metadata = fs::metadata(&path).map_err(|source| SpeakerError::ModelRead {
        path: path.clone(),
        source,
    })?;
    let actual_size = metadata.len();
    if actual_size != entry.size {
        return Err(SpeakerError::ModelSizeMismatch {
            path,
            expected: entry.size,
            actual: actual_size,
        });
    }
    let actual_sha256 = sha256_streaming(&path)?;
    if !actual_sha256.eq_ignore_ascii_case(&entry.sha256) {
        return Err(SpeakerError::ModelHashMismatch {
            path,
            expected: entry.sha256.clone(),
            actual: actual_sha256,
        });
    }
    Ok(VerifiedWavlmEcapaModel {
        path,
        size: entry.size,
        sha256: actual_sha256,
    })
}

fn apply_session_option(
    result: Result<SessionBuilder, ort::Error<SessionBuilder>>,
    name: &str,
) -> Result<SessionBuilder, SpeakerError> {
    result.map_err(|error| SpeakerError::SessionOptions(format!("{name}: {error}")))
}

fn validate_graph_contract(session: &Session) -> Result<(), SpeakerError> {
    if session.inputs().len() != 1 {
        return Err(SpeakerError::InvalidGraph(format!(
            "expected 1 input, found {}",
            session.inputs().len()
        )));
    }
    let input = &session.inputs()[0];
    if input.name() != WAVLM_INPUT_NAME {
        return Err(SpeakerError::InvalidGraph(format!(
            "input name {:?} != {:?}",
            input.name(),
            WAVLM_INPUT_NAME
        )));
    }
    match input.dtype() {
        ValueType::Tensor {
            ty: TensorElementType::Float32,
            shape,
            ..
        } if shape.len() == 2 && shape[0] == 1 && shape[1] < 0 => {}
        other => {
            return Err(SpeakerError::InvalidGraph(format!(
                "input `{WAVLM_INPUT_NAME}` must be FLOAT32 [1, samples] with dynamic samples, got {other:?}"
            )));
        }
    }

    let expected_outputs = WAVLM_NUM_HIDDEN_STATES + 2;
    if session.outputs().len() != expected_outputs {
        return Err(SpeakerError::InvalidGraph(format!(
            "expected {expected_outputs} outputs, found {}",
            session.outputs().len()
        )));
    }
    for index in 0..WAVLM_NUM_HIDDEN_STATES {
        let name = format!("hidden_state_{index:02}");
        let outlet = &session.outputs()[index];
        if outlet.name() != name {
            return Err(SpeakerError::InvalidGraph(format!(
                "output {index} name {:?} != {name:?}",
                outlet.name()
            )));
        }
        match outlet.dtype() {
            ValueType::Tensor {
                ty: TensorElementType::Float32,
                shape,
                ..
            } if shape.len() == 3
                && shape[0] == 1
                && shape[1] < 0
                && shape[2] == WAVLM_HIDDEN_DIM as i64 => {}
            other => {
                return Err(SpeakerError::InvalidGraph(format!(
                    "output `{name}` must be FLOAT32 [1, frames, {WAVLM_HIDDEN_DIM}] with dynamic frames, got {other:?}"
                )));
            }
        }
    }
    let features = &session.outputs()[WAVLM_NUM_HIDDEN_STATES];
    if features.name() != WAVLM_FEATURES_NAME {
        return Err(SpeakerError::InvalidGraph(format!(
            "output {} name {:?} != {WAVLM_FEATURES_NAME:?}",
            WAVLM_NUM_HIDDEN_STATES,
            features.name()
        )));
    }
    match features.dtype() {
        ValueType::Tensor {
            ty: TensorElementType::Float32,
            shape,
            ..
        } if shape.len() == 3
            && shape[0] == 1
            && shape[1] == WAVLM_HIDDEN_DIM as i64
            && shape[2] < 0 => {}
        other => {
            return Err(SpeakerError::InvalidGraph(format!(
                "output `{WAVLM_FEATURES_NAME}` must be FLOAT32 [1, {WAVLM_HIDDEN_DIM}, frames] with dynamic frames, got {other:?}"
            )));
        }
    }
    let embedding = &session.outputs()[WAVLM_NUM_HIDDEN_STATES + 1];
    if embedding.name() != WAVLM_SPEAKER_EMBEDDING_NAME {
        return Err(SpeakerError::InvalidGraph(format!(
            "output {} name {:?} != {WAVLM_SPEAKER_EMBEDDING_NAME:?}",
            WAVLM_NUM_HIDDEN_STATES + 1,
            embedding.name()
        )));
    }
    match embedding.dtype() {
        ValueType::Tensor {
            ty: TensorElementType::Float32,
            shape,
            ..
        } if shape.len() == 2
            && shape[0] == 1
            && shape[1] == WAVLM_SPEAKER_DIM as i64 => {}
        other => {
            return Err(SpeakerError::InvalidGraph(format!(
                "output `{WAVLM_SPEAKER_EMBEDDING_NAME}` must be FLOAT32 [1, {WAVLM_SPEAKER_DIM}], got {other:?}"
            )));
        }
    }
    Ok(())
}

fn build_session(
    environment: &Environment,
    path: &Path,
    options: WavlmEcapaOptions,
) -> Result<Session, SpeakerError> {
    if options.intra_threads == 0 || options.inter_threads == 0 {
        return Err(SpeakerError::SessionOptions(format!(
            "thread counts must be non-zero (intra_threads={}, inter_threads={})",
            options.intra_threads, options.inter_threads
        )));
    }
    let builder = Session::builder(environment)?;
    let builder = apply_session_option(
        builder.with_optimization_level(GraphOptimizationLevel::All),
        "optimization_level",
    )?;
    let builder = apply_session_option(
        builder.with_intra_threads(options.intra_threads),
        "intra_threads",
    )?;
    let builder = apply_session_option(
        builder.with_inter_threads(options.inter_threads),
        "inter_threads",
    )?;
    let builder = apply_session_option(
        builder.with_parallel_execution(false),
        "parallel_execution",
    )?;
    let mut builder = builder;
    let session = builder.commit_from_file(path)?;
    validate_graph_contract(&session)?;
    Ok(session)
}

#[derive(Debug, Clone, PartialEq)]
pub struct WavlmEcapaOutputs {
    pub frames: usize,
    /// 25 hidden states `[1, frames, 1024]` in upstream hook order.
    pub hidden_states: Vec<Vec<f32>>,
    /// Weighted aggregate before InstanceNorm: `[1, 1024, frames]` row-major.
    pub wavlm_features: Vec<f32>,
    /// Raw `[1, 256]` embedding; no L2 normalization.
    pub speaker_embedding: Vec<f32>,
}

pub struct WavlmEcapaSession {
    session: Session,
}

/// Number of WavLM frames produced for a waveform, or `None` if the waveform
/// is shorter than one feature-extractor receptive field.
pub fn wavlm_frame_count(samples: usize) -> Option<usize> {
    if samples < WAVLM_RECEPTIVE_FIELD {
        None
    } else {
        Some((samples - WAVLM_RECEPTIVE_FIELD) / WAVLM_FRAME_STRIDE + 1)
    }
}

/// Validate the shared Python/Rust waveform contract `[1, samples]` FP32 and
/// return the expected number of WavLM frames.
pub fn validate_wavlm_waveform(waveform: &[f32], shape: &[usize]) -> Result<usize, SpeakerError> {
    if shape.len() != 2 {
        return Err(SpeakerError::InvalidWaveform(format!(
            "shape {shape:?} must have rank 2 as [1, samples]"
        )));
    }
    if shape[0] != 1 {
        return Err(SpeakerError::InvalidWaveform(format!(
            "batch dimension {} != 1 in shape {shape:?}",
            shape[0]
        )));
    }
    let samples = shape[1];
    if samples == 0 || waveform.is_empty() {
        return Err(SpeakerError::InvalidWaveform(
            "waveform is empty; at least one sample is required".to_owned(),
        ));
    }
    if waveform.len() != samples {
        return Err(SpeakerError::InvalidWaveform(format!(
            "waveform contains {} elements but shape {shape:?} declares {samples}",
            waveform.len()
        )));
    }
    if let Some((index, value)) = waveform
        .iter()
        .copied()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(SpeakerError::NonFiniteInput { index, value });
    }
    let frames = wavlm_frame_count(samples).ok_or_else(|| {
        SpeakerError::InvalidWaveform(format!(
            "waveform length {samples} is too short; at least {WAVLM_RECEPTIVE_FIELD} samples are required for one frame"
        ))
    })?;
    Ok(frames)
}

fn extract_checked_output(
    outputs: &SessionOutputs<'_>,
    name: &str,
    expected_shape: &[i64],
) -> Result<Vec<f32>, SpeakerError> {
    let value = outputs
        .get(name)
        .ok_or_else(|| SpeakerError::MissingOutput(name.to_owned()))?;
    let (shape, data) = value.try_extract_tensor::<f32>()?;
    let actual_shape: Vec<i64> = shape.iter().copied().collect();
    if actual_shape != expected_shape {
        return Err(SpeakerError::OutputShape {
            name: name.to_owned(),
            expected: format!("{expected_shape:?}"),
            actual: actual_shape,
        });
    }
    if !data.iter().all(|value| value.is_finite()) {
        return Err(SpeakerError::NonFiniteOutput { name: name.to_owned() });
    }
    Ok(data.to_vec())
}

impl WavlmEcapaSession {
    /// Load the manifest-pinned WavLM+ECAPA ONNX graph using default thread
    /// options after verifying filename, size and SHA-256.
    pub fn load(manifest_path: &Path, asset_dir: &Path) -> Result<Self, SpeakerError> {
        Self::load_with_options(manifest_path, asset_dir, WavlmEcapaOptions::default())
    }

    pub fn load_with_options(
        manifest_path: &Path,
        asset_dir: &Path,
        options: WavlmEcapaOptions,
    ) -> Result<Self, SpeakerError> {
        let verified = verify_wavlm_ecapa_model(manifest_path, asset_dir)?;
        Self::load_verified(&verified, options)
    }

    pub fn load_verified(
        verified: &VerifiedWavlmEcapaModel,
        options: WavlmEcapaOptions,
    ) -> Result<Self, SpeakerError> {
        let environment = shared_environment()?;
        Self::load_verified_with_environment(verified, options, environment)
    }

    /// Build a session against an externally owned ORT environment, mirroring
    /// the runtime/decoder `load_with_environment` pattern.
    pub fn load_verified_with_environment(
        verified: &VerifiedWavlmEcapaModel,
        options: WavlmEcapaOptions,
        environment: &Environment,
    ) -> Result<Self, SpeakerError> {
        let session = build_session(environment, &verified.path, options)?;
        Ok(Self { session })
    }

    /// Run the WavLM+ECAPA graph on a `[1, samples]` FP32 waveform.
    pub fn infer(&mut self, waveform: &[f32]) -> Result<WavlmEcapaOutputs, SpeakerError> {
        self.infer_shaped(waveform, &[1, waveform.len()])
    }

    /// Shaped entry point that explicitly rejects non-`[1, samples]` input
    /// dimensions before running ONNX Runtime.
    pub fn infer_shaped(
        &mut self,
        waveform: &[f32],
        shape: &[usize],
    ) -> Result<WavlmEcapaOutputs, SpeakerError> {
        let frames = validate_wavlm_waveform(waveform, shape)?;
        let samples = waveform.len();
        let input = Array2::from_shape_vec((1, samples), waveform.to_vec())
            .map_err(|error| SpeakerError::InvalidWaveform(error.to_string()))?;
        let outputs = self.session.run(ort::inputs! {
            WAVLM_INPUT_NAME => Tensor::from_array(input)?.upcast()
        })?;

        let hidden_shape = [1_i64, frames as i64, WAVLM_HIDDEN_DIM as i64];
        let mut hidden_states = Vec::with_capacity(WAVLM_NUM_HIDDEN_STATES);
        for index in 0..WAVLM_NUM_HIDDEN_STATES {
            let name = format!("hidden_state_{index:02}");
            hidden_states.push(extract_checked_output(&outputs, &name, &hidden_shape)?);
        }
        let features_shape = [1_i64, WAVLM_HIDDEN_DIM as i64, frames as i64];
        let wavlm_features = extract_checked_output(
            &outputs,
            WAVLM_FEATURES_NAME,
            &features_shape,
        )?;
        let embedding_shape = [1_i64, WAVLM_SPEAKER_DIM as i64];
        let speaker_embedding = extract_checked_output(
            &outputs,
            WAVLM_SPEAKER_EMBEDDING_NAME,
            &embedding_shape,
        )?;

        Ok(WavlmEcapaOutputs {
            frames,
            hidden_states,
            wavlm_features,
            speaker_embedding,
        })
    }
}
