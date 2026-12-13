//! Stateful Fast-U2++ ASR frontend backed by ONNX Runtime.
//!
//! This reproduces the streaming encoder path of upstream MeanVC2
//! (`upstream/MeanVC2/runtime/run_rt.py::_encode_chunk`, lines 170-242). The
//! recurrent attention and convolution caches produced by one call are the inputs
//! of the next call; they are **never** re-zeroed between calls.
//!
//! # Ownership
//!
//! [`AsrState`] owns the recurrent caches and the offset, and is passed to
//! [`AsrSession::step`] by mutable reference. There is no global state, so any
//! number of independent sessions can run concurrently on separate states.
//!
//! # Preset naming
//!
//! The upstream runtime's `40ms` preset selects the **80 ms** ASR graph and its
//! `120ms` preset selects the **160 ms** graph. [`AsrPreset::Ms80`] and
//! [`AsrPreset::Ms160`] name the graph, not the runtime preset, to keep that
//! distinction unambiguous.
//!
//! # Raw BN contract
//!
//! [`AsrSession::step`] appends `bn_frames * 256` floats in row-major order:
//! frame-major, 256 values per frame, in call order. [`BnInterpolator`] turns
//! those raw frames into the upstream 16-frame per-chunk BN output, including
//! the `encoder_output_cache` transition. DiT-side BN accumulation is
//! deliberately **not** implemented here.

use ort::session::Session;
use ort::value::{Tensor, TensorRef};
use std::path::Path;
use std::sync::OnceLock;

pub mod bn_interp;

pub use bn_interp::{BnInterpolationError, BnInterpolator, BN_FRAME_WIDTH, OUTPUT_FRAMES};

/// ONNX Runtime permits exactly one environment per process. Create it once and
/// share it, so any number of [`AsrSession`]s can coexist.
fn shared_environment() -> Result<&'static ort::environment::Environment, ort::Error> {
    static ENV: OnceLock<Result<ort::environment::Environment, ort::Error>> = OnceLock::new();
    ENV.get_or_init(|| ort::init().with_name("exvc1").build())
        .as_ref()
        .map_err(|error| ort::Error::new(error.to_string()))
}

/// Returns the process-wide ONNX Runtime environment used by this crate.
///
/// ONNX Runtime permits exactly one environment per process. Other crates that
/// need to load a graph into the same process (for example the DiT session) must
/// use this environment rather than calling `ort::init()` themselves.
pub fn ort_environment() -> Result<&'static ort::environment::Environment, AsrError> {
    shared_environment().map_err(AsrError::Ort)
}

/// Number of mel bins in one fbank frame.
const MEL_BINS: usize = 80;
/// Width of one BN frame.
const BN_WIDTH: usize = 256;

/// Which Fast-U2++ graph a session reproduces.
///
/// `Ms80` is the graph upstream selects for its `40ms` runtime preset; `Ms160` is
/// the graph for its `120ms` preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AsrPreset {
    Ms80,
    Ms160,
}

impl AsrPreset {
    /// Fbank frames per sliding window.
    pub const fn window(self) -> usize {
        match self {
            Self::Ms80 => 11,
            Self::Ms160 => 19,
        }
    }

    /// Fbank frames advanced per call.
    pub const fn stride(self) -> usize {
        match self {
            Self::Ms80 => 8,
            Self::Ms160 => 16,
        }
    }

    /// Attention cache frame count (`req`, and also the required `att_frames`).
    pub const fn req_cache(self) -> usize {
        match self {
            Self::Ms80 => 4,
            Self::Ms160 => 8,
        }
    }

    /// Offset at the start of a session.
    pub const fn offset_init(self) -> i64 {
        match self {
            Self::Ms80 => 4,
            Self::Ms160 => 8,
        }
    }

    /// Offset increment applied after every call.
    pub const fn offset_step(self) -> i64 {
        match self {
            Self::Ms80 => 2,
            Self::Ms160 => 4,
        }
    }

    /// BN frames produced by one call.
    pub const fn bn_frames(self) -> usize {
        match self {
            Self::Ms80 => 2,
            Self::Ms160 => 4,
        }
    }

    /// ONNX asset file name for this preset.
    pub const fn graph_file(self) -> &'static str {
        match self {
            Self::Ms80 => "fastu2pp_80ms.onnx",
            Self::Ms160 => "fastu2pp_160ms.onnx",
        }
    }

    /// Floats in one attention cache, `6 * 4 * req * 128`.
    pub const fn att_len(self) -> usize {
        6 * 4 * self.req_cache() * 128
    }

    /// Floats in one convolution cache, `6 * 1 * 256 * 8`.
    pub const fn cnn_len(self) -> usize {
        6 * BN_WIDTH * 8
    }
}

#[derive(Debug, thiserror::Error)]
pub enum AsrError {
    #[error("ONNX Runtime error: {0}")]
    Ort(#[from] ort::Error),
    #[error("invalid ASR preset: {0}")]
    InvalidPreset(String),
    #[error("unexpected ASR output shape: {0:?}")]
    UnexpectedShape(Vec<usize>),
    #[error("fbank input length {got} is not {expected} ({window} frames x {MEL_BINS} bins)")]
    InvalidInputLength {
        got: usize,
        expected: usize,
        window: usize,
    },
    #[error("fbank input length {got} is not a whole number of frames of {MEL_BINS} bins")]
    RaggedInput { got: usize },
    #[error("state belongs to {state:?} but the session is {session:?}")]
    PresetMismatch {
        state: AsrPreset,
        session: AsrPreset,
    },
}

/// Recurrent ASR state.
///
/// Caches start at zero exactly once, in [`AsrState::new`]. After that they carry
/// the model's own outputs from call to call. [`AsrState::reset`] is the only way
/// they return to zero, and it is never called implicitly.
#[derive(Debug, Clone)]
pub struct AsrState {
    preset: AsrPreset,
    att: Vec<f32>,
    cnn: Vec<f32>,
    offset: i64,
}

impl AsrState {
    /// Creates zeroed caches at the preset's initial offset.
    pub fn new(preset: AsrPreset) -> Self {
        Self {
            preset,
            att: vec![0.0; preset.att_len()],
            cnn: vec![0.0; preset.cnn_len()],
            offset: preset.offset_init(),
        }
    }

    /// Restores a state at a previously recorded offset.
    ///
    /// Intended for resuming a checkpointed session. Caches start zeroed, so this
    /// only restores the offset position; the caller is responsible for not using
    /// it to skip calls whose caches would matter.
    pub fn with_offset(preset: AsrPreset, offset: i64) -> Self {
        let mut state = Self::new(preset);
        state.offset = offset;
        state
    }

    pub fn preset(&self) -> AsrPreset {
        self.preset
    }

    /// Current offset, as fed to the model on the next call.
    pub fn offset(&self) -> i64 {
        self.offset
    }

    /// Attention cache, `6 * 4 * req * 128` floats, row-major.
    pub fn attention_cache(&self) -> &[f32] {
        &self.att
    }

    /// Convolution cache, `6 * 1 * 256 * 8` floats, row-major.
    pub fn convolution_cache(&self) -> &[f32] {
        &self.cnn
    }

    /// Restores zeroed caches and the initial offset.
    pub fn reset(&mut self) {
        self.att.fill(0.0);
        self.cnn.fill(0.0);
        self.offset = self.preset.offset_init();
    }
}

/// What one [`AsrSession::push_chunk`] call did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkResult {
    /// Sliding-window ASR calls performed.
    pub calls: usize,
    /// Fbank frames consumed by those calls.
    pub frames_consumed: usize,
    /// Fbank frames the caller must carry into the next chunk.
    pub frames_remaining: usize,
    /// BN frames appended to the output, `calls * preset.bn_frames()`.
    pub bn_frames: usize,
}

pub struct AsrSession {
    session: Session,
    preset: AsrPreset,
}

impl AsrSession {
    pub fn load(path: &Path, preset: AsrPreset) -> Result<Self, AsrError> {
        let env = shared_environment()?;
        let session = Session::builder(env)?.commit_from_file(path)?;
        Ok(Self { session, preset })
    }

    /// Loads an ASR graph into an existing ONNX Runtime environment.
    ///
    /// Use this instead of [`AsrSession::load`] when another graph must be loaded
    /// into the same process.
    pub fn load_with_environment(
        path: &Path,
        preset: AsrPreset,
        environment: &ort::environment::Environment,
    ) -> Result<Self, AsrError> {
        let session = Session::builder(environment)?.commit_from_file(path)?;
        Ok(Self { session, preset })
    }

    pub fn preset(&self) -> AsrPreset {
        self.preset
    }

    /// Runs one sliding-window ASR call and advances the recurrent state.
    ///
    /// `fbanks` must be exactly `window * 80` floats, row-major (frame-major, 80
    /// bins per frame). The BN output (`bn_frames * 256` floats) is appended to
    /// `bn_out` in row-major order.
    ///
    /// Input tensors are fed as borrowed views over the state's cache buffers, so
    /// no input copy is made. The two output caches are copied once into the state
    /// buffers because ONNX Runtime owns its outputs.
    pub fn step(
        &mut self,
        state: &mut AsrState,
        fbanks: &[f32],
        bn_out: &mut Vec<f32>,
    ) -> Result<(), AsrError> {
        if state.preset != self.preset {
            return Err(AsrError::PresetMismatch {
                state: state.preset,
                session: self.preset,
            });
        }
        let window = self.preset.window();
        let expected = window * MEL_BINS;
        if fbanks.len() != expected {
            return Err(AsrError::InvalidInputLength {
                got: fbanks.len(),
                expected,
                window,
            });
        }

        let req = self.preset.req_cache();
        let att_shape = vec![6, 4, req as i64, 128];
        let cnn_shape = vec![6, 1, BN_WIDTH as i64, 8];
        let fb_shape = vec![1, window as i64, MEL_BINS as i64];
        let offset = state.offset;

        let outputs = self.session.run(ort::inputs! {
            "fb" => TensorRef::from_array_view((fb_shape, fbanks))?,
            "offset" => Tensor::from_array(((), vec![offset]))?.upcast(),
            "req" => Tensor::from_array(((), vec![req as i64]))?.upcast(),
            "att" => TensorRef::from_array_view((att_shape, state.att.as_slice()))?,
            "cnn" => TensorRef::from_array_view((cnn_shape, state.cnn.as_slice()))?
        })?;

        let (bn_shape, bn_data) = outputs["bn"].try_extract_tensor::<f32>()?;
        let bn_dims: Vec<usize> = bn_shape.iter().map(|&v| v as usize).collect();
        if bn_dims.len() != 3 || bn_dims[0] != 1 || bn_dims[2] != BN_WIDTH {
            return Err(AsrError::UnexpectedShape(bn_dims));
        }
        if bn_dims[1] != self.preset.bn_frames() {
            return Err(AsrError::UnexpectedShape(bn_dims));
        }
        let bn_len = bn_data.len();
        bn_out.reserve(bn_len);
        bn_out.extend_from_slice(bn_data);

        let (att_shape_out, att_out) = outputs["att_out"].try_extract_tensor::<f32>()?;
        let att_dims: Vec<usize> = att_shape_out.iter().map(|&v| v as usize).collect();
        if att_dims != [6, 4, req, 128] {
            return Err(AsrError::UnexpectedShape(att_dims));
        }
        if att_out.len() != state.att.len() {
            return Err(AsrError::UnexpectedShape(vec![att_out.len()]));
        }
        state.att.copy_from_slice(att_out);

        let (cnn_shape_out, cnn_out) = outputs["cnn_out"].try_extract_tensor::<f32>()?;
        let cnn_dims: Vec<usize> = cnn_shape_out.iter().map(|&v| v as usize).collect();
        if cnn_dims != [6, 1, BN_WIDTH, 8] {
            return Err(AsrError::UnexpectedShape(cnn_dims));
        }
        if cnn_out.len() != state.cnn.len() {
            return Err(AsrError::UnexpectedShape(vec![cnn_out.len()]));
        }
        state.cnn.copy_from_slice(cnn_out);

        state.offset += self.preset.offset_step();
        Ok(())
    }

    /// Processes one audio chunk's worth of fbank frames.
    ///
    /// `frames` is the chronological frame sequence for this chunk, including any
    /// leftover frames the caller carried over, as `frames * 80` row-major floats.
    ///
    /// Ordering matches upstream `_encode_chunk`:
    ///
    /// 1. the offset reset is checked **once**, before the sliding-window loop;
    /// 2. complete windows of `window` frames are consumed, advancing by `stride`;
    /// 3. trailing frames that cannot fill a window are left for the caller.
    ///
    /// The reset is a single `if`, not a loop or a modulo, so an offset far above
    /// the threshold steps down by exactly 4000 once per chunk.
    ///
    /// This function assumes the chunk reached the fbank stage, which is what
    /// upstream requires before it performs the reset. A chunk that upstream would
    /// have rejected earlier (fewer than 400 padded samples) must not be passed in.
    pub fn push_chunk(
        &mut self,
        state: &mut AsrState,
        frames: &[f32],
        bn_out: &mut Vec<f32>,
    ) -> Result<ChunkResult, AsrError> {
        if frames.len() % MEL_BINS != 0 {
            return Err(AsrError::RaggedInput { got: frames.len() });
        }
        let frame_count = frames.len() / MEL_BINS;

        if state.preset != self.preset {
            return Err(AsrError::PresetMismatch {
                state: state.preset,
                session: self.preset,
            });
        }

        // Upstream: `if asr_offset >= 4000: asr_offset = max(req, asr_offset - 4000)`.
        // One `if`, once per chunk, before any call is made.
        if state.offset >= 4000 {
            state.offset = (state.offset - 4000).max(self.preset.req_cache() as i64);
        }

        let window = self.preset.window();
        let stride = self.preset.stride();
        let mut cursor = 0;
        let mut calls = 0;
        while cursor + window <= frame_count {
            let start = cursor * MEL_BINS;
            let end = (cursor + window) * MEL_BINS;
            self.step(state, &frames[start..end], bn_out)?;
            cursor += stride;
            calls += 1;
        }

        Ok(ChunkResult {
            calls,
            frames_consumed: cursor,
            frames_remaining: frame_count - cursor,
            bn_frames: calls * self.preset.bn_frames(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preset_parameters_match_upstream() {
        assert_eq!(AsrPreset::Ms80.window(), 11);
        assert_eq!(AsrPreset::Ms80.stride(), 8);
        assert_eq!(AsrPreset::Ms80.req_cache(), 4);
        assert_eq!(AsrPreset::Ms80.offset_init(), 4);
        assert_eq!(AsrPreset::Ms80.offset_step(), 2);
        assert_eq!(AsrPreset::Ms80.bn_frames(), 2);

        assert_eq!(AsrPreset::Ms160.window(), 19);
        assert_eq!(AsrPreset::Ms160.stride(), 16);
        assert_eq!(AsrPreset::Ms160.req_cache(), 8);
        assert_eq!(AsrPreset::Ms160.offset_init(), 8);
        assert_eq!(AsrPreset::Ms160.offset_step(), 4);
        assert_eq!(AsrPreset::Ms160.bn_frames(), 4);
    }

    #[test]
    fn cache_lengths_match_graph() {
        assert_eq!(AsrPreset::Ms80.att_len(), 6 * 4 * 4 * 128);
        assert_eq!(AsrPreset::Ms160.att_len(), 6 * 4 * 8 * 128);
        assert_eq!(AsrPreset::Ms80.cnn_len(), 6 * 256 * 8);
        assert_eq!(AsrPreset::Ms160.cnn_len(), 6 * 256 * 8);
    }

    #[test]
    fn new_state_is_zeroed_at_initial_offset() {
        for preset in [AsrPreset::Ms80, AsrPreset::Ms160] {
            let state = AsrState::new(preset);
            assert!(state.attention_cache().iter().all(|v| *v == 0.0));
            assert!(state.convolution_cache().iter().all(|v| *v == 0.0));
            assert_eq!(state.offset(), preset.offset_init());
            assert_eq!(state.preset(), preset);
        }
    }

    #[test]
    fn reset_restores_initial_values() {
        let mut state = AsrState::new(AsrPreset::Ms80);
        state.att.fill(1.0);
        state.cnn.fill(2.0);
        state.offset = 999;
        state.reset();
        assert!(state.attention_cache().iter().all(|v| *v == 0.0));
        assert!(state.convolution_cache().iter().all(|v| *v == 0.0));
        assert_eq!(state.offset(), AsrPreset::Ms80.offset_init());
    }
}
