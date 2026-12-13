//! R1 runtime integration for the native streaming path.
//!
//! One [`VcSession`] owns every per-stream stateful component:
//!
//! ```text
//! scaled samples
//!   -> FbankStream
//!   -> AsrSession + AsrState
//!   -> BnInterpolator
//!   -> BnBuffer
//!   -> ConditionWindow
//!   -> DitOde / DitSession
//! ```
//!
//! The session stops at the DiT boundary. It does not own a vocoder, speaker
//! embedding model, audio device, or KV cache. The caller supplies a speaker
//! embedding at load time and a raw noise draw for each DiT condition window.
//!
//! File mode drains the residual BN buffer with [`VcSession::flush_eof`]. Drop
//! does not flush. Realtime callers must not call `flush_eof`.

use exvc1_asr::{AsrError, AsrPreset, AsrSession, AsrState, BnInterpolationError, BnInterpolator};
use exvc1_audio::fbank::NUM_MEL_BINS;
use exvc1_audio::{AudioError, FbankStream};
use exvc1_decoder::{
    BnBuffer, BnBufferError, DecoderError, DitOde, DitPreset, BN_DIM, BN_UP_FRAMES,
    MAX_COND_WINDOWS_PER_CHUNK,
};
use std::path::Path;

/// Speaker embedding width expected by the DiT graph.
pub const SPEAKER_DIM: usize = 256;

/// Samples in one upstream streaming chunk (160 ms at 16 kHz).
pub const SAMPLE_CHUNK: usize = 2560;

/// Maps a DiT/VC preset to the ASR graph upstream selects for it.
///
/// The 40 ms VC preset uses the 80 ms ASR graph; the 120 ms VC preset uses the
/// 160 ms graph. Never derive this from the ASR enum name alone.
pub const fn asr_preset_for(preset: DitPreset) -> AsrPreset {
    match preset {
        DitPreset::Ms40 => AsrPreset::Ms80,
        DitPreset::Ms120 => AsrPreset::Ms160,
    }
}

/// ONNX file name for a preset's no-cache DiT graph.
pub const fn dit_graph_file(preset: DitPreset) -> &'static str {
    match preset {
        DitPreset::Ms40 => "dit_40ms_no_cache.onnx",
        DitPreset::Ms120 => "dit_120ms_no_cache.onnx",
    }
}

/// Errors from the integrated streaming session.
#[derive(Debug, thiserror::Error)]
pub enum VcError {
    #[error(transparent)]
    Audio(#[from] AudioError),
    #[error(transparent)]
    Asr(#[from] AsrError),
    #[error(transparent)]
    Interpolation(#[from] BnInterpolationError),
    #[error(transparent)]
    Buffer(#[from] BnBufferError),
    #[error(transparent)]
    Decoder(#[from] DecoderError),
    #[error("speaker embedding must be {SPEAKER_DIM} floats, got {got}")]
    InvalidSpeakerLength { got: usize },
    #[error("condition tensor length {got} is not a whole number of {BN_DIM}-float frames")]
    MalformedCondition { got: usize },
    #[error("session preset is {session:?}, but the condition window is {window:?}")]
    PresetMismatch {
        session: DitPreset,
        window: DitPreset,
    },
    #[error("{preset:?} condition window has {got} frames; this path requires {expected}")]
    UnsupportedCondition {
        preset: DitPreset,
        got: usize,
        expected: usize,
    },
    #[error("BN interpolator produced {got} frames; expected 0 or {expected}")]
    UnexpectedInterpolation { got: usize, expected: usize },
}

/// One DiT condition window produced by [`VcSession`].
///
/// Normal windows have exactly [`DitPreset::cond_frames`] frames. A file-mode
/// EOF window can be shorter only if the buffer was in an unusual state that is
/// not reachable through the public 16-frame producer; [`VcSession::vc_step`]
/// rejects such a window explicitly rather than padding or truncating it.
#[derive(Debug, Clone, PartialEq)]
pub struct ConditionWindow {
    preset: DitPreset,
    frames: usize,
    values: Vec<f32>,
}

impl ConditionWindow {
    /// Builds a window from row-major `[frames, 256]` values.
    ///
    /// The length must be a non-zero whole number of BN frames. The frame count
    /// is derived from the length; callers cannot claim a different shape.
    pub fn new(preset: DitPreset, values: Vec<f32>) -> Result<Self, VcError> {
        if values.is_empty() || values.len() % BN_DIM != 0 {
            return Err(VcError::MalformedCondition { got: values.len() });
        }
        let frames = values.len() / BN_DIM;
        Ok(Self {
            preset,
            frames,
            values,
        })
    }

    fn from_parts(preset: DitPreset, values: Vec<f32>) -> Self {
        debug_assert!(!values.is_empty() && values.len() % BN_DIM == 0);
        let frames = values.len() / BN_DIM;
        Self {
            preset,
            frames,
            values,
        }
    }

    pub fn preset(&self) -> DitPreset {
        self.preset
    }

    pub fn frames(&self) -> usize {
        self.frames
    }

    pub fn values(&self) -> &[f32] {
        &self.values
    }

    pub fn into_values(self) -> Vec<f32> {
        self.values
    }
}

/// What one [`VcSession::push_scaled_samples`] call did.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ChunkSummary {
    /// Fbank frames produced by this call.
    pub fbank_frames: usize,
    /// Sliding-window ASR calls performed by this call.
    pub asr_calls: usize,
    /// Raw BN frames appended by those ASR calls.
    pub raw_bn_frames: usize,
    /// Interpolated frames produced (`0` or [`BN_UP_FRAMES`]).
    pub interpolated_frames: usize,
    /// Condition windows appended to the caller's output.
    pub windows_added: usize,
}

/// One per-stream native R1 pipeline.
pub struct VcSession {
    preset: DitPreset,
    asr_preset: AsrPreset,
    fbank: FbankStream,
    fbank_leftover: Vec<f32>,
    asr: AsrSession,
    asr_state: AsrState,
    interpolator: BnInterpolator,
    bn_buffer: BnBuffer,
    dit: DitOde,
    speaker: Vec<f32>,
    fbank_scratch: Vec<f32>,
    sequence_scratch: Vec<f32>,
    raw_bn_scratch: Vec<f32>,
    bn_up_scratch: Vec<f32>,
    cond_scratch: Vec<f32>,
}

impl VcSession {
    /// Loads the ASR and no-cache DiT graphs for `preset`.
    ///
    /// `onnx_dir` is the directory containing `fastu2pp_*.onnx` and
    /// `dit_*_no_cache.onnx` (the repository uses `assets/onnx`). The speaker
    /// embedding must be the 256-float output of the speaker encoder; this R1
    /// session does not run WavLM/ECAPA.
    ///
    /// Both graphs are loaded into the process-wide ONNX Runtime environment so
    /// that a session can coexist with other sessions in the same process.
    pub fn load(onnx_dir: &Path, preset: DitPreset, speaker: &[f32]) -> Result<Self, VcError> {
        if speaker.len() != SPEAKER_DIM {
            return Err(VcError::InvalidSpeakerLength { got: speaker.len() });
        }

        let environment = exvc1_asr::ort_environment()?;
        let asr_preset = asr_preset_for(preset);
        let asr = AsrSession::load_with_environment(
            &onnx_dir.join(asr_preset.graph_file()),
            asr_preset,
            environment,
        )?;
        let dit = DitOde::load_with_environment(
            &onnx_dir.join(dit_graph_file(preset)),
            preset,
            environment,
        )?;

        Ok(Self {
            preset,
            asr_preset,
            fbank: FbankStream::new()?,
            fbank_leftover: Vec::new(),
            asr,
            asr_state: AsrState::new(asr_preset),
            interpolator: BnInterpolator::new(),
            bn_buffer: BnBuffer::new(preset),
            dit,
            speaker: speaker.to_vec(),
            fbank_scratch: Vec::new(),
            sequence_scratch: Vec::new(),
            raw_bn_scratch: Vec::new(),
            bn_up_scratch: Vec::new(),
            cond_scratch: Vec::new(),
        })
    }

    pub fn preset(&self) -> DitPreset {
        self.preset
    }

    pub fn asr_preset(&self) -> AsrPreset {
        self.asr_preset
    }

    pub fn asr_state(&self) -> &AsrState {
        &self.asr_state
    }

    pub fn interpolator(&self) -> &BnInterpolator {
        &self.interpolator
    }

    pub fn bn_buffer(&self) -> &BnBuffer {
        &self.bn_buffer
    }

    pub fn dit_offset(&self) -> i64 {
        self.dit.offset()
    }

    pub fn dit_has_noise_cache(&self) -> bool {
        self.dit.has_noise_cache()
    }

    pub fn fbank_pending_samples(&self) -> usize {
        self.fbank.pending_samples()
    }

    pub fn fbank_leftover_frames(&self) -> usize {
        self.fbank_leftover.len() / 80
    }

    /// Feeds one chunk of x32768-domain samples.
    ///
    /// This method implements the upstream chunk ordering:
    ///
    /// 1. fbank over the carried samples;
    /// 2. return before ASR if fewer than 400 padded samples produced no frame;
    /// 3. ASR over the carried fbank frames;
    /// 4. return before interpolation if the ASR produced no BN frames;
    /// 5. interpolate, append all 16 frames to the BN buffer;
    /// 6. consume at most four normal condition windows.
    ///
    /// Chunk boundaries are part of the upstream contract. Each call performs at
    /// most one 16-frame interpolation, regardless of how many BN frames its ASR
    /// calls produced. The `streaming_v1` fixtures use the 2560-sample file-mode
    /// chunks in [`SAMPLE_CHUNK`]; other sizes are valid for realtime callers but
    /// change interpolation grouping and therefore the condition stream.
    ///
    /// Windows are appended to `windows`, never replaced. A chunk with no new
    /// ASR calls performs no buffer drain, even if the buffer already contains a
    /// ready window. Condition windows are removed from the buffer before the
    /// caller invokes [`VcSession::vc_step`], matching upstream failure semantics.
    pub fn push_scaled_samples(
        &mut self,
        samples: &[f32],
        windows: &mut Vec<ConditionWindow>,
    ) -> Result<ChunkSummary, VcError> {
        self.fbank_scratch.clear();
        let fbank_frames = self
            .fbank
            .push_scaled_samples(samples, &mut self.fbank_scratch)?;

        let mut summary = ChunkSummary {
            fbank_frames,
            ..ChunkSummary::default()
        };

        // Upstream `_encode_chunk` returns before the ASR stage when the padded
        // sample chunk is shorter than one frame. FbankStream produces a frame
        // exactly when that gate is crossed, so no ASR call means no offset
        // change, no frame-cache change, and no buffer drain.
        if fbank_frames == 0 {
            return Ok(summary);
        }

        self.sequence_scratch.clear();
        self.sequence_scratch
            .extend_from_slice(&self.fbank_leftover);
        self.sequence_scratch.extend_from_slice(&self.fbank_scratch);

        self.raw_bn_scratch.clear();
        let chunk = self.asr.push_chunk(
            &mut self.asr_state,
            &self.sequence_scratch,
            &mut self.raw_bn_scratch,
        )?;

        let keep = chunk.frames_remaining * NUM_MEL_BINS;
        self.fbank_leftover.clear();
        self.fbank_leftover
            .extend_from_slice(&self.sequence_scratch[self.sequence_scratch.len() - keep..]);

        summary.asr_calls = chunk.calls;
        summary.raw_bn_frames = chunk.bn_frames;

        if chunk.bn_frames == 0 {
            // Upstream returns `None` here before touching `encoder_output_cache`
            // or the BN buffer.
            return Ok(summary);
        }

        self.bn_up_scratch.clear();
        let interpolated = self
            .interpolator
            .process_chunk(&self.raw_bn_scratch, &mut self.bn_up_scratch)?;
        summary.interpolated_frames = interpolated;

        if interpolated == 0 {
            return Ok(summary);
        }
        if interpolated != BN_UP_FRAMES {
            return Err(VcError::UnexpectedInterpolation {
                got: interpolated,
                expected: BN_UP_FRAMES,
            });
        }

        self.bn_buffer.push_bn_up(&self.bn_up_scratch)?;

        for _ in 0..MAX_COND_WINDOWS_PER_CHUNK {
            self.cond_scratch.clear();
            if !self.bn_buffer.pop_cond(&mut self.cond_scratch) {
                break;
            }
            windows.push(ConditionWindow::from_parts(
                self.preset,
                std::mem::take(&mut self.cond_scratch),
            ));
            summary.windows_added += 1;
        }

        Ok(summary)
    }

    /// Drains the residual BN buffer exactly as upstream `process_file`.
    ///
    /// Returns the number of windows appended. Repeated calls return `0` once
    /// the buffer is empty. This is file-mode only; do not call it from realtime
    /// code, because upstream realtime drops the residual buffer.
    pub fn flush_eof(&mut self, windows: &mut Vec<ConditionWindow>) -> Result<usize, VcError> {
        let mut added = 0;
        loop {
            self.cond_scratch.clear();
            match self.bn_buffer.pop_eof(&mut self.cond_scratch) {
                Some(frames) => {
                    debug_assert_eq!(self.cond_scratch.len(), frames * BN_DIM);
                    windows.push(ConditionWindow::from_parts(
                        self.preset,
                        std::mem::take(&mut self.cond_scratch),
                    ));
                    added += 1;
                }
                None => break,
            }
        }
        Ok(added)
    }

    /// Runs the DiT ODE for one already-consumed condition window.
    ///
    /// `noise` is the caller's raw `[cond_frames, 80]` draw for this window. The
    /// method returns the final ODE state `[cond_frames, 80]`; its first
    /// `chunk_size` rows are the mel input. The `DitOde` noise cache and offset
    /// are advanced exactly as upstream `_vc_step`.
    ///
    /// A window whose frame count is not the preset's normal condition length is
    /// rejected explicitly. The window has already been consumed from the BN
    /// buffer, so an inference failure does not restore it.
    pub fn vc_step(
        &mut self,
        window: &ConditionWindow,
        noise: &[f32],
    ) -> Result<Vec<f32>, VcError> {
        if window.preset() != self.preset {
            return Err(VcError::PresetMismatch {
                session: self.preset,
                window: window.preset(),
            });
        }
        let expected = self.preset.cond_frames();
        if window.frames() != expected {
            return Err(VcError::UnsupportedCondition {
                preset: self.preset,
                got: window.frames(),
                expected,
            });
        }
        Ok(self.dit.step(window.values(), noise, &self.speaker)?)
    }

    /// Resets every stateful component owned by this stream.
    ///
    /// This resets the fbank sample cache, the ASR attention/convolution caches
    /// and offset, the BN interpolation cache, the BN buffer, and the DiT offset
    /// and noise cache. It does not change the preset or speaker embedding.
    pub fn reset(&mut self) {
        self.fbank.reset();
        self.fbank_leftover.clear();
        self.asr_state.reset();
        self.interpolator.reset();
        self.bn_buffer.reset();
        self.dit.reset();
        self.fbank_scratch.clear();
        self.sequence_scratch.clear();
        self.raw_bn_scratch.clear();
        self.bn_up_scratch.clear();
        self.cond_scratch.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preset_mapping_is_explicit() {
        assert_eq!(asr_preset_for(DitPreset::Ms40), AsrPreset::Ms80);
        assert_eq!(asr_preset_for(DitPreset::Ms120), AsrPreset::Ms160);
        assert_eq!(dit_graph_file(DitPreset::Ms40), "dit_40ms_no_cache.onnx");
        assert_eq!(dit_graph_file(DitPreset::Ms120), "dit_120ms_no_cache.onnx");
    }

    #[test]
    fn condition_window_derives_frames_from_length() {
        let window = ConditionWindow::new(DitPreset::Ms40, vec![0.0; 8 * BN_DIM]).unwrap();
        assert_eq!(window.frames(), 8);
        assert_eq!(window.preset(), DitPreset::Ms40);

        assert!(matches!(
            ConditionWindow::new(DitPreset::Ms40, Vec::new()),
            Err(VcError::MalformedCondition { got: 0 })
        ));
        assert!(matches!(
            ConditionWindow::new(DitPreset::Ms40, vec![0.0; BN_DIM + 1]),
            Err(VcError::MalformedCondition { .. })
        ));
    }
}
