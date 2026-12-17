use exvc1_asr::{AsrError, AsrPreset, AsrSession, AsrState, BnInterpolationError, BnInterpolator};
use exvc1_audio::fbank::NUM_MEL_BINS;
use exvc1_audio::{AudioError, FbankStream};
use exvc1_decoder::{
    BnBuffer, BnBufferError, DecoderError, DitOde, DitPreset, GtmWeights, KvCache, BN_DIM,
    BN_UP_FRAMES, MAX_COND_WINDOWS_PER_CHUNK,
};
use std::path::Path;

pub const SPEAKER_DIM: usize = 256;

pub const SAMPLE_CHUNK: usize = 2560;

pub const fn asr_preset_for(preset: DitPreset) -> AsrPreset {
    match preset {
        DitPreset::Ms40 => AsrPreset::Ms80,
        DitPreset::Ms120 => AsrPreset::Ms160,
    }
}

pub const fn dit_graph_file(preset: DitPreset) -> &'static str {
    match preset {
        DitPreset::Ms40 => "dit_40ms_no_cache.onnx",
        DitPreset::Ms120 => "dit_120ms_no_cache.onnx",
    }
}

/// B2-B cache-aware streaming graph. Kept separate from the no-cache graphs;
/// loaders never fall back to the legacy static `dit_40ms_cache.onnx`.
pub const fn dit_cached_graph_file(preset: DitPreset) -> &'static str {
    match preset {
        DitPreset::Ms40 => "dit_40ms_cache_v2.onnx",
        DitPreset::Ms120 => "dit_120ms_cache_v2.onnx",
    }
}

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

#[derive(Debug, Clone, PartialEq)]
pub struct ConditionWindow {
    preset: DitPreset,
    frames: usize,
    values: Vec<f32>,
}

impl ConditionWindow {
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ChunkSummary {
    pub fbank_frames: usize,
    pub asr_calls: usize,
    pub raw_bn_frames: usize,
    pub interpolated_frames: usize,
    pub windows_added: usize,
}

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

        Self::from_parts(preset, asr_preset, asr, dit, speaker)
    }

    /// Load the B3-B streaming cache path: the B2-B cache v2 graph plus the
    /// speaker's precomputed GTM K/V from the manifest-pinned checkpoint.
    ///
    /// The GTM projection runs once at load time and the per-session `KvCache`
    /// lives inside `DitOde`; no cache or GTM state is shared between sessions.
    /// The checkpoint is passed explicitly so this path never guesses an asset
    /// location and fails instead of falling back to the legacy static graph.
    pub fn load_cached(
        onnx_dir: &Path,
        checkpoint: &Path,
        preset: DitPreset,
        speaker: &[f32],
    ) -> Result<Self, VcError> {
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
        let gtm = GtmWeights::load(checkpoint)?.infer(speaker)?;
        let dit = DitOde::load_cached_with_environment(
            &onnx_dir.join(dit_cached_graph_file(preset)),
            preset,
            &gtm.k,
            &gtm.v,
            environment,
        )?;

        Self::from_parts(preset, asr_preset, asr, dit, speaker)
    }

    fn from_parts(
        preset: DitPreset,
        asr_preset: AsrPreset,
        asr: AsrSession,
        dit: DitOde,
        speaker: &[f32],
    ) -> Result<Self, VcError> {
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

    pub fn dit_kv_cache(&self) -> &KvCache {
        self.dit.kv_cache()
    }

    pub fn dit_uses_kv_cache(&self) -> bool {
        self.dit.uses_kv_cache()
    }

    pub fn fbank_pending_samples(&self) -> usize {
        self.fbank.pending_samples()
    }

    pub fn fbank_leftover_frames(&self) -> usize {
        self.fbank_leftover.len() / 80
    }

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
        assert_eq!(
            dit_cached_graph_file(DitPreset::Ms40),
            "dit_40ms_cache_v2.onnx"
        );
        assert_eq!(
            dit_cached_graph_file(DitPreset::Ms120),
            "dit_120ms_cache_v2.onnx"
        );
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
