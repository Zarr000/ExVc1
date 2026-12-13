//! Native DiT BN buffer.
//!
//! This reproduces the streaming `bn_buffer` from
//! `upstream/MeanVC2/runtime/run_rt.py` without running any DiT inference:
//!
//! * input is one interpolated BN chunk of exactly [`BN_UP_FRAMES`] frames,
//!   each [`BN_DIM`] features (`bn_up`, upstream lines 225-241);
//! * normal consumption appends the chunk, emits condition windows of
//!   `chunk_size + block_size` frames, drops `chunk_size` frames per window and
//!   retains the trailing `block_size` frames as lookahead (upstream lines
//!   324-347);
//! * file-mode EOF edge-replicates the final frame to build the remaining
//!   condition windows (upstream lines 387-412).
//!
//! The buffer stores and copies frames only. It does not run DiT inference,
//! own a KV cache, or flush on drop. The caller must:
//!
//! * call [`BnBuffer::pop_cond`] before invoking DiT inference;
//! * limit normal consumption to [`MAX_COND_WINDOWS_PER_CHUNK`] windows per
//!   pushed chunk;
//! * skip draining when [`BnBuffer::push_bn_up`] returns `0` (upstream's
//!   `bn_up is None` early return);
//! * call [`BnBuffer::pop_eof`] only for file-mode end-of-stream, never from
//!   realtime.
//!
//! One buffer owns one stream; there is no global state.

/// Number of BN features per frame (`bn_dim` in the DiT config).
pub const BN_DIM: usize = 256;

/// Number of interpolated BN frames produced for one eligible chunk.
pub const BN_UP_FRAMES: usize = 16;

/// Upstream `max_steps` in `process_chunk`: the maximum number of condition
/// windows a caller may consume for one pushed chunk.
pub const MAX_COND_WINDOWS_PER_CHUNK: usize = 4;

/// DiT runtime preset. This is deliberately separate from the ASR preset:
/// the 40 ms VC preset uses the 80 ms ASR model, and the 120 ms VC preset uses
/// the 160 ms ASR model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DitPreset {
    /// 40 ms VC chunk: `chunk_size = 4`, `block_size = 4`.
    Ms40,
    /// 120 ms VC chunk: `chunk_size = 12`, `block_size = 4`.
    Ms120,
}

impl DitPreset {
    /// Maps the CLI's millisecond value to a preset.
    pub const fn from_ms(ms: u32) -> Option<Self> {
        match ms {
            40 => Some(Self::Ms40),
            120 => Some(Self::Ms120),
            _ => None,
        }
    }

    /// The preset's millisecond value.
    pub const fn ms(self) -> u32 {
        match self {
            Self::Ms40 => 40,
            Self::Ms120 => 120,
        }
    }

    /// Frames consumed (emitted) per DiT step.
    pub const fn chunk_size(self) -> usize {
        match self {
            Self::Ms40 => 4,
            Self::Ms120 => 12,
        }
    }

    /// Future-context frames retained after each DiT step.
    pub const fn block_size(self) -> usize {
        4
    }

    /// Frames in one condition window: `chunk_size + block_size`.
    pub const fn cond_frames(self) -> usize {
        self.chunk_size() + self.block_size()
    }
}

/// Errors from appending a BN chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum BnBufferError {
    /// A non-empty chunk did not contain exactly [`BN_UP_FRAMES`] frames.
    #[error("bn_up must be empty or exactly {expected} floats, got {got}")]
    InvalidChunkLength { got: usize, expected: usize },
}

/// One stream's DiT lookahead buffer.
///
/// Frames are stored as flat row-major `f32`; [`BnBuffer::len`] reports frames
/// (not floats). The buffer starts empty and is only cleared by
/// [`BnBuffer::reset`], by a successful EOF drain, or by dropping it.
#[derive(Debug, Clone, PartialEq)]
pub struct BnBuffer {
    preset: DitPreset,
    frames: Vec<f32>,
}

impl BnBuffer {
    /// Creates an empty buffer for `preset`.
    pub fn new(preset: DitPreset) -> Self {
        Self {
            preset,
            frames: Vec::new(),
        }
    }

    /// The buffer's preset.
    pub fn preset(&self) -> DitPreset {
        self.preset
    }

    /// Number of buffered frames. Every frame contains [`BN_DIM`] floats.
    pub fn len(&self) -> usize {
        self.frames.len() / BN_DIM
    }

    /// Whether the buffer holds no frames.
    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    /// Flat row-major frame storage. The length is [`BnBuffer::len`] times
    /// [`BN_DIM`].
    pub fn as_frames(&self) -> &[f32] {
        &self.frames
    }

    /// Clears only this buffer. This is not a session reset: ASR state, DiT KV
    /// cache, offsets, noise, and vocoder state must be reset separately.
    pub fn reset(&mut self) {
        self.frames.clear();
    }

    /// Appends one interpolated chunk.
    ///
    /// An empty slice represents upstream `bn_up is None`: it returns `Ok(0)`,
    /// mutates nothing, and the caller must skip normal draining for that
    /// chunk. A non-empty slice must contain exactly
    /// [`BN_UP_FRAMES`] * [`BN_DIM`] floats; it appends all 16 frames and
    /// returns `Ok(16)`.
    ///
    /// Malformed lengths are rejected before any state is modified.
    pub fn push_bn_up(&mut self, bn_up: &[f32]) -> Result<usize, BnBufferError> {
        if bn_up.is_empty() {
            return Ok(0);
        }

        let expected = BN_UP_FRAMES * BN_DIM;
        if bn_up.len() != expected {
            return Err(BnBufferError::InvalidChunkLength {
                got: bn_up.len(),
                expected,
            });
        }

        self.frames.extend_from_slice(bn_up);
        Ok(BN_UP_FRAMES)
    }

    /// Emits one normal condition window.
    ///
    /// Requires at least `chunk_size + block_size` frames. On success it
    /// appends exactly [`DitPreset::cond_frames`] * [`BN_DIM`] floats to
    /// `output`, drops the first `chunk_size` frames, and retains the trailing
    /// `block_size` frames as lookahead.
    ///
    /// Returns `false` and leaves both the buffer and `output` unchanged when
    /// there are not enough frames. Consumption happens here, before the
    /// caller invokes DiT inference, matching upstream failure semantics.
    ///
    /// The caller must stop after [`MAX_COND_WINDOWS_PER_CHUNK`] successful
    /// calls for a single pushed chunk.
    pub fn pop_cond(&mut self, output: &mut Vec<f32>) -> bool {
        let cond_floats = self.preset.cond_frames() * BN_DIM;
        if self.frames.len() < cond_floats {
            return false;
        }

        output.extend_from_slice(&self.frames[..cond_floats]);
        self.frames.drain(..self.preset.chunk_size() * BN_DIM);
        true
    }

    /// Emits one file-mode EOF condition window.
    ///
    /// This reproduces upstream `process_file` lines 387-412 and must not be
    /// called from realtime code. It appends `returned_frame_count *
    /// [`BN_DIM`]` floats to `output` and advances the buffer:
    ///
    /// * `T > chunk_size`: emits the first `chunk_size` frames plus the next
    ///   `min(T - chunk_size, block_size)` frames. This can be shorter than a
    ///   normal condition window when the buffer is in an unusual partial
    ///   state; that short condition is preserved exactly.
    /// * `T == chunk_size`: emits the first `chunk_size` frames plus the last
    ///   frame repeated `block_size` times, then clears the buffer.
    /// * `0 < T < chunk_size`: emits the remaining frames, the last frame
    ///   repeated to fill `chunk_size`, and the last frame repeated
    ///   `block_size` times, then clears the buffer.
    /// * `T == 0`: returns `None` and leaves `output` unchanged.
    ///
    /// Returns the number of frames written, not the number consumed. Call
    /// repeatedly until `None` to drain all remaining windows.
    pub fn pop_eof(&mut self, output: &mut Vec<f32>) -> Option<usize> {
        let chunk_size = self.preset.chunk_size();
        let block_size = self.preset.block_size();
        let frames = self.len();

        if frames == 0 {
            return None;
        }

        if frames >= chunk_size {
            let cur_end = chunk_size * BN_DIM;
            output.extend_from_slice(&self.frames[..cur_end]);

            if frames > chunk_size {
                let future_frames = (frames - chunk_size).min(block_size);
                let future_end = cur_end + future_frames * BN_DIM;
                output.extend_from_slice(&self.frames[cur_end..future_end]);
                self.frames.drain(..cur_end);
                Some(chunk_size + future_frames)
            } else {
                let last_start = cur_end - BN_DIM;
                {
                    let last = &self.frames[last_start..cur_end];
                    for _ in 0..block_size {
                        output.extend_from_slice(last);
                    }
                }
                self.frames.clear();
                Some(chunk_size + block_size)
            }
        } else {
            output.extend_from_slice(&self.frames);
            let last_start = (frames - 1) * BN_DIM;
            {
                let last = &self.frames[last_start..last_start + BN_DIM];
                for _ in 0..(chunk_size - frames) {
                    output.extend_from_slice(last);
                }
                for _ in 0..block_size {
                    output.extend_from_slice(last);
                }
            }
            self.frames.clear();
            Some(chunk_size + block_size)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(value: f32) -> Vec<f32> {
        vec![value; BN_DIM]
    }

    fn assert_frame(slice: &[f32], value: f32) {
        assert_eq!(slice.len(), BN_DIM);
        assert!(
            slice.iter().all(|&sample| sample == value),
            "expected frame value {value}, got {:?}",
            &slice[..4]
        );
    }

    /// The `T > chunk_size && T < cond_frames` EOF branch cannot be reached
    /// through `push_bn_up`, which accepts exactly 16 frames. It is constructed
    /// directly here to prove the short `fut` behavior matches upstream.
    #[test]
    fn eof_short_future_branch_preserves_partial_condition() {
        let mut buffer = BnBuffer::new(DitPreset::Ms120);
        for index in 0..14 {
            buffer.frames.extend_from_slice(&frame(index as f32));
        }
        assert_eq!(buffer.len(), 14);

        let mut output = Vec::new();
        assert_eq!(buffer.pop_eof(&mut output), Some(14));
        assert_eq!(output.len(), 14 * BN_DIM);
        for index in 0..14 {
            assert_frame(&output[index * BN_DIM..(index + 1) * BN_DIM], index as f32);
        }
        assert_eq!(buffer.len(), 2);

        output.clear();
        assert_eq!(buffer.pop_eof(&mut output), Some(16));
        assert_eq!(output.len(), 16 * BN_DIM);
        assert_frame(&output[..BN_DIM], 12.0);
        assert_frame(&output[BN_DIM..2 * BN_DIM], 13.0);
        for index in 2..16 {
            assert_frame(&output[index * BN_DIM..(index + 1) * BN_DIM], 13.0);
        }
        assert!(buffer.is_empty());
        assert_eq!(buffer.pop_eof(&mut output), None);
    }
}
