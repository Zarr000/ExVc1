pub const BN_DIM: usize = 256;

pub const BN_UP_FRAMES: usize = 16;

pub const MAX_COND_WINDOWS_PER_CHUNK: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DitPreset {
    Ms40,
    Ms120,
}

impl DitPreset {
    pub const fn from_ms(ms: u32) -> Option<Self> {
        match ms {
            40 => Some(Self::Ms40),
            120 => Some(Self::Ms120),
            _ => None,
        }
    }

    pub const fn ms(self) -> u32 {
        match self {
            Self::Ms40 => 40,
            Self::Ms120 => 120,
        }
    }

    pub const fn chunk_size(self) -> usize {
        match self {
            Self::Ms40 => 4,
            Self::Ms120 => 12,
        }
    }

    pub const fn block_size(self) -> usize {
        4
    }

    pub const fn cond_frames(self) -> usize {
        self.chunk_size() + self.block_size()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum BnBufferError {
    #[error("bn_up must be empty or exactly {expected} floats, got {got}")]
    InvalidChunkLength { got: usize, expected: usize },
}

#[derive(Debug, Clone, PartialEq)]
pub struct BnBuffer {
    preset: DitPreset,
    frames: Vec<f32>,
}

impl BnBuffer {
    pub fn new(preset: DitPreset) -> Self {
        Self {
            preset,
            frames: Vec::new(),
        }
    }

    pub fn preset(&self) -> DitPreset {
        self.preset
    }

    pub fn len(&self) -> usize {
        self.frames.len() / BN_DIM
    }

    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    pub fn as_frames(&self) -> &[f32] {
        &self.frames
    }

    pub fn reset(&mut self) {
        self.frames.clear();
    }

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

    pub fn pop_cond(&mut self, output: &mut Vec<f32>) -> bool {
        let cond_floats = self.preset.cond_frames() * BN_DIM;
        if self.frames.len() < cond_floats {
            return false;
        }

        output.extend_from_slice(&self.frames[..cond_floats]);
        self.frames.drain(..self.preset.chunk_size() * BN_DIM);
        true
    }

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
