//! Upstream-compatible BN time-axis interpolation.
//!
//! This reproduces the tail of `_encode_chunk` in
//! `upstream/MeanVC2/runtime/run_rt.py` (the BN concatenation and
//! `F.interpolate(..., align_corners=True)` block). One [`BnInterpolator`] owns
//! the previous raw BN frame for one stream:
//!
//! 1. concatenate the raw BN frames of the current chunk;
//! 2. prepend the cached frame when there is one;
//! 3. cache the last raw frame of the combined sequence;
//! 4. linearly interpolate the time axis to 17 points with
//!    `align_corners=True`;
//! 5. drop the first point, leaving exactly [`OUTPUT_FRAMES`] frames.
//!
//! The state is caller-owned and never global. [`BnInterpolator::reset`] is the
//! only operation that clears the cache; errors leave both the cache and the
//! caller's output untouched.
//!
//! # Edge cases (taken from upstream)
//!
//! * No raw frames at all: upstream returns `None` before touching
//!   `encoder_output_cache`, so an empty chunk writes nothing and preserves the
//!   cache.
//! * A combined sequence shorter than two frames: upstream sets
//!   `encoder_output_cache` first and then returns `None`, so the single frame
//!   is cached but no output is produced.
//!
//! # Arithmetic
//!
//! Positions, the fractional weight and the lerp are evaluated in `f32`, in the
//! same order as PyTorch's CPU linear interpolation kernel. This matches the
//! committed goldens bit-for-bit rather than merely within tolerance.

/// Features per BN frame.
pub const BN_FRAME_WIDTH: usize = 256;

/// Frames produced for every eligible chunk (`vc_chunk` upstream).
pub const OUTPUT_FRAMES: usize = 16;

/// Interpolated points on the time axis before the first one is dropped.
const OUTPUT_POINTS: usize = OUTPUT_FRAMES + 1;

/// Errors produced by [`BnInterpolator::process_chunk`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum BnInterpolationError {
    #[error("BN input length {got} is not a whole number of frames of {BN_FRAME_WIDTH} features")]
    RaggedInput { got: usize },
}

/// Per-stream interpolation state: the previous raw BN frame, if any.
///
/// The struct is plain data; none of its methods borrow or mutate global state,
/// so independent streams can hold independent interpolators.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BnInterpolator {
    encoder_output_cache: Option<[f32; BN_FRAME_WIDTH]>,
}

impl BnInterpolator {
    /// Creates an interpolator with no previous frame.
    pub fn new() -> Self {
        Self::default()
    }

    /// Drops the cached previous frame.
    ///
    /// This is the only way the cache returns to its initial state. It is never
    /// called implicitly, including after an error.
    pub fn reset(&mut self) {
        self.encoder_output_cache = None;
    }

    /// Whether a previous raw BN frame is currently cached.
    pub fn has_cached_frame(&self) -> bool {
        self.encoder_output_cache.is_some()
    }

    /// The cached previous raw BN frame, when present.
    pub fn cached_frame(&self) -> Option<&[f32; BN_FRAME_WIDTH]> {
        self.encoder_output_cache.as_ref()
    }

    /// Interpolates one chunk of raw BN frames.
    ///
    /// `bn_frames` is row-major `[N, 256]`: frame-major, 256 features per frame.
    /// `output` is appended to, never replaced, so an empty or single-frame
    /// chunk leaves any existing contents alone. A successful interpolation
    /// appends exactly `16 * 256` values.
    ///
    /// Returns the number of frames appended: [`OUTPUT_FRAMES`] on success, or
    /// `0` when upstream would return `None` (no raw frames, or fewer than two
    /// combined frames).
    ///
    /// A length that is not a multiple of [`BN_FRAME_WIDTH`] is rejected before
    /// the cache or `output` is touched.
    pub fn process_chunk(
        &mut self,
        bn_frames: &[f32],
        output: &mut Vec<f32>,
    ) -> Result<usize, BnInterpolationError> {
        if bn_frames.len() % BN_FRAME_WIDTH != 0 {
            return Err(BnInterpolationError::RaggedInput {
                got: bn_frames.len(),
            });
        }

        let raw_frames = bn_frames.len() / BN_FRAME_WIDTH;
        if raw_frames == 0 {
            // Upstream: `if not bns: return None`, before the cache is read or
            // written. There is nothing to interpolate and nothing to cache.
            return Ok(0);
        }

        // Keep the old cache for interpolation, then replace it with the last
        // raw frame. Upstream concatenates first, caches `bn[:, -1:, :]` of the
        // combined sequence, and only then interpolates; the combined sequence
        // still contains the *old* cached frame at index 0.
        let previous = self.encoder_output_cache;
        let last_raw = (raw_frames - 1) * BN_FRAME_WIDTH;
        let mut last_frame = [0.0; BN_FRAME_WIDTH];
        last_frame.copy_from_slice(&bn_frames[last_raw..last_raw + BN_FRAME_WIDTH]);
        self.encoder_output_cache = Some(last_frame);

        // Upstream: `if bn.shape[1] >= 2: ... else: bn_up = None`. A lone
        // combined frame is cached but emits nothing.
        let combined_frames = raw_frames + usize::from(previous.is_some());
        if combined_frames < 2 {
            return Ok(0);
        }

        // Index `0` of the combined sequence is the previous cached frame when
        // one was present; the rest are the chunk's raw frames.
        let previous_frame = previous.as_ref();
        let frame = |index: usize| -> &[f32] {
            match previous_frame {
                Some(cached) if index == 0 => cached.as_slice(),
                Some(_) => {
                    let start = (index - 1) * BN_FRAME_WIDTH;
                    &bn_frames[start..start + BN_FRAME_WIDTH]
                }
                None => {
                    let start = index * BN_FRAME_WIDTH;
                    &bn_frames[start..start + BN_FRAME_WIDTH]
                }
            }
        };

        // PyTorch `align_corners=True`: scale = (input - 1) / (output - 1),
        // source = scale * output_index, all in the tensor's f32 arithmetic.
        let scale = (combined_frames - 1) as f32 / (OUTPUT_POINTS - 1) as f32;
        output.reserve(OUTPUT_FRAMES * BN_FRAME_WIDTH);
        for point in 1..=OUTPUT_FRAMES {
            let source = scale * point as f32;
            let lower = source.floor() as usize;
            let weight = source - lower as f32;
            let lower_frame = frame(lower);
            let upper_frame = frame((lower + 1).min(combined_frames - 1));
            for feature in 0..BN_FRAME_WIDTH {
                output.push(lower_frame[feature] * (1.0 - weight) + upper_frame[feature] * weight);
            }
        }

        Ok(OUTPUT_FRAMES)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(seed: f32) -> [f32; BN_FRAME_WIDTH] {
        let mut values = [0.0; BN_FRAME_WIDTH];
        for (index, value) in values.iter_mut().enumerate() {
            *value = seed + index as f32 * 0.25;
        }
        values
    }

    fn frame_slice(values: &[[f32; BN_FRAME_WIDTH]]) -> Vec<f32> {
        values.iter().flatten().copied().collect()
    }

    fn max_abs(actual: &[f32], expected: &[f32]) -> f32 {
        assert_eq!(actual.len(), expected.len());
        actual
            .iter()
            .zip(expected)
            .map(|(a, e)| (a - e).abs())
            .fold(0.0, f32::max)
    }

    #[test]
    fn two_frames_produce_sixteen_frames_and_drop_point_zero() {
        let first = frame(1.0);
        let second = frame(2.0);
        let mut interpolator = BnInterpolator::new();
        let mut output = Vec::new();

        let appended = interpolator
            .process_chunk(&frame_slice(&[first, second]), &mut output)
            .expect("two frames are valid");

        assert_eq!(appended, OUTPUT_FRAMES);
        assert_eq!(output.len(), OUTPUT_FRAMES * BN_FRAME_WIDTH);

        // align_corners=True with L=2: output j uses source j/16, and point 0
        // (exactly the first frame) is discarded.
        for point in 1..=OUTPUT_FRAMES {
            let weight = point as f32 / OUTPUT_FRAMES as f32;
            for feature in 0..BN_FRAME_WIDTH {
                let expected = first[feature] * (1.0 - weight) + second[feature] * weight;
                let actual = output[(point - 1) * BN_FRAME_WIDTH + feature];
                assert_eq!(actual, expected, "point {point} feature {feature}");
            }
        }

        // The last emitted point is exactly the second frame.
        assert_eq!(
            &output[(OUTPUT_FRAMES - 1) * BN_FRAME_WIDTH..],
            second.as_slice()
        );
        assert_eq!(interpolator.cached_frame(), Some(&second));
    }

    #[test]
    fn empty_input_is_a_noop() {
        let first = frame(3.0);
        let second = frame(4.0);
        let mut interpolator = BnInterpolator::new();
        let mut output = Vec::new();
        interpolator
            .process_chunk(&frame_slice(&[first, second]), &mut output)
            .unwrap();
        let cached_before = *interpolator.cached_frame().unwrap();
        let output_before = output.clone();

        let appended = interpolator.process_chunk(&[], &mut output).unwrap();

        assert_eq!(appended, 0);
        assert_eq!(output, output_before, "empty input must not rewrite output");
        assert_eq!(interpolator.cached_frame(), Some(&cached_before));
        assert!(interpolator.has_cached_frame());
    }

    #[test]
    fn single_frame_is_cached_without_output() {
        let only = frame(5.0);
        let mut interpolator = BnInterpolator::new();
        let mut output = vec![7.0; 3];

        let appended = interpolator
            .process_chunk(&only, &mut output)
            .expect("one frame is well-formed");

        assert_eq!(appended, 0);
        assert_eq!(output, vec![7.0; 3], "output must not be touched");
        assert_eq!(interpolator.cached_frame(), Some(&only));
    }

    #[test]
    fn cache_is_prepended_to_the_next_chunk() {
        let first = frame(6.0);
        let second = frame(7.0);
        let third = frame(8.0);
        let mut interpolator = BnInterpolator::new();

        let mut first_output = Vec::new();
        interpolator
            .process_chunk(&frame_slice(&[first, second]), &mut first_output)
            .unwrap();
        assert_eq!(interpolator.cached_frame(), Some(&second));

        let mut second_output = Vec::new();
        let appended = interpolator
            .process_chunk(&frame_slice(&[third]), &mut second_output)
            .expect("cache + one raw frame is two combined frames");
        assert_eq!(appended, OUTPUT_FRAMES);
        assert_eq!(second_output.len(), OUTPUT_FRAMES * BN_FRAME_WIDTH);
        assert_eq!(interpolator.cached_frame(), Some(&third));

        // The second chunk interpolates [second, third], not [third, third].
        for point in 1..=OUTPUT_FRAMES {
            let weight = point as f32 / OUTPUT_FRAMES as f32;
            for feature in 0..BN_FRAME_WIDTH {
                let expected = second[feature] * (1.0 - weight) + third[feature] * weight;
                let actual = second_output[(point - 1) * BN_FRAME_WIDTH + feature];
                assert_eq!(actual, expected, "point {point} feature {feature}");
            }
        }
    }

    #[test]
    fn reset_clears_the_cache_and_restores_single_frame_behavior() {
        let first = frame(9.0);
        let second = frame(10.0);
        let mut interpolator = BnInterpolator::new();
        let mut output = Vec::new();
        interpolator
            .process_chunk(&frame_slice(&[first, second]), &mut output)
            .unwrap();
        assert!(interpolator.has_cached_frame());

        interpolator.reset();
        assert!(!interpolator.has_cached_frame());
        assert_eq!(interpolator.cached_frame(), None);

        let mut after_reset = Vec::new();
        let appended = interpolator
            .process_chunk(&second, &mut after_reset)
            .expect("one frame is valid");
        assert_eq!(appended, 0, "without the cache this is one combined frame");
        assert!(after_reset.is_empty());
        assert_eq!(interpolator.cached_frame(), Some(&second));
    }

    #[test]
    fn independent_instances_do_not_share_state() {
        let first = frame(11.0);
        let second = frame(12.0);
        let mut left = BnInterpolator::new();
        let mut right = BnInterpolator::new();
        let mut sink = Vec::new();

        left.process_chunk(&first, &mut sink).unwrap();
        right.process_chunk(&second, &mut sink).unwrap();
        assert_eq!(left.cached_frame(), Some(&first));
        assert_eq!(right.cached_frame(), Some(&second));

        left.reset();
        assert!(!left.has_cached_frame());
        assert_eq!(right.cached_frame(), Some(&second));

        // The cache of `right` must not leak into `left`.
        let mut left_output = Vec::new();
        assert_eq!(left.process_chunk(&second, &mut left_output).unwrap(), 0);
        assert!(left_output.is_empty());

        let mut right_output = Vec::new();
        assert_eq!(
            right.process_chunk(&second, &mut right_output).unwrap(),
            OUTPUT_FRAMES
        );
        assert_eq!(right.cached_frame(), Some(&second));
    }

    #[test]
    fn malformed_lengths_are_rejected_without_side_effects() {
        let cached = frame(13.0);
        let mut interpolator = BnInterpolator::new();
        let mut output = Vec::new();
        interpolator.process_chunk(&cached, &mut output).unwrap();
        let cached_before = *interpolator.cached_frame().unwrap();
        let output_before = output.clone();

        for length in [
            1,
            BN_FRAME_WIDTH - 1,
            BN_FRAME_WIDTH + 1,
            2 * BN_FRAME_WIDTH + 5,
        ] {
            let err = interpolator
                .process_chunk(&vec![0.0; length], &mut output)
                .expect_err("ragged input must be rejected");
            assert_eq!(err, BnInterpolationError::RaggedInput { got: length });
        }

        assert_eq!(interpolator.cached_frame(), Some(&cached_before));
        assert_eq!(
            output, output_before,
            "rejected input must not write output"
        );
    }

    #[test]
    fn repeated_runs_are_bit_identical() {
        let frames = frame_slice(&[frame(14.0), frame(15.0), frame(16.0)]);

        let run = || {
            let mut interpolator = BnInterpolator::new();
            let mut first = Vec::new();
            let mut second = Vec::new();
            interpolator
                .process_chunk(&frames[..2 * BN_FRAME_WIDTH], &mut first)
                .unwrap();
            interpolator
                .process_chunk(&frames[2 * BN_FRAME_WIDTH..], &mut second)
                .unwrap();
            (first, second, *interpolator.cached_frame().unwrap())
        };

        let (first_a, second_a, cache_a) = run();
        let (first_b, second_b, cache_b) = run();
        assert_eq!(first_a, first_b);
        assert_eq!(second_a, second_b);
        assert_eq!(cache_a, cache_b);
        assert_eq!(max_abs(&first_a, &first_b), 0.0);
    }
}
