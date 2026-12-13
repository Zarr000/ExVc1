//! Kaldi-compatible log-mel filterbank frontend.
//!
//! This reproduces the upstream MeanVC2 streaming call:
//!
//! ```text
//! kaldi.fbank(wav_t, frame_length=25, frame_shift=10, snip_edges=True,
//!             num_mel_bins=80, energy_floor=0.0, dither=0.0,
//!             sample_frequency=16000)
//! ```
//!
//! (`upstream/MeanVC2/runtime/run_rt.py:182-187`). Every other parameter is a
//! torchaudio default, so the effective configuration is fixed here: Povey window
//! raised to 0.85, pre-emphasis 0.97, per-frame DC removal, 512-point FFT,
//! 20 Hz to Nyquist mel range, power spectrum, natural log, float32 epsilon floor.
//!
//! # Amplitude convention
//!
//! The reference multiplies `soundfile` float32 samples by 32768 before the fbank
//! call. All entry points here take samples **already in that scaled domain** and
//! never rescale. Passing unscaled `[-1, 1]` samples shifts every log-mel value by
//! about 20.8 and is a silent error.
//!
//! This deliberately does not use [`crate::read_mono_16k`]'s scaling: that divides
//! by 32767, while upstream divides by 32768.

use crate::AudioError;
use libm::{cos, log, pow};
use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};
use std::sync::Arc;

/// Samples per analysis frame (25 ms at 16 kHz).
pub const FRAME_LENGTH: usize = 400;
/// Samples between frame starts (10 ms at 16 kHz).
pub const FRAME_SHIFT: usize = 160;
/// FFT length after rounding the frame up to a power of two.
pub const FFT_LENGTH: usize = 512;
/// One-sided spectrum length, `FFT_LENGTH / 2 + 1`.
pub const FFT_BINS: usize = FFT_LENGTH / 2 + 1;
/// Mel bins produced per frame.
pub const NUM_MEL_BINS: usize = 80;
/// Values written per frame: one row of the output, frame-major.
pub const VALUES_PER_FRAME: usize = NUM_MEL_BINS;

/// Explicit 16 kHz fbank configuration.
///
/// Fields are public so a caller can see exactly what is applied, but only the
/// upstream combination is supported. [`FbankConfig::validate`] rejects anything
/// else instead of silently computing a different feature.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FbankConfig {
    pub sample_rate_hz: u32,
    pub frame_length_ms: f32,
    pub frame_shift_ms: f32,
    pub num_mel_bins: usize,
    /// Lower edge of the first mel filter, in Hz.
    pub low_freq_hz: f32,
    /// Upper edge in Hz; a value `<= 0` means "offset from Nyquist", as in Kaldi.
    pub high_freq_hz: f32,
    pub preemphasis: f32,
    pub remove_dc_offset: bool,
    pub dither: f32,
    pub energy_floor: f32,
    pub snip_edges: bool,
    pub round_to_power_of_two: bool,
    pub use_power: bool,
    pub use_log_fbank: bool,
    pub subtract_mean: bool,
    pub use_energy: bool,
}

impl FbankConfig {
    /// The exact upstream configuration.
    pub const fn upstream() -> Self {
        Self {
            sample_rate_hz: 16_000,
            frame_length_ms: 25.0,
            frame_shift_ms: 10.0,
            num_mel_bins: NUM_MEL_BINS,
            low_freq_hz: 20.0,
            high_freq_hz: 0.0,
            preemphasis: 0.97,
            remove_dc_offset: true,
            dither: 0.0,
            energy_floor: 0.0,
            snip_edges: true,
            round_to_power_of_two: true,
            use_power: true,
            use_log_fbank: true,
            subtract_mean: false,
            use_energy: false,
        }
    }

    /// Rejects configurations this implementation does not reproduce exactly.
    ///
    /// Only the upstream path is supported, so an unsupported sample rate is an
    /// error rather than an implicit resample.
    pub fn validate(&self) -> Result<(), AudioError> {
        if self.sample_rate_hz != 16_000 {
            return Err(AudioError::FbankConfig(format!(
                "unsupported sample rate {} Hz; this frontend is 16 kHz only",
                self.sample_rate_hz
            )));
        }
        if self.frame_length_ms != 25.0 {
            return Err(AudioError::FbankConfig(format!(
                "unsupported frame length {} ms; upstream uses 25",
                self.frame_length_ms
            )));
        }
        if self.frame_shift_ms != 10.0 {
            return Err(AudioError::FbankConfig(format!(
                "unsupported frame shift {} ms; upstream uses 10",
                self.frame_shift_ms
            )));
        }
        if self.num_mel_bins != NUM_MEL_BINS {
            return Err(AudioError::FbankConfig(format!(
                "unsupported mel bin count {}; upstream uses {}",
                self.num_mel_bins, NUM_MEL_BINS
            )));
        }
        if self.dither != 0.0 {
            return Err(AudioError::FbankConfig(
                "dither must be 0.0 for deterministic output".to_owned(),
            ));
        }
        if self.energy_floor != 0.0 {
            return Err(AudioError::FbankConfig(
                "energy_floor must be 0.0 for the upstream configuration".to_owned(),
            ));
        }
        if !self.remove_dc_offset || !self.snip_edges || !self.round_to_power_of_two {
            return Err(AudioError::FbankConfig(
                "remove_dc_offset, snip_edges and round_to_power_of_two must all be enabled"
                    .to_owned(),
            ));
        }
        if !self.use_power || !self.use_log_fbank {
            return Err(AudioError::FbankConfig(
                "power spectrum and log filterbank output must both be enabled".to_owned(),
            ));
        }
        if self.subtract_mean || self.use_energy {
            return Err(AudioError::FbankConfig(
                "subtract_mean and use_energy must both be disabled".to_owned(),
            ));
        }
        if !(0.0..=1.0).contains(&self.preemphasis) {
            return Err(AudioError::FbankConfig(format!(
                "pre-emphasis coefficient {} must be in [0, 1]",
                self.preemphasis
            )));
        }
        let nyquist = 0.5 * self.sample_rate_hz as f32;
        let high = if self.high_freq_hz <= 0.0 {
            nyquist
        } else {
            self.high_freq_hz
        };
        if !(0.0 <= self.low_freq_hz && self.low_freq_hz < high && high <= nyquist) {
            return Err(AudioError::FbankConfig(format!(
                "bad mel range: low {} Hz, high {} Hz, Nyquist {} Hz",
                self.low_freq_hz, high, nyquist
            )));
        }
        Ok(())
    }
}

impl Default for FbankConfig {
    fn default() -> Self {
        Self::upstream()
    }
}

/// Reusable per-frame FFT buffers.
///
/// Owned by the caller so that frame processing performs no heap allocation. Create
/// one with [`FbankBank::scratch`].
pub struct FbankScratch {
    spectrum: Vec<Complex<f32>>,
    plan_scratch: Vec<Complex<f32>>,
}

/// Precomputed window, mel filterbank and FFT plan.
///
/// Construction is the expensive step; [`FbankBank::process_frame`] is allocation
/// free. Window and filterbank tables are built in `f64` and stored as `f32`, which
/// measured closer to the torchaudio reference than building them in `f32`.
pub struct FbankBank {
    config: FbankConfig,
    window: [f32; FRAME_LENGTH],
    /// Row-major `NUM_MEL_BINS` by `FFT_BINS`, last column zero (Kaldi's padding).
    mel_bank: Vec<f32>,
    fft: Arc<dyn Fft<f32>>,
}

impl FbankBank {
    pub fn new(config: FbankConfig) -> Result<Self, AudioError> {
        config.validate()?;

        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(FFT_LENGTH);

        let window = build_povey_window();
        let mel_bank = build_mel_bank(&config);

        Ok(Self {
            config,
            window,
            mel_bank,
            fft,
        })
    }

    pub fn config(&self) -> &FbankConfig {
        &self.config
    }

    /// Allocates the per-frame scratch buffers once.
    pub fn scratch(&self) -> FbankScratch {
        FbankScratch {
            spectrum: vec![Complex::new(0.0, 0.0); FFT_LENGTH],
            plan_scratch: vec![Complex::new(0.0, 0.0); self.fft.get_inplace_scratch_len()],
        }
    }

    /// Transforms one 400-sample frame into 80 log-mel values.
    ///
    /// `frame` must already be in the x32768 domain. `out` receives
    /// [`VALUES_PER_FRAME`] values. Performs no heap allocation.
    pub fn process_frame(
        &self,
        frame: &[f32; FRAME_LENGTH],
        scratch: &mut FbankScratch,
        out: &mut [f32; NUM_MEL_BINS],
    ) {
        // 1. Per-frame DC removal. Accumulated in f64 for a stable, deterministic sum.
        let mut sum = 0.0_f64;
        for &value in frame.iter() {
            sum += value as f64;
        }
        let mean = (sum / FRAME_LENGTH as f64) as f32;

        // 2. DC removal, 3. pre-emphasis with replicate padding at the frame start,
        //    4. Povey window. All in f32, matching torchaudio's operation order.
        let mut previous = frame[0] - mean;
        for ((slot, &sample), &weight) in scratch
            .spectrum
            .iter_mut()
            .zip(frame.iter())
            .zip(self.window.iter())
        {
            let current = sample - mean;
            let emphasized = current - self.config.preemphasis * previous;
            previous = current;
            *slot = Complex::new(emphasized * weight, 0.0);
        }
        // 5. Zero-pad the frame to the FFT length.
        for slot in scratch.spectrum[FRAME_LENGTH..].iter_mut() {
            *slot = Complex::new(0.0, 0.0);
        }

        // 6. Forward FFT.
        self.fft
            .process_with_scratch(&mut scratch.spectrum, &mut scratch.plan_scratch);

        // 7. Power spectrum. torchaudio takes the magnitude and squares it, which
        //    is not bit-identical to re^2 + im^2; the same order is kept here.
        let mut power = [0.0_f32; FFT_BINS];
        for (bin, slot) in power.iter_mut().enumerate() {
            let magnitude = scratch.spectrum[bin].norm();
            *slot = magnitude * magnitude;
        }

        // 8. Mel filterbank, 9. epsilon floor, 10. natural log.
        for (mel, out_slot) in out.iter_mut().enumerate() {
            let row = &self.mel_bank[mel * FFT_BINS..(mel + 1) * FFT_BINS];
            let mut energy = 0.0_f64;
            for (weight, value) in row.iter().zip(power.iter()) {
                energy += *weight as f64 * *value as f64;
            }
            let floored = (energy as f32).max(f32::EPSILON);
            *out_slot = libm::logf(floored);
        }
    }

    /// Whole-signal transform with `snip_edges=true`.
    ///
    /// `samples` must be in the x32768 domain. Appends `frames * 80` values in
    /// row-major order (frame-major, 80 bins per frame) and returns the frame count.
    ///
    /// Returns [`AudioError::InputTooShort`] when fewer than 400 samples are given,
    /// which is stricter than torchaudio (it asserts).
    ///
    /// Allocates its scratch buffers once per call; prefer [`FbankStream`] for
    /// repeated calls.
    pub fn compute_scaled_samples(
        &self,
        samples: &[f32],
        output: &mut Vec<f32>,
    ) -> Result<usize, AudioError> {
        let frames = frame_count(samples.len())?;
        let mut scratch = self.scratch();
        let mut row = [0.0_f32; NUM_MEL_BINS];
        output.reserve(frames * VALUES_PER_FRAME);
        for index in 0..frames {
            let start = index * FRAME_SHIFT;
            let mut frame = [0.0_f32; FRAME_LENGTH];
            frame.copy_from_slice(&samples[start..start + FRAME_LENGTH]);
            self.process_frame(&frame, &mut scratch, &mut row);
            output.extend_from_slice(&row);
        }
        Ok(frames)
    }
}

/// Stateful streaming frontend.
///
/// Retains only the samples that no emitted frame has covered yet, so the frame
/// grid stays aligned to absolute sample offsets for any input chunking. This
/// mirrors `run_rt.py`'s `samples_cache`, which keeps at most 399 samples (240 to
/// 399 in steady state at 2560-sample chunks).
///
/// `push_scaled_samples` performs no heap allocation. The caller-owned output
/// vector may grow; reserve `frames_expected * 80` to avoid that.
pub struct FbankStream {
    bank: FbankBank,
    scratch: FbankScratch,
    buffer: [f32; FRAME_LENGTH],
    filled: usize,
    row: [f32; NUM_MEL_BINS],
}

impl FbankStream {
    pub fn new() -> Result<Self, AudioError> {
        Self::with_config(FbankConfig::upstream())
    }

    pub fn with_config(config: FbankConfig) -> Result<Self, AudioError> {
        let bank = FbankBank::new(config)?;
        let scratch = bank.scratch();
        Ok(Self {
            bank,
            scratch,
            buffer: [0.0; FRAME_LENGTH],
            filled: 0,
            row: [0.0; NUM_MEL_BINS],
        })
    }

    /// Feeds a chunk of x32768-domain samples.
    ///
    /// Appends one 80-value row per completed frame, in chronological order, and
    /// returns how many frames were appended. Samples that cannot complete a frame
    /// are retained until the next call.
    pub fn push_scaled_samples(
        &mut self,
        samples: &[f32],
        output: &mut Vec<f32>,
    ) -> Result<usize, AudioError> {
        let mut produced = 0;
        for &sample in samples {
            self.buffer[self.filled] = sample;
            self.filled += 1;
            if self.filled == FRAME_LENGTH {
                self.bank
                    .process_frame(&self.buffer, &mut self.scratch, &mut self.row);
                output.extend_from_slice(&self.row);
                produced += 1;
                // Keep everything from the start of the next frame onward.
                self.buffer.copy_within(FRAME_SHIFT..FRAME_LENGTH, 0);
                self.filled = FRAME_LENGTH - FRAME_SHIFT;
            }
        }
        Ok(produced)
    }

    /// Samples held back because they do not yet complete a frame.
    pub fn pending_samples(&self) -> usize {
        self.filled
    }

    /// Drops all retained state.
    pub fn reset(&mut self) {
        self.filled = 0;
    }

    pub fn config(&self) -> &FbankConfig {
        self.bank.config()
    }
}

/// Number of frames produced by `snip_edges=true` over `samples` samples.
pub fn frame_count(samples: usize) -> Result<usize, AudioError> {
    if samples < FRAME_LENGTH {
        return Err(AudioError::InputTooShort {
            got: samples,
            needed: FRAME_LENGTH,
        });
    }
    Ok(1 + (samples - FRAME_LENGTH) / FRAME_SHIFT)
}

/// Povey window: a non-periodic Hann window raised to 0.85.
///
/// Built in `f64` and stored as `f32`; measured closer to torchaudio than an
/// `f32` build because it avoids double rounding of the cosine and the power.
fn build_povey_window() -> [f32; FRAME_LENGTH] {
    let mut window = [0.0_f32; FRAME_LENGTH];
    let denominator = (FRAME_LENGTH - 1) as f64;
    for (index, slot) in window.iter_mut().enumerate() {
        let angle = 2.0 * std::f64::consts::PI * index as f64 / denominator;
        let hann = 0.5 * (1.0 - cos(angle));
        *slot = pow(hann, 0.85) as f32;
    }
    window
}

/// Triangular mel filterbank, `NUM_MEL_BINS` by `FFT_BINS`.
///
/// Kaldi divides the mel span by `num_bins + 1` because the outermost triangles
/// run off the edges. The final FFT column is zero, matching torchaudio's
/// `F.pad(..., (0, 1))`.
fn build_mel_bank(config: &FbankConfig) -> Vec<f32> {
    let sample_rate = config.sample_rate_hz as f64;
    let nyquist = 0.5 * sample_rate;
    let high = if config.high_freq_hz <= 0.0 {
        nyquist
    } else {
        config.high_freq_hz as f64
    };
    let low = config.low_freq_hz as f64;

    let mel_low = 1127.0 * log(1.0 + low / 700.0);
    let mel_high = 1127.0 * log(1.0 + high / 700.0);
    let delta = (mel_high - mel_low) / (config.num_mel_bins + 1) as f64;

    let fft_bin_width = sample_rate / FFT_LENGTH as f64;
    let mut mel_bank = vec![0.0_f32; config.num_mel_bins * FFT_BINS];

    for mel in 0..config.num_mel_bins {
        let left = mel_low + mel as f64 * delta;
        let center = mel_low + (mel as f64 + 1.0) * delta;
        let right = mel_low + (mel as f64 + 2.0) * delta;
        let row = &mut mel_bank[mel * FFT_BINS..(mel + 1) * FFT_BINS];
        for (bin, slot) in row.iter_mut().take(FFT_LENGTH / 2).enumerate() {
            let mel_freq = 1127.0 * log(1.0 + (fft_bin_width * bin as f64) / 700.0);
            let up = (mel_freq - left) / (center - left);
            let down = (right - mel_freq) / (right - center);
            *slot = up.min(down).max(0.0) as f32;
        }
        // row[FFT_LENGTH / 2] stays 0.0: the Nyquist bin carries no weight.
    }
    mel_bank
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_rejects_unsupported_sample_rate() {
        let mut config = FbankConfig::upstream();
        config.sample_rate_hz = 8_000;
        assert!(matches!(config.validate(), Err(AudioError::FbankConfig(_))));
    }

    #[test]
    fn config_rejects_dither() {
        let mut config = FbankConfig::upstream();
        config.dither = 1.0;
        assert!(config.validate().is_err());
    }

    #[test]
    fn frame_count_matches_snip_edges() {
        assert!(frame_count(399).is_err());
        assert_eq!(frame_count(400).unwrap(), 1);
        assert_eq!(frame_count(401).unwrap(), 1);
        assert_eq!(frame_count(559).unwrap(), 1);
        assert_eq!(frame_count(560).unwrap(), 2);
        assert_eq!(frame_count(2560).unwrap(), 14);
        assert_eq!(frame_count(32000).unwrap(), 198);
    }

    #[test]
    fn window_endpoints() {
        let window = build_povey_window();
        assert!(window[0].abs() < 1e-6);
        assert!((window[FRAME_LENGTH - 1]).abs() < 1e-6);
        assert!((window[FRAME_LENGTH / 2] - 1.0).abs() < 1e-3);
    }

    #[test]
    fn mel_bank_shape_and_padding() {
        let bank = build_mel_bank(&FbankConfig::upstream());
        assert_eq!(bank.len(), NUM_MEL_BINS * FFT_BINS);
        for mel in 0..NUM_MEL_BINS {
            assert_eq!(bank[mel * FFT_BINS + FFT_LENGTH / 2], 0.0);
            assert!(bank[mel * FFT_BINS..(mel + 1) * FFT_BINS]
                .iter()
                .any(|v| *v > 0.0));
        }
    }

    #[test]
    fn streaming_retains_remainder() {
        let mut stream = FbankStream::new().unwrap();
        let mut out = Vec::new();
        assert_eq!(
            stream.push_scaled_samples(&[0.0; 399], &mut out).unwrap(),
            0
        );
        assert_eq!(stream.pending_samples(), 399);
        assert_eq!(stream.push_scaled_samples(&[0.0], &mut out).unwrap(), 1);
        assert_eq!(stream.pending_samples(), 240);
        stream.reset();
        assert_eq!(stream.pending_samples(), 0);
    }
}
