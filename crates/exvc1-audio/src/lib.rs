use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use ndarray::Array1;
use std::path::Path;

pub mod fbank;

pub use fbank::{FbankBank, FbankConfig, FbankScratch, FbankStream};

#[derive(Debug, thiserror::Error)]
pub enum AudioError {
    #[error("WAV error: {0}")]
    Wav(#[from] hound::Error),
    #[error("WAV must contain exactly one channel")]
    NotMono,
    #[error("unsupported sample format; only 16-bit and 32-bit float WAV files are supported")]
    UnsupportedFormat,
    #[error("invalid audio length: {0}")]
    InvalidLength(String),
    #[error("input too short: {got} samples, at least {needed} are required for one frame")]
    InputTooShort { got: usize, needed: usize },
    #[error("unsupported fbank configuration: {0}")]
    FbankConfig(String),
}

pub fn read_mono_16k(path: &Path) -> Result<Array1<f32>, AudioError> {
    let mut reader = WavReader::open(path)?;
    let spec = reader.spec();
    if spec.channels != 1 {
        return Err(AudioError::NotMono);
    }
    let mut samples = Vec::with_capacity(reader.len() as usize);
    match spec.sample_format {
        SampleFormat::Int => {
            if spec.bits_per_sample != 16 {
                return Err(AudioError::UnsupportedFormat);
            }
            let scale = 1.0_f32 / i16::MAX as f32;
            samples.extend(
                reader
                    .samples::<i16>()
                    .map(|value| value.map(|v| v as f32 * scale))
                    .collect::<Result<Vec<_>, _>>()?,
            );
        }
        SampleFormat::Float => {
            if spec.bits_per_sample != 32 {
                return Err(AudioError::UnsupportedFormat);
            }
            samples.extend(reader.samples::<f32>().collect::<Result<Vec<_>, _>>()?);
        }
    }
    if spec.sample_rate == 16000 {
        return Ok(Array1::from_vec(samples));
    }
    resample_linear(&samples, spec.sample_rate, 16000)
}

pub fn write_mono_16k(path: &Path, samples: &[f32]) -> Result<(), AudioError> {
    let spec = WavSpec {
        channels: 1,
        sample_rate: 16000,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut writer = WavWriter::create(path, spec)?;
    for &sample in samples {
        let value = (sample.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16;
        writer.write_sample(value)?;
    }
    writer.finalize()?;
    Ok(())
}

pub fn resample_linear(
    samples: &[f32],
    input_rate: u32,
    output_rate: u32,
) -> Result<Array1<f32>, AudioError> {
    if input_rate == 0 || output_rate == 0 {
        return Err(AudioError::InvalidLength(
            "sample rate must be positive".to_owned(),
        ));
    }
    if samples.is_empty() {
        return Ok(Array1::zeros(0));
    }
    let output_len = (samples.len() as u64 * output_rate as u64).div_ceil(input_rate as u64);
    let mut output = Vec::with_capacity(output_len as usize);
    for i in 0..output_len {
        let position = i as f64 * input_rate as f64 / output_rate as f64;
        let left = position.floor() as usize;
        let right = (left + 1).min(samples.len() - 1);
        let fraction = (position - left as f64) as f32;
        output.push(samples[left] * (1.0 - fraction) + samples[right] * fraction);
    }
    Ok(Array1::from_vec(output))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resample_doubles_length() {
        let input = vec![0.0, 1.0];
        let output = resample_linear(&input, 8000, 16000).unwrap();
        assert_eq!(output.len(), 4);
        assert!((output[1] - 0.5).abs() < 1e-6);
    }
}
