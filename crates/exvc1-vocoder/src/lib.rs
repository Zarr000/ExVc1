use rustfft::{num_complex::Complex, FftPlanner};
use safetensors::{tensor::TensorView, SafeTensors};
use std::fs;
use std::path::Path;

#[derive(Debug, thiserror::Error)]
pub enum VocoderError {
    #[error("failed to read Vocos checkpoint: {0}")]
    Read(#[from] std::io::Error),
    #[error("failed to deserialize Vocos checkpoint: {0}")]
    Safetensors(#[from] safetensors::SafeTensorError),
    #[error("missing or invalid Vocos tensor: {0}")]
    Tensor(String),
}

pub struct Vocos {
    weights: SafeTensors<'static>,
}

pub fn test_window(vocos: &Vocos) -> Result<Vec<f32>, VocoderError> {
    f32_tensor(&vocos.weights, "head.istft.window")
}

fn f32_tensor(weights: &SafeTensors<'_>, name: &str) -> Result<Vec<f32>, VocoderError> {
    let tensor: TensorView<'_> = weights
        .tensor(name)
        .map_err(|error| VocoderError::Tensor(format!("{name}: {error}")))?;
    if tensor.dtype() != safetensors::Dtype::F32 {
        return Err(VocoderError::Tensor(format!("{name}: not f32")));
    }
    let mut values = Vec::with_capacity(tensor.data().len() / 4);
    for bytes in tensor.data().chunks_exact(4) {
        values.push(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]));
    }
    Ok(values)
}

fn tensor_shape(weights: &SafeTensors<'_>, name: &str) -> Result<Vec<usize>, VocoderError> {
    let tensor = weights
        .tensor(name)
        .map_err(|error| VocoderError::Tensor(format!("{name}: {error}")))?;
    Ok(tensor.shape().to_vec())
}

fn conv1d_same(
    input: &[Vec<f32>],
    weight: &[f32],
    weight_shape: &[usize],
    bias: &[f32],
) -> Vec<Vec<f32>> {
    let out_channels = weight_shape[0];
    let in_channels = weight_shape[1];
    let kernel = weight_shape[2];
    let time = input[0].len();
    let pad = kernel / 2;
    let mut output = vec![vec![0.0_f32; time]; out_channels];
    for (out_ch, output_row) in output.iter_mut().enumerate().take(out_channels) {
        for (t, output_value) in output_row.iter_mut().enumerate().take(time) {
            let mut sum = bias[out_ch];
            for (in_ch, input_row) in input.iter().enumerate().take(in_channels) {
                for k in 0..kernel {
                    let pos = t as isize + k as isize - pad as isize;
                    if pos >= 0 && pos < time as isize {
                        let weight_index = (out_ch * in_channels + in_ch) * kernel + k;
                        sum += input_row[pos as usize] * weight[weight_index];
                    }
                }
            }
            *output_value = sum;
        }
    }
    output
}

fn depthwise_conv1d_same(
    input: &[Vec<f32>],
    weight: &[f32],
    weight_shape: &[usize],
    bias: &[f32],
) -> Vec<Vec<f32>> {
    let channels = weight_shape[0];
    let kernel = weight_shape[2];
    let time = input[0].len();
    let pad = kernel / 2;
    let mut output = vec![vec![0.0_f32; time]; channels];
    for (ch, output_row) in output.iter_mut().enumerate().take(channels) {
        for (t, output_value) in output_row.iter_mut().enumerate().take(time) {
            let mut sum = bias[ch];
            for k in 0..kernel {
                let pos = t as isize + k as isize - pad as isize;
                if pos >= 0 && pos < time as isize {
                    sum += input[ch][pos as usize] * weight[ch * kernel + k];
                }
            }
            *output_value = sum;
        }
    }
    output
}

fn layer_norm(input: &[Vec<f32>], weight: &[f32], bias: &[f32]) -> Vec<Vec<f32>> {
    let time = input[0].len();
    let channels = input.len();
    let mut output = vec![vec![0.0_f32; time]; channels];
    for t in 0..time {
        let mut mean = 0.0_f32;
        for input_row in input.iter().take(channels) {
            mean += input_row[t];
        }
        mean /= channels as f32;
        let mut variance = 0.0_f32;
        for input_row in input.iter().take(channels) {
            let delta = input_row[t] - mean;
            variance += delta * delta;
        }
        variance /= channels as f32;
        let inverse = 1.0_f32 / (variance + 1e-6).sqrt();
        for ch in 0..channels {
            output[ch][t] = (input[ch][t] - mean) * inverse * weight[ch] + bias[ch];
        }
    }
    output
}

fn linear(
    input: &[Vec<f32>],
    weight: &[f32],
    weight_shape: &[usize],
    bias: &[f32],
) -> Vec<Vec<f32>> {
    let out_features = weight_shape[0];
    let in_features = weight_shape[1];
    let time = input[0].len();
    let mut output = vec![vec![0.0_f32; time]; out_features];
    for out in 0..out_features {
        for t in 0..time {
            let mut sum = bias[out];
            for input_feature in 0..in_features {
                sum += input[input_feature][t] * weight[out * in_features + input_feature];
            }
            output[out][t] = sum;
        }
    }
    output
}

impl Vocos {
    pub fn load(path: &Path) -> Result<Self, VocoderError> {
        let bytes = fs::read(path)?;
        let bytes: &'static [u8] = Box::leak(bytes.into_boxed_slice());
        let weights = SafeTensors::deserialize(bytes)?;
        Ok(Self { weights })
    }

    pub fn infer(&self, mel: &[f32], frames: usize) -> Result<Vec<f32>, VocoderError> {
        if mel.len() != frames * 80 {
            return Err(VocoderError::Tensor(format!(
                "mel has {} values, expected {}",
                mel.len(),
                frames * 80
            )));
        }

        let embed = f32_tensor(&self.weights, "backbone.embed.weight")?;
        let embed_shape = tensor_shape(&self.weights, "backbone.embed.weight")?;
        let embed_bias = f32_tensor(&self.weights, "backbone.embed.bias")?;
        let mut x = vec![vec![0.0_f32; frames]; 80];
        for frame in 0..frames {
            for channel in 0..80 {
                x[channel][frame] = mel[channel * frames + frame];
            }
        }
        x = conv1d_same(&x, &embed, &embed_shape, &embed_bias);

        let norm_weight = f32_tensor(&self.weights, "backbone.norm.weight")?;
        let norm_bias = f32_tensor(&self.weights, "backbone.norm.bias")?;
        x = layer_norm(&x, &norm_weight, &norm_bias);

        for block in 0..8 {
            let prefix = format!("backbone.convnext.{block}");
            let residual = x.clone();
            let dw_weight = f32_tensor(&self.weights, &format!("{prefix}.dwconv.weight"))?;
            let dw_shape = tensor_shape(&self.weights, &format!("{prefix}.dwconv.weight"))?;
            let dw_bias = f32_tensor(&self.weights, &format!("{prefix}.dwconv.bias"))?;
            x = depthwise_conv1d_same(&x, &dw_weight, &dw_shape, &dw_bias);

            let block_norm_weight = f32_tensor(&self.weights, &format!("{prefix}.norm.weight"))?;
            let block_norm_bias = f32_tensor(&self.weights, &format!("{prefix}.norm.bias"))?;
            x = layer_norm(&x, &block_norm_weight, &block_norm_bias);

            let pw1_weight = f32_tensor(&self.weights, &format!("{prefix}.pwconv1.weight"))?;
            let pw1_shape = tensor_shape(&self.weights, &format!("{prefix}.pwconv1.weight"))?;
            let pw1_bias = f32_tensor(&self.weights, &format!("{prefix}.pwconv1.bias"))?;
            x = linear(&x, &pw1_weight, &pw1_shape, &pw1_bias);
            for channel in &mut x {
                for value in channel {
                    let v = *value;
                    let erf = libm::erff(v / std::f32::consts::SQRT_2);
                    *value = 0.5 * v * (1.0 + erf);
                }
            }

            let pw2_weight = f32_tensor(&self.weights, &format!("{prefix}.pwconv2.weight"))?;
            let pw2_shape = tensor_shape(&self.weights, &format!("{prefix}.pwconv2.weight"))?;
            let pw2_bias = f32_tensor(&self.weights, &format!("{prefix}.pwconv2.bias"))?;
            x = linear(&x, &pw2_weight, &pw2_shape, &pw2_bias);

            let gamma = f32_tensor(&self.weights, &format!("{prefix}.gamma"))?;
            for ch in 0..320 {
                for t in 0..frames {
                    x[ch][t] = residual[ch][t] + gamma[ch] * x[ch][t];
                }
            }
        }

        let final_weight = f32_tensor(&self.weights, "backbone.final_layer_norm.weight")?;
        let final_bias = f32_tensor(&self.weights, "backbone.final_layer_norm.bias")?;
        x = layer_norm(&x, &final_weight, &final_bias);

        let head_weight = f32_tensor(&self.weights, "head.out.weight")?;
        let head_shape = tensor_shape(&self.weights, "head.out.weight")?;
        let head_bias = f32_tensor(&self.weights, "head.out.bias")?;
        let spectrum = linear(&x, &head_weight, &head_shape, &head_bias);
        let mut real = vec![vec![0.0_f32; frames]; 321];
        let mut imag = vec![vec![0.0_f32; frames]; 321];
        for frame in 0..frames {
            for bin in 0..321 {
                let magnitude = spectrum[bin][frame].exp().min(100.0);
                let phase = spectrum[321 + bin][frame];
                real[bin][frame] = magnitude * phase.cos();
                imag[bin][frame] = magnitude * phase.sin();
            }
        }
        let window = f32_tensor(&self.weights, "head.istft.window")?;
        istft_center(&real, &imag, frames, &window)
    }
}

pub fn istft_center(
    real: &[Vec<f32>],
    imag: &[Vec<f32>],
    frames: usize,
    window: &[f32],
) -> Result<Vec<f32>, VocoderError> {
    const N_FFT: usize = 640;
    const HOP: usize = 160;
    const WIN: usize = 640;
    if window.len() != WIN {
        return Err(VocoderError::Tensor(format!(
            "ISTFT window length {}, expected {WIN}",
            window.len()
        )));
    }
    let full_len = (frames - 1).saturating_mul(HOP) + WIN;
    let mut audio = vec![0.0_f32; full_len];
    let mut envelope = vec![0.0_f32; full_len];
    let mut planner = FftPlanner::<f32>::new();
    let inverse = planner.plan_fft_inverse(N_FFT);

    for frame_index in 0..frames {
        let mut spectrum = vec![Complex::<f32>::new(0.0, 0.0); N_FFT];
        spectrum[0] = Complex::new(real[0][frame_index], 0.0);
        for bin in 0..321 {
            spectrum[bin] = Complex::new(real[bin][frame_index], imag[bin][frame_index]);
        }
        spectrum[0] = Complex::new(real[0][frame_index], 0.0);
        spectrum[320] = Complex::new(real[320][frame_index], 0.0);
        for bin in 1..320 {
            spectrum[N_FFT - bin] = spectrum[bin].conj();
        }
        inverse.process(&mut spectrum);
        for value in &mut spectrum {
            *value /= N_FFT as f32;
        }
        let position = frame_index * HOP;
        for sample in 0..WIN {
            let value = spectrum[sample].re * window[sample];
            audio[position + sample] += value;
            envelope[position + sample] += window[sample] * window[sample];
        }
    }
    for i in 0..full_len {
        if envelope[i] > 1e-12 {
            audio[i] /= envelope[i];
        }
    }
    let target_len = (frames - 1) * HOP;
    if full_len < WIN || target_len > full_len - WIN {
        return Ok(audio);
    }
    Ok(audio[320..320 + target_len].to_vec())
}

#[cfg(test)]
mod tests {
    use super::istft_center;

    #[test]
    fn center_istft_is_silent_for_zero_spectrum() {
        let real = vec![vec![0.0_f32; 192]; 321];
        let imag = vec![vec![0.0_f32; 192]; 321];
        let window = vec![0.5_f32; 640];
        let audio = istft_center(&real, &imag, 192, &window).unwrap();
        assert_eq!(audio.len(), 30560);
        assert!(audio.iter().all(|&sample| sample.abs() < 1e-6));
    }
}
