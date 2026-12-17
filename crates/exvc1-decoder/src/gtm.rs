//! Rust-side Global Timbre Memory (GTM) projection for the streaming DiT.
//!
//! The B2-B streaming cache graphs take the precomputed speaker GTM K/V as
//! inputs and contain no `gtm.*` weights. Upstream `runtime/run_rt.py`
//! precomputes `vc_gtm_kv = vc.gtm(vc_spk_emb)` once per session and reuses it
//! for every window (`runtime/src/dit.py`, `GlobalTimbreMemory`).
//!
//! This module reproduces that exact projection from the manifest-pinned
//! `meanvc2_*_40ms.safetensors` checkpoint. It runs once when a session is
//! loaded; no GTM work happens on the streaming step path.

use crate::DecoderError;
use safetensors::{Dtype, SafeTensors};
use std::path::Path;

pub const GTM_SLOTS: usize = 32;
pub const GTM_DIM: usize = 256;
pub const GTM_ELEMENTS: usize = GTM_SLOTS * GTM_DIM;

const SPEAKER_DIM: usize = 256;
const HIDDEN_DIM: usize = 256;
const LAYER_NORM_EPS: f32 = 1e-5;

/// Precomputed `[1, 32, 256]` K/V timbre memory for one target speaker.
#[derive(Debug, Clone, PartialEq)]
pub struct GtmKv {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
}

impl GtmKv {
    pub fn new(k: Vec<f32>, v: Vec<f32>) -> Result<Self, DecoderError> {
        if k.len() != GTM_ELEMENTS || v.len() != GTM_ELEMENTS {
            return Err(DecoderError::Gtm(format!(
                "GTM K/V must each contain {GTM_ELEMENTS} floats, got {} and {}",
                k.len(),
                v.len()
            )));
        }
        if k.iter().chain(&v).any(|value| !value.is_finite()) {
            return Err(DecoderError::Gtm(
                "GTM K/V contains NaN or infinity".to_string(),
            ));
        }
        Ok(Self { k, v })
    }
}

/// The subset of the DiT checkpoint needed to evaluate GTM.
pub struct GtmWeights {
    k_linear0_weight: Vec<f32>,
    k_linear0_bias: Vec<f32>,
    k_linear2_weight: Vec<f32>,
    k_linear2_bias: Vec<f32>,
    k_prior: Vec<f32>,
    norm_k_weight: Vec<f32>,
    norm_k_bias: Vec<f32>,
    v_linear0_weight: Vec<f32>,
    v_linear0_bias: Vec<f32>,
    v_linear2_weight: Vec<f32>,
    v_linear2_bias: Vec<f32>,
    v_prior: Vec<f32>,
    norm_v_weight: Vec<f32>,
    norm_v_bias: Vec<f32>,
}

fn f32_tensor(
    weights: &SafeTensors<'_>,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<f32>, DecoderError> {
    let tensor = weights
        .tensor(name)
        .map_err(|error| DecoderError::Gtm(format!("{name}: {error}")))?;
    if tensor.dtype() != Dtype::F32 {
        return Err(DecoderError::Gtm(format!("{name}: expected float32")));
    }
    if tensor.shape() != expected_shape {
        return Err(DecoderError::Gtm(format!(
            "{name}: shape {:?} != {expected_shape:?}",
            tensor.shape()
        )));
    }
    let data = tensor.data();
    if data.len() % 4 != 0 {
        return Err(DecoderError::Gtm(format!(
            "{name}: byte length {} is not a multiple of 4",
            data.len()
        )));
    }
    Ok(data
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect())
}

fn linear(
    input: &[f32],
    input_dim: usize,
    output_dim: usize,
    weight: &[f32],
    bias: &[f32],
) -> Vec<f32> {
    let mut output = vec![0.0_f32; output_dim];
    for (out, value) in output.iter_mut().enumerate() {
        let row = &weight[out * input_dim..(out + 1) * input_dim];
        let mut sum = bias[out];
        for (&input_value, &weight_value) in input.iter().zip(row) {
            sum += input_value * weight_value;
        }
        *value = sum;
    }
    output
}

fn silu(input: &mut [f32]) {
    for value in input {
        *value /= 1.0 + (-*value).exp();
    }
}

struct BranchWeights<'a> {
    linear0_weight: &'a [f32],
    linear0_bias: &'a [f32],
    linear2_weight: &'a [f32],
    linear2_bias: &'a [f32],
    prior: &'a [f32],
    norm_weight: &'a [f32],
    norm_bias: &'a [f32],
}

fn project(spks: &[f32], weights: &BranchWeights<'_>) -> Vec<f32> {
    let mut hidden = linear(
        spks,
        SPEAKER_DIM,
        HIDDEN_DIM,
        weights.linear0_weight,
        weights.linear0_bias,
    );
    silu(&mut hidden);
    let projected = linear(
        &hidden,
        HIDDEN_DIM,
        GTM_ELEMENTS,
        weights.linear2_weight,
        weights.linear2_bias,
    );

    let mut output = vec![0.0_f32; GTM_ELEMENTS];
    for slot in 0..GTM_SLOTS {
        let start = slot * GTM_DIM;
        let row = &projected[start..start + GTM_DIM];
        let mut mean = 0.0_f32;
        for (dim, &value) in row.iter().enumerate() {
            mean += value + weights.prior[start + dim].tanh();
        }
        mean /= GTM_DIM as f32;

        let mut variance = 0.0_f32;
        for (dim, &value) in row.iter().enumerate() {
            let delta = value + weights.prior[start + dim].tanh() - mean;
            variance += delta * delta;
        }
        variance /= GTM_DIM as f32;
        let inverse = 1.0 / (variance + LAYER_NORM_EPS).sqrt();

        for dim in 0..GTM_DIM {
            let normalized = (row[dim] + weights.prior[start + dim].tanh() - mean) * inverse;
            output[start + dim] = normalized * weights.norm_weight[dim] + weights.norm_bias[dim];
        }
    }
    output
}

impl GtmWeights {
    pub fn load(path: &Path) -> Result<Self, DecoderError> {
        let bytes = std::fs::read(path)?;
        let weights = SafeTensors::deserialize(&bytes)?;
        Ok(Self {
            k_linear0_weight: f32_tensor(
                &weights,
                "gtm.mlp_k.0.weight",
                &[HIDDEN_DIM, SPEAKER_DIM],
            )?,
            k_linear0_bias: f32_tensor(&weights, "gtm.mlp_k.0.bias", &[HIDDEN_DIM])?,
            k_linear2_weight: f32_tensor(
                &weights,
                "gtm.mlp_k.2.weight",
                &[GTM_ELEMENTS, HIDDEN_DIM],
            )?,
            k_linear2_bias: f32_tensor(&weights, "gtm.mlp_k.2.bias", &[GTM_ELEMENTS])?,
            k_prior: f32_tensor(&weights, "gtm.k_prior", &[GTM_SLOTS, GTM_DIM])?,
            norm_k_weight: f32_tensor(&weights, "gtm.norm_k.weight", &[GTM_DIM])?,
            norm_k_bias: f32_tensor(&weights, "gtm.norm_k.bias", &[GTM_DIM])?,
            v_linear0_weight: f32_tensor(
                &weights,
                "gtm.mlp_v.0.weight",
                &[HIDDEN_DIM, SPEAKER_DIM],
            )?,
            v_linear0_bias: f32_tensor(&weights, "gtm.mlp_v.0.bias", &[HIDDEN_DIM])?,
            v_linear2_weight: f32_tensor(
                &weights,
                "gtm.mlp_v.2.weight",
                &[GTM_ELEMENTS, HIDDEN_DIM],
            )?,
            v_linear2_bias: f32_tensor(&weights, "gtm.mlp_v.2.bias", &[GTM_ELEMENTS])?,
            v_prior: f32_tensor(&weights, "gtm.v_prior", &[GTM_SLOTS, GTM_DIM])?,
            norm_v_weight: f32_tensor(&weights, "gtm.norm_v.weight", &[GTM_DIM])?,
            norm_v_bias: f32_tensor(&weights, "gtm.norm_v.bias", &[GTM_DIM])?,
        })
    }

    pub fn infer(&self, spks: &[f32]) -> Result<GtmKv, DecoderError> {
        if spks.len() != SPEAKER_DIM {
            return Err(DecoderError::Gtm(format!(
                "speaker embedding length {} != {SPEAKER_DIM}",
                spks.len()
            )));
        }
        if spks.iter().any(|value| !value.is_finite()) {
            return Err(DecoderError::Gtm(
                "speaker embedding contains NaN or infinity".to_string(),
            ));
        }
        let k = project(
            spks,
            &BranchWeights {
                linear0_weight: &self.k_linear0_weight,
                linear0_bias: &self.k_linear0_bias,
                linear2_weight: &self.k_linear2_weight,
                linear2_bias: &self.k_linear2_bias,
                prior: &self.k_prior,
                norm_weight: &self.norm_k_weight,
                norm_bias: &self.norm_k_bias,
            },
        );
        let v = project(
            spks,
            &BranchWeights {
                linear0_weight: &self.v_linear0_weight,
                linear0_bias: &self.v_linear0_bias,
                linear2_weight: &self.v_linear2_weight,
                linear2_bias: &self.v_linear2_bias,
                prior: &self.v_prior,
                norm_weight: &self.norm_v_weight,
                norm_bias: &self.norm_v_bias,
            },
        );
        GtmKv::new(k, v)
    }
}
