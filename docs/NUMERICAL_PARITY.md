# Numerical Parity

## R1 integration parity (added at the R1 closeout)

The R1 session (`VcSession`) was measured against the committed `streaming_v1` fixtures.
All model-backed tests load the real ONNX graphs from `assets/onnx` and the committed
speaker embedding/noise fixtures.

| Boundary | 40 ms | 120 ms | Gate |
| --- | --- | --- | --- |
| Recorded `bn_up` -> `BnBuffer` -> conditions | exact `0.0` over 52 windows | exact `0.0` over 16 windows | exact |
| Exported DiT velocity fixture (`t=1`, `r=0`, `offset=0`) | max abs `1.9073e-6` | max abs `1.6689e-6` | `1e-5` |
| Raw WAV -> fbank -> ASR -> interpolation -> conditions | max abs `8.1837e-5` | max abs `7.6890e-5` | `2e-4` |
| Raw WAV -> file-mode EOF condition | max abs `5.8174e-5` | max abs `5.3942e-5` | `2e-4` |
| First DiT ODE mel (`mel/chunk_0000.npy`) | max abs `1.0729e-6` | max abs `2.1458e-6` | `1e-5` |

The exact condition result isolates the buffer contract from fbank/ASR numerical
differences. The raw-WAV result is Rust-versus-recorded-PyTorch; the error is dominated
by the existing fbank and ASR limits, not by interpolation (which is exact on the
recorded inputs).

**DiT scope:** the no-cache graph matches upstream on the first condition window only.
Upstream passes `pre_kv_cache = None` for the first call; later calls advance a KV cache
that the Rust path does not implement. Do not describe the first-mel result as
multi-window DiT parity.

The existing component figures below remain unchanged and keep their R0 attribution.

Rust neural component parity has begun:

- Vocos full waveform: max absolute error `3.0517578125e-5`, RMSE `2.1593305064e-5`, SNR `51.29 dB` after 16-bit WAV quantization.
- ISTFT: max absolute error `1.5e-8`, RMSE `1e-9`.
- 40 ms DiT: max absolute error `1.907348e-6`, RMSE `5.97e-7`.
- 120 ms DiT: max absolute error `1.668930e-6`, RMSE `4.99e-7`.
- ECAPA partition: max absolute error `9.574e-7`.

## Attribution of the ASR figures (corrected at closeout)

The ASR numbers (`1.430511e-06` at 80 ms, `1.907348e-06` at 160 ms) are **Python TorchScript JIT vs
ONNX Runtime on all-zero fbank inputs**, produced by `scripts/export_onnx_probe.py`
(`parity_max_abs_error`). They are not a Python-versus-Rust comparison. The Rust `asr-probe` checks
output shape and finiteness only. Where older text said "Python/Rust", read "Python vs ONNX
Runtime".

The ECAPA partition figure (`9.574e-7`) is likewise ONNX Runtime vs PyTorch on random Gaussian
features (`scripts/export_ecapa_probe.py`); the Rust `speaker-probe` checks 256 finite elements
only.

Required parity boundary:

1. Fixed synthetic source and authorized synthetic reference fixture.
2. Fixed seed and preset.
3. ASR BN shape and per-tensor tolerances.
4. Speaker embedding shape and cosine/max absolute difference.
5. DiT hidden tensors and KV-cache state.
6. Predicted mel shape and numeric tolerance.
7. Vocos waveform shape and max absolute difference.
8. Final WAV peak, RMS, duration, and listening review.

## R0 clarifications (added; the figures above are unchanged)

What each figure above measures, per the R0 audit (details and evidence classes in `docs/R0_FINDINGS.md`):

- **Vocos full waveform (`3.0517578125e-5`, `51.29 dB`)**: a comparison of two 16-bit WAV files on a seeded Gaussian-noise mel. `3.0517578125e-5` equals one 16-bit quantization step (1/32768). It cannot show float agreement finer than that, and **no float32-to-float32 parity claim is made for the full Vocos port.** Use `scripts/reference/compare_float32.py` on raw float32 data. The Rust `vocos-probe` prints an unquantized error but only to six decimals.
- **Vocos precise float32 — no figure may be quoted.** A scratch-copy probe printed
  `max_abs_error=0.000005, rmse=0.000000` at six decimals. That is a coarse bound only. A value such
  as `4.70e-6` is **not** a verified result and must not be recorded as one. Precise float32 parity
  stays unverified until a sufficiently precise, reproducible artifact exists. Do not run
  `vocos-probe` in the project tree: it overwrites `benchmarks/vocos_rust.wav`.
- **ISTFT (`1.5e-8`)**: unquantized, but the ISTFT stage only, on one noise-derived spectrum. Re-run
  at closeout: `0.000000015` / RMSE `0.000000001`.
- **DiT (`1.9e-6`, `1.7e-6`)**: Rust ONNX vs a Python module with RMSNorm decomposed for export, at one point (`t=1, r=0, offset=0`) with random Gaussian inputs. No cache or multi-chunk coverage. Rust sources contain no code that proves the cache graph.
- **ASR (`1.4e-6`, `1.9e-6`) and ECAPA partition (`9.6e-7`)**: produced by the archived export
  scripts, which compare **ONNX Runtime with PyTorch** on all-zero fbanks / random Gaussian features.
  The Rust ASR and speaker probes only check output shape and finiteness. These are not
  Python-versus-Rust parity figures; see "Attribution of the ASR figures" above.

Reference profiles: the primary parity target is `streaming_v1` (upstream `runtime/run_rt.py`, deterministic supplied noise). The historical offline baseline (`offline_unseeded_v0`, `benchmarks/baseline_*`) is unseeded and is not a parity target. See `docs/REFERENCE_PROFILES.md`.
