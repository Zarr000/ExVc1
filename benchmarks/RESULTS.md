# ExVc1 Benchmark Results

No Rust-native inference benchmark is available yet.

The measured Python baselines are recorded in `PYTHON_BASELINE.md`. The Rust CLI currently benchmarks a synthetic audio workload and does not imply neural voice conversion performance.

## Rust component parity

| Component | Result |
|---|---|
| Fast-U2++ 80 ms ASR | Rust ONNX shape/finiteness probe passes; ONNX Runtime vs PyTorch BN max absolute error `1.430511e-06` |
| Fast-U2++ 160 ms ASR | Rust ONNX shape/finiteness probe passes; ONNX Runtime vs PyTorch BN max absolute error `1.907348e-06` |
| Vocos | Rust reconstruction passes fixed 30560-frame fixture | WAV max absolute error `3.0517578125e-5`, RMSE `2.1593305064e-5`, SNR `51.29 dB` (16-bit, one quantization step) |
| ECAPA partition | ONNX Runtime Rust probe passes | 256-dim output, ONNX Runtime vs PyTorch max absolute error `9.574e-7` |
| DiT 40 ms no cache | ONNX Runtime Rust probe passes | max absolute error `1.907348e-6`, RMSE `5.97e-7` |
| DiT 120 ms no cache | ONNX Runtime Rust probe passes | max absolute error `1.668930e-6`, RMSE `4.99e-7` |
| DiT 40 ms KV cache | ONNX graph exports | no Rust consumer; streaming cache parity and bounded growth remain unvalidated |

## Attribution

* The ASR and ECAPA figures are **ONNX Runtime vs PyTorch**, from `scripts/export_onnx_probe.py` and
  `scripts/export_ecapa_probe.py`. The Rust probes for those components check shape and finiteness
  only. They are not Python-versus-Rust parity results.
* The Vocos waveform figure comes from comparing 16-bit WAV files, so it cannot show agreement finer
  than one 16-bit step. **Precise float32 Vocos parity is not established.** The Rust `vocos-probe`
  prints six decimals, which is too coarse; do not quote a figure such as `4.70e-6`. Do not run
  `vocos-probe` in the project tree — it overwrites `benchmarks/vocos_rust.wav`.
* The DiT figures are single-point comparisons with random Gaussian inputs at `t=1, r=0, offset=0`.
  They cover no cache and no multi-chunk sequence.

## R0 reference reproducibility

Not a performance benchmark. Recorded here so the two result sets are not confused:
`reports/streaming_v1/<preset>/run_{a,b,c}` reproduce byte-identically for both presets
(`scripts/reference/check_reproducibility.py`). See `docs/REFERENCE_PROFILES.md` and
`docs/R0_CLOSEOUT.md`.
