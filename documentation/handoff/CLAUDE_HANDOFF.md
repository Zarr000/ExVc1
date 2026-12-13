# Claude Handoff

## Purpose

ExVc1 is a Rust-native derivative of ASLP-lab's MeanVC2. The end goal is offline and
streaming voice conversion on Windows with low CPU/RAM usage. The repository is **not**
yet a complete Rust-native inference engine. R1 connects the native Fbank, stateful
ASR, BN interpolation, BN buffer, and DiT ODE at the mel boundary; WavLM/ECAPA, Vocos,
audio I/O, and the KV cache remain outside that boundary.

## Start with these files

1. `docs/R1_INTEGRATION.md`
2. `docs/DEVELOPMENT_LOG.md`
3. `docs/ROADMAP.md`
4. `docs/NUMERICAL_PARITY.md`
5. `documentation/handoff/MILESTONE_STATUS.md`
6. `crates/exvc1-runtime/src/lib.rs`
7. `crates/exvc1-runtime/tests/r1_integration.rs`
8. `crates/exvc1-decoder/src/lib.rs`
9. `crates/exvc1-decoder/src/bn_buffer.rs`
10. `crates/exvc1-asr/src/lib.rs`
11. `crates/exvc1-audio/src/fbank.rs`
12. `crates/exvc1-runtime/src/main.rs`
13. `upstream/MeanVC2/runtime/run_rt.py`
14. `reports/streaming_v1/`

Inspect source before proposing changes. Do not assume documentation supersedes
implementation.

## Verified completed work

- Rust workspace, asset verification, formatting, Clippy, and tests.
- Python 3.11 streaming reference profile (`streaming_v1`) for both presets.
- Native Kaldi-compatible Fbank with committed parity tests.
- Stateful 80 ms/160 ms ASR ONNX integration with attention/convolution caches.
- BN interpolation with exact recorded-fixture parity.
- DiT BN lookahead buffer with exact normal/EOF condition parity.
- R1 `VcSession` orchestration: per-stream Fbank -> ASR -> interpolation -> BN buffer ->
  condition -> two-step DiT ODE, with explicit file-mode EOF.
- Model-backed integration tests for both presets, including exact condition replay and
  first-window DiT mel checks.

## Critical blockers

- Full WavLM/ECAPA ONNX export fails on `aten::pad_sequence`; the R1 session takes a
  256-float speaker embedding as input.
- No Rust KV-cache contract. The no-cache DiT path matches upstream only for the first
  condition window; later windows are not upstream-equivalent.
- No raw-WAV end-to-end Rust conversion pipeline: no speaker encoder, Vocos, resampling,
  or audio I/O integration.
- `exvc1 convert` and `exvc1 stream` are not complete.
- Low-end 4 GB RAM, real-time, and gaming compatibility are unmeasured.

## Working rules

- Preserve `upstream/MeanVC2/` unchanged.
- Preserve ASLP-lab attribution and Apache 2.0/third-party notices.
- Do not modify model weights or ONNX binaries without an explicit source change and
  documentation.
- Keep Python as the numerical oracle until Rust parity is proven.
- Use identical inputs and fixed seeds for component and audio comparisons.
- Report max absolute error, RMSE, and SNR where relevant; do not weaken tolerances to
  pass tests.
- Do not claim native Rust inference if essential components invoke Python.
- Do not fabricate 4 GB, real-time, GPU, or quality improvements.
- Work in small reviewable milestones with a test and documentation update after each
  component.
- Continue independent work when one external dependency blocks a milestone, but record
  the exact unresolved blocker.
