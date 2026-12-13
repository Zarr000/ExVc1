# Claude Handoff

## Purpose

ExVc1 is a Rust-native derivative of ASLP-lab's MeanVC2. The end goal is offline and streaming voice conversion on Windows with low CPU/RAM usage. The current repository is not yet a complete Rust-native inference engine.

## Start with these files

1. `docs/DEVELOPMENT_LOG.md`
2. `docs/ROADMAP.md`
3. `docs/NUMERICAL_PARITY.md`
4. `documentation/handoff/MILESTONE_STATUS.md`
5. `Cargo.toml`
6. `crates/exvc1-runtime/src/main.rs`
7. `crates/exvc1-asr/src/lib.rs`
8. `crates/exvc1-speaker/src/lib.rs`
9. `crates/exvc1-decoder/src/lib.rs`
10. `crates/exvc1-vocoder/src/lib.rs`
11. `scripts/run_python_baseline.py`
12. `upstream/MeanVC2/src/infer/dit_kvcache.py`
13. `upstream/MeanVC2/runtime/src/speaker.py`

Inspect source before proposing changes. Do not assume documentation supersedes implementation.

## Verified completed work

- Rust workspace and asset verification.
- Python 3.11 baseline with both official VC presets.
- ASR 80 ms/160 ms ONNX export and Rust ONNX Runtime probes.
- ECAPA partition ONNX export and Rust probe.
- DiT 40 ms/120 ms no-cache ONNX export and Rust parity probes.
- 40 ms DiT cache graph export.
- Vocos Rust ConvNeXt/ISTFT reconstruction and fixed-fixture parity.
- Formatting, Clippy, Rust tests, and asset verification pass.

## Critical blockers

- Full WavLM/ECAPA ONNX export fails on `aten::pad_sequence`.
- KV-cache growth and bounded streaming state are unvalidated.
- No raw-WAV end-to-end Rust conversion pipeline exists.
- `exvc1 convert` and `exvc1 stream` are not complete.
- Low-end 4 GB RAM and gaming compatibility are unmeasured.

## Working rules

- Preserve `upstream/MeanVC2/` unchanged.
- Preserve ASLP-lab attribution and Apache 2.0/third-party notices.
- Do not modify model weights or ONNX binaries without an explicit source change and documentation.
- Keep Python as the numerical oracle until Rust parity is proven.
- Use identical inputs and fixed seeds for component and audio comparisons.
- Report max absolute error, RMSE, and SNR where relevant; do not weaken tolerances to pass tests.
- Do not claim native Rust inference if essential components invoke Python.
- Do not fabricate 4 GB, real-time, GPU, or quality improvements.
- Work in small reviewable milestones with a test and documentation update after each component.
- Continue independent work when one external dependency blocks a milestone, but record the exact unresolved blocker.
