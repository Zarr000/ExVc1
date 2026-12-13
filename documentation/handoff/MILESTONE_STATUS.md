# ExVc1 Milestone Status

## M0 — Environment and Repository Audit

**Status: COMPLETE**

Evidence:

- Workspace, Windows, CPU, RAM, GPU, toolchain, disk, and source state were inspected.
- The upstream commit and environment versions are recorded in `docs/DEVELOPMENT_LOG.md`.
- The root project is not a Git repository; only `upstream/MeanVC2/` is a Git checkout.

## M1 — Upstream Acquisition

**Status: COMPLETE**

Evidence:

- Official source cloned at `13acf84c1bf135ea5edad9c245b345289b06b33e`.
- Official Hugging Face assets, ECAPA fine-tune, WavLM assets, and model manifests exist and are checksummed.
- Upstream checkout is clean.
- License gaps are documented.

## M2 — Python Reference Implementation

**Status: COMPLETE**

Evidence:

- Python 3.11 virtual environment exists.
- `scripts/run_python_baseline.py` runs both official presets on CPU and CUDA.
- Baseline WAV/mel outputs and report metrics exist in `benchmarks/`.

The baseline is synthetic and component-level, not a real-speaker quality study.

## M3 — Architecture and Portability Audit

**Status: PARTIAL**

Evidence:

- Architecture and component matrix exist in `docs/UPSTREAM_ARCHITECTURE.md`, `docs/MODEL_COMPONENTS.md`, and `docs/RUNTIME_BACKEND_DECISION.md`.
- ONNX Runtime is operational for ASR, ECAPA partition, and DiT.
- Actual full operator coverage and final backend decision for the complete pipeline are not established.

## M4 — Rust Foundation

**Status: COMPLETE**

Evidence:

- Rust workspace and core, audio, ASR, speaker, decoder, vocoder, and runtime crates exist.
- Asset manifest verification, WAV/resampling, formatting, Clippy, and tests pass.
- This milestone is complete for the foundation, not for full neural inference.

## M5 — Neural Component Porting

**Status: PARTIAL**

> **Attribution note (R0 closeout):** the ASR and ECAPA figures below are **ONNX Runtime vs
> PyTorch** from `scripts/export_onnx_probe.py` / `scripts/export_ecapa_probe.py`, not
> Python-vs-Rust. The Rust probes for those components check shape and finiteness only. The Vocos
> waveform figure is a 16-bit WAV comparison; precise float32 Vocos parity is not established. See
> `docs/R0_CLOSEOUT.md`.

Verified progress:

- Fast-U2++ 80 ms/160 ms ASR ONNX graphs and Rust ONNX Runtime integration pass shape/probe checks.
- ASR ONNX parity: 80 ms max absolute error `1.430511e-06`; 160 ms max absolute error `1.907348e-06`.
- Vocos official weights converted to safetensors and reconstructed in Rust.
- Vocos fixed-mel 30560-frame parity is measured; 16-bit WAV max absolute error `3.0517578125e-5`, RMSE `2.1593305064e-5`, SNR `51.2937 dB`.
- 40 ms and 120 ms DiT no-cache ONNX graphs export and execute through Rust.
- 40 ms DiT velocity max absolute error `1.907348e-6`; 120 ms max absolute error `1.668930e-6`.
- ECAPA-only ONNX graph exports and executes through Rust with 256-dim finite output; max absolute error `9.573996e-7`.
- 40 ms KV-cache ONNX graph exports with explicit key/value inputs and outputs.

Known blockers:

- Full WavLM/ECAPA ONNX export fails on `aten::pad_sequence`.
- Dynamic KV-cache shape growth and bounded streaming continuity are not validated.
- Component orchestration exists only through the R1 mel boundary (see below); full
  WavLM/ECAPA → BN → DiT → Vocos conversion is absent.

## R1 — Streaming Integration

**Status: COMPLETE for the integration boundary; PARTIAL for the full engine**

Evidence:

- `VcSession` in `crates/exvc1-runtime/src/lib.rs` owns Fbank, stateful ASR, BN
  interpolation, BN lookahead, and DiT ODE state for one stream.
- `DitOde` in `crates/exvc1-decoder/src/lib.rs` runs the two-step upstream ODE against
  the existing no-cache ONNX graphs.
- `crates/exvc1-runtime/tests/r1_integration.rs` replays both `streaming_v1` presets
  from raw WAV and checks conditions and the first DiT mel.
- Recorded `bn_up` replay reproduces every condition exactly (`0.0` max absolute error):
  52 windows at 40 ms, 16 at 120 ms.
- Raw-WAV condition error is `8.1837e-5` (40 ms) and `7.6890e-5` (120 ms); first DiT mel
  error is `1.0729e-6` and `2.1458e-6`.
- Direct DiT velocity fixtures check at `1.9073e-6` (40 ms) and `1.6689e-6` (120 ms).
- File-mode EOF is explicit; realtime/drop does not flush. Empty BN chunks drain
  nothing. Reset clears every owned state.

Remaining work:

- WavLM/ECAPA speaker encoding, Vocos, audio I/O, and resampling are not integrated.
- The no-cache DiT path matches upstream only on the first condition window. Later
  windows need the KV-cache graph and a validated cache contract.
- No realtime, latency, memory, low-end, or 4 GB claim is supported by measurement.

See `docs/R1_INTEGRATION.md`.

## M6 — Full Rust Inference Engine

**Status: BLOCKED**

Evidence:

- `exvc1 convert` and `exvc1 stream` remain unavailable in `crates/exvc1-runtime/src/main.rs`.
- `VcSession` implements the native Fbank → ASR → BN → DiT-mel path, but there is no
  raw-WAV → full reference embedding → BN → DiT → Vocos Rust-native pipeline and no
  waveform output.
- WavLM export and cache growth remain unresolved.

## M7 — Quality Improvement

**Status: NOT STARTED**

No controlled quality-improvement experiment or statistically meaningful authorized-speech comparison is present.

## M8 — Performance Optimization

**Status: NOT STARTED**

No peak-RAM, sustained CPU, 4 GB constrained-memory, low-end CPU, or gaming compatibility benchmark exists. Component fixtures and synthetic CLI benchmarks are not evidence for M8.

## M9 — Release Candidate

**Status: BLOCKED**

No complete native inference pipeline, release packaging, Windows installation package, or end-to-end parity report exists.
