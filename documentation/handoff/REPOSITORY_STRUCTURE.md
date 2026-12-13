# Repository Structure

## Root

| Path | Purpose | Source-only ZIP |
|---|---|---|
| `Cargo.toml` | Rust workspace definition | Include |
| `Cargo.lock` | Resolved Rust dependency lock | Include |
| `.gitignore` | Excludes virtual environment, target, model assets, and fixtures | Include |
| `README.md` | Brief project/attribution overview | Include |
| `crates/` | Rust workspace source | Include |
| `scripts/` | Python baseline and ONNX/export probes | Include |
| `docs/` | Existing architecture, audit, parity, testing, and benchmark notes | Include |
| `benchmarks/` | Baseline reports and generated fixture/WAV artifacts | Include source reports and permitted fixtures; exclude temporary binaries unless justified |
| `tests/fixtures/` | Synthetic WAV fixtures | Include if authorized and small |
| `assets/manifest.json` | Asset size/SHA-256 manifest | Include |
| `assets/upstream-models/` | Large upstream/model weights | Exclude large binaries from source-only ZIP |
| `assets/onnx/` | Exported ONNX graphs and binary parity fixtures | Exclude large ONNX binaries unless specifically justified |
| `.venv/` | Local Python virtual environment | Exclude |
| `target/` | Rust build artifacts | Exclude |
| `upstream/MeanVC2/` | Official upstream source checkout | Include or exclude as explicit upstream submodule? Include source if ZIP is meant to reproduce upstream; do not modify |
| `documentation/handoff/` | External-audit handoff package | Include |

## Rust crates

| Crate | Purpose | Status |
|---|---|---|
| `exvc1-core` | Asset manifest loading and SHA-256/size verification | Implemented and tested |
| `exvc1-audio` | WAV reading/writing and linear resampling | Implemented and unit tested |
| `exvc1-asr` | ONNX Runtime Fast-U2++ ASR wrapper | Implemented for 80 ms and 160 ms probes |
| `exvc1-speaker` | ONNX Runtime ECAPA-only partition wrapper | Implemented for fixed/partitioned features |
| `exvc1-decoder` | ONNX Runtime DiT no-cache wrapper | Implemented for 40 ms/120 ms probes |
| `exvc1-vocoder` | Vocos weight loading, ConvNeXt reconstruction, and ISTFT | Component implementation; not full pipeline |
| `exvc1-runtime` | CLI and component probes | Implemented honestly; `convert` and `stream` do not claim native completion |

## Python scripts

- `scripts/run_python_baseline.py`: Python 40 ms/120 ms end-to-end reference fixture runner.
- `scripts/export_onnx_probe.py`: earlier ASR/Vocos export probe.
- `scripts/export_dit_probe.py`: no-cache DiT ONNX export/parity probe.
- `scripts/export_dit_cache_probe.py`: 40 ms KV-cache graph export probe.
- `scripts/export_speaker_probe.py`: full speaker export attempt; currently blocked.
- `scripts/export_ecapa_probe.py`: partitioned ECAPA export and validation.
- `scripts/probe_vocos.py`: fixed Vocos mel fixture and Python reference outputs.

## Important existing documentation

- `docs/DEVELOPMENT_LOG.md`: chronological implementation evidence, including later corrections. It contains an older initial Vocos blocker report and later corrected results; use the 2026-12-12 sections for current status.
- `docs/ROADMAP.md`: milestone state summary.
- `docs/NUMERICAL_PARITY.md`: component parity summary.
- `docs/RUST_PORTING.md`: export and porting state.
- `docs/MODEL_COMPONENTS.md`: architecture/portability matrix.
- `docs/LICENSE_AUDIT.md`: attribution/license unresolved items.
- `docs/ACQUISITION_MANIFEST.md`: acquisition records; contains a malformed external-asset table row that should be corrected in a later documentation cleanup.

## Generated directories

- `.venv/`: local Python 3.11 environment, approximately 5.60 GB at audit time; excluded.
- `target/`: local Rust build output, approximately 2.02 GB at audit time; excluded.
