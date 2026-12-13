# Source-Only ZIP Contents

## 1. Purpose of the source-only ZIP

The source-only ZIP is intended for source review and implementation handoff by another coding assistant. It must reproduce the Rust/Python source, documentation, validation scripts, model configuration metadata, synthetic fixtures, and benchmark Markdown needed for audit.

It is not a model-distribution package. The ZIP does not need to contain the large upstream weights, generated ONNX graphs, or local virtual/build environments.

## 2. Exact folders and files to include

### Rust workspace

Include:

- `Cargo.toml`
- `Cargo.lock`
- `crates/exvc1-core/`
- `crates/exvc1-audio/`
- `crates/exvc1-asr/`
- `crates/exvc1-speaker/`
- `crates/exvc1-decoder/`
- `crates/exvc1-vocoder/`
- `crates/exvc1-runtime/`
- `.gitignore`
- `README.md`

Do not include `target/`.

### Python reference and export source

Include:

- `scripts/run_python_baseline.py`
- `scripts/export_onnx_probe.py`
- `scripts/export_dit_probe.py`
- `scripts/export_dit_cache_probe.py`
- `scripts/export_speaker_probe.py`
- `scripts/export_ecapa_probe.py`
- `scripts/probe_vocos.py`
- `upstream/MeanVC2/requirements.txt`

The actual `tools/` directory exists but is empty. It is not necessary to add it to the source ZIP solely to preserve the empty directory.

### Tests and synthetic fixtures

Include:

- `tests/fixtures/synthetic_source.wav` (64,044 bytes)
- `tests/fixtures/authorized_synthetic_reference.wav` (64,044 bytes)

Both are synthetic WAV fixtures used by the Python baseline and are not real-person voice data.

### Technical documentation

Include the complete contents of:

- `docs/UPSTREAM_ARCHITECTURE.md`
- `docs/MODEL_COMPONENTS.md`
- `docs/DATA_FLOW.md` if present at ZIP creation time
- `docs/DEPENDENCY_AUDIT.md` if present at ZIP creation time
- `docs/ACQUISITION_MANIFEST.md`
- `docs/MODEL_ASSETS.md`
- `docs/LICENSE_AUDIT.md`
- `docs/IMPROVEMENT_RESEARCH.md` if present at ZIP creation time
- `docs/EXPERIMENT_LOG.md` if present at ZIP creation time
- `docs/RUST_PORTING.md`
- `docs/NUMERICAL_PARITY.md`
- `docs/RUNTIME_BACKEND_DECISION.md`
- `docs/LOW_END_COMPATIBILITY.md` if present at ZIP creation time
- `docs/TESTING.md`
- `docs/ROADMAP.md`
- `docs/DEVELOPMENT_LOG.md`

The filesystem audit found these existing `docs/` files:

- `ACQUISITION_MANIFEST.md`
- `DEVELOPMENT_LOG.md`
- `LICENSE_AUDIT.md`
- `MODEL_ASSETS.md`
- `MODEL_COMPONENTS.md`
- `NUMERICAL_PARITY.md`
- `ROADMAP.md`
- `RUNTIME_BACKEND_DECISION.md`
- `RUST_PORTING.md`
- `TESTING.md`
- `UPSTREAM_ARCHITECTURE.md`

Names listed as “if present” were not found and must not be invented or generated for this handoff.

Include all handoff files currently present:

- `documentation/handoff/PROJECT_OVERVIEW.md`
- `documentation/handoff/REPOSITORY_STRUCTURE.md`
- `documentation/handoff/MILESTONE_STATUS.md`
- `documentation/handoff/ASSET_MANIFEST.md`
- `documentation/handoff/BUILD_AND_TEST.md`
- `documentation/handoff/KNOWN_ISSUES.md`
- `documentation/handoff/CLAUDE_HANDOFF.md`
- `documentation/handoff/ZIP_CONTENTS.md`
- `documentation/handoff/ACTUAL_PROJECT_TREE.txt`

`ACTUAL_PROJECT_TREE.txt` is 2,991,821 bytes and documents the actual project tree. It is retained because this handoff explicitly requires all handoff documentation, but it should not be treated as source code.

### Asset manifests and metadata

Include:

- `assets/manifest.json`
- `docs/ACQUISITION_MANIFEST.md`
- `docs/MODEL_ASSETS.md`
- `docs/LICENSE_AUDIT.md`
- `assets/upstream-models/wavlm_large_cfg.pt` (1,856 bytes; a small generated configuration metadata file)
- `assets/upstream-models/.gitkeep`

Do not include the large files under `assets/upstream-models/`.

### Markdown benchmark reports

Include:

- `benchmarks/PYTHON_BASELINE.md`
- `benchmarks/RESULTS.md`

### Benchmark binaries and fixtures

The `benchmarks/` directory is not to be excluded wholesale. Include these small component/Python baseline fixtures that are useful for reproducing the documented parity checks:

- `benchmarks/baseline_40ms_cpu.wav` (61,164 bytes)
- `benchmarks/baseline_40ms_cuda.wav` (61,164 bytes)
- `benchmarks/baseline_120ms_cpu.wav` (61,164 bytes)
- `benchmarks/baseline_120ms_cuda.wav` (61,164 bytes)
- `benchmarks/baseline_40ms_cpu_mel.npy` (61,568 bytes)
- `benchmarks/baseline_40ms_cuda_mel.npy` (61,568 bytes)
- `benchmarks/baseline_120ms_cpu_mel.npy` (61,568 bytes)
- `benchmarks/baseline_120ms_cuda_mel.npy` (61,568 bytes)
- `benchmarks/vocos_mel.bin` (61,440 bytes)
- `benchmarks/vocos_real.bin` (246,528 bytes)
- `benchmarks/vocos_imag.bin` (246,528 bytes)
- `benchmarks/vocos_istft_center_python.bin` (122,240 bytes)
- `benchmarks/vocos_python.bin` (122,240 bytes)
- `benchmarks/vocos_python.wav` (61,164 bytes)
- `benchmarks/vocos_rust.wav` (61,164 bytes)

These files are permitted synthetic/reference artifacts. They are not model weights.

### ONNX fixture `.bin` files

Include the small, direct DiT fixture files under `assets/onnx/`:

- `assets/onnx/dit_40ms_x.bin` (2,560 bytes)
- `assets/onnx/dit_40ms_cond.bin` (8,192 bytes)
- `assets/onnx/dit_40ms_spks.bin` (1,024 bytes)
- `assets/onnx/dit_40ms_velocity.bin` (2,560 bytes)
- `assets/onnx/dit_120ms_x.bin` (5,120 bytes)
- `assets/onnx/dit_120ms_cond.bin` (16,384 bytes)
- `assets/onnx/dit_120ms_spks.bin` (1,024 bytes)
- `assets/onnx/dit_120ms_velocity.bin` (5,120 bytes)

These are parity fixtures. They are not ONNX external tensor data.

### Upstream MeanVC2 source

Include `upstream/MeanVC2/` source content needed for audit, except internal `.git/` metadata, caches, temporary files, and generated `__pycache__/` directories.

Actual source folders found:

- `upstream/MeanVC2/src/`
- `upstream/MeanVC2/preprocess/`
- `upstream/MeanVC2/runtime/`
- `upstream/MeanVC2/scripts/`
- `upstream/MeanVC2/example/`
- `upstream/MeanVC2/figs/`

Include actual top-level source/configuration files:

- `README.md`
- `default_config.yaml`
- `defaults.ini`
- `initialization.py`
- `requirements.txt`

`upstream/MeanVC2/` currently has no `LICENSE`, `COPYING`, or `NOTICE` file. Preserve upstream README attribution and do not imply this absence proves an Apache 2.0 license is invalid or that the upstream source is unlicensed. Review `docs/LICENSE_AUDIT.md` before redistribution.

## 3. Exact folders and file patterns to exclude

Always exclude:

- `.venv/`
- `target/`
- `.git/` from the project root and, for a source-only artifact, optional upstream `.git/`
- `__pycache__/`
- `*.pyc`
- `*.pyo`
- `.env`
- `*.env`
- `*.pem`
- `*.key`
- `*.secret`
- `*.token`
- Credentials, API keys, tokens, private configuration, or unrelated personal files

### Model and checkpoint weights

Exclude all files in `assets/upstream-models/` except:

- `.gitkeep`
- `wavlm_large_cfg.pt` metadata

Also exclude these actual large weight names:

- `assets/upstream-models/fastu2pp_80ms.pt`
- `assets/upstream-models/fastu2pp_160ms.pt`
- `assets/upstream-models/meanvc2_40ms_40ms.safetensors`
- `assets/upstream-models/meanvc2_120ms_40ms.safetensors`
- `assets/upstream-models/vocos.pt`
- `assets/upstream-models/vocos.safetensors`
- `assets/upstream-models/wavlm_large_finetune.pth`
- `assets/upstream-models/wavlm-large-pytorch_model.bin`

### Binary ONNX exports

Exclude every large `.onnx` currently under `assets/onnx/`:

- `fastu2pp_80ms.onnx`
- `fastu2pp_160ms.onnx`
- `dit_40ms_no_cache.onnx`
- `dit_120ms_no_cache.onnx`
- `dit_40ms_cache.onnx`
- `ecapa_only.onnx`

The original `.onnx` files remain in the local project and are not deleted or modified.

### Diagnostic benchmark binaries

Exclude these low-priority diagnostic intermediate `.bin` files unless a future task explicitly needs to replay them:

- `benchmarks/vocos_embed_python.bin`
- `benchmarks/vocos_normed_python.bin`
- `benchmarks/vocos_block0_python.bin`
- `benchmarks/vocos_backbone_python.bin`
- `benchmarks/vocos_spectrum_python.bin`

The original local files remain unchanged.

### Cache and temporary artifacts

Exclude:

- `.venv/`
- `target/`
- Python `__pycache__/`
- `*.pyc`
- `.pytest_cache/`
- `.mypy_cache/`
- `.ruff_cache/`
- Rust incremental build outputs
- Temporary logs and tool output directories

## 4. Asset handling policy

The asset inventory is established by live filesystem inspection and `assets/manifest.json`.

The source ZIP should include metadata and checksums, not the model binaries. The local asset directories must remain intact:

- `assets/upstream-models/`
- `assets/onnx/`

No ONNX external-data `.data` file relationship was found in the current `assets/onnx/` inventory. The `.bin` files there are small DiT parity fixtures, not external ONNX tensor data.

The retained small `wavlm_large_cfg.pt` is metadata; it is not a model checkpoint.

## 5. Benchmark handling policy

`benchmarks/` must not be excluded wholesale.

- Keep both Markdown reports: `PYTHON_BASELINE.md` and `RESULTS.md`.
- Keep Python 40 ms/120 ms `.wav` and `.npy` baseline outputs because they are 61 KB or less.
- Keep the core Vocos mel, spectrum, ISTFT, and final-WAV fixtures because they are individually small and support reproduction of the measured parity checks.
- Exclude only diagnostic intermediate Vocos tensors larger than the core fixtures unless specifically requested.
- Do not include unauthorized or real-person voice recordings. The known synthetic test fixtures are explicitly listed.

The benchmark results in existing Markdown are historical evidence and must not be rewritten or treated as new test results.

## 6. Upstream MeanVC2 attribution and license notes

Include upstream source with attribution to ASLP-lab.

The upstream source commit is recorded as `13acf84c1bf135ea5edad9c245b345289b06b33e`.

The upstream README identifies MeanVC2 as Apache License 2.0, but no `LICENSE`, `COPYING`, or `NOTICE` file was found in the live upstream checkout. Do not remove or alter this attribution information.

Before redistribution, resolve:

- Missing upstream license text
- External WavLM license terms
- ECAPA fine-tune weight terms
- MeanVC2 model-weight terms
- Zarr Team notice and third-party attribution

Do not claim official affiliation.

## 7. Expected ZIP contents

At minimum, the ZIP should contain:

1. Rust workspace source and manifests.
2. Python reference/export scripts.
3. Synthetic fixture WAV files.
4. `docs/` technical documentation.
5. Every file in `documentation/handoff/`.
6. Small asset manifest and metadata.
7. Small benchmark Markdown and selected synthetic parity artifacts.
8. Upstream MeanVC2 source selected files and directories.
9. `README.md`, `.gitignore`, and the existing `Cargo.lock`.

The ZIP should not contain model weights, generated ONNX graphs, virtual environments, build outputs, secrets, or private data.

## 8. Pre-zip verification checklist

Before creating the ZIP:

- [ ] Confirm `.venv/` is absent.
- [ ] Confirm `target/` is absent.
- [ ] Confirm no `assets/upstream-models/*.pt`, `*.pth`, `*.safetensors`, or `*.bin` model weights are present.
- [ ] Confirm no `assets/onnx/*.onnx` model graph is present unless explicitly justified.
- [ ] Confirm no `.env`, token, credential, private key, or personal file is present.
- [ ] Confirm `assets/manifest.json` and the handoff asset report are included.
- [ ] Confirm `benchmarks/PYTHON_BASELINE.md` and `benchmarks/RESULTS.md` are included.
- [ ] Confirm synthetic fixture WAV files are included only if authorized.
- [ ] Confirm upstream `README.md`, source, config, and requirements are included.
- [ ] Confirm upstream and ExVc1 attribution text is included.
- [ ] Confirm M6–M9 are not described as complete.
- [ ] Confirm M5 remains described as PARTIAL where WavLM ONNX, cache growth, and end-to-end orchestration remain unresolved.
- [ ] Compare the ZIP manifest against `ASSET_MANIFEST.md`, `MILESTONE_STATUS.md`, `BUILD_AND_TEST.md`, `KNOWN_ISSUES.md`, `CLAUDE_HANDOFF.md`, and `PROJECT_OVERVIEW.md`.

## 9. Current status consistency

The ZIP policy follows the current repository evidence:

- M5 has implemented component-level ASR, ECAPA, DiT, and Vocos work, but it is not complete end-to-end.
- M6 is blocked by missing end-to-end Rust orchestration.
- M7 is not started.
- M8 is not measured.
- M9 is blocked.
- WavLM ONNX export currently fails on `aten::pad_sequence`.
- Dynamic cache growth and end-to-end streaming orchestration remain unvalidated.
