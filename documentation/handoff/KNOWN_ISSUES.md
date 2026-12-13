# ExVc1 Known Issues

## 1. Full WavLM/ECAPA ONNX export fails

- **Evidence:** `scripts/export_speaker_probe.py` stops at `UnsupportedOperatorError: aten::pad_sequence`.
- **Relevant files:** `scripts/export_speaker_probe.py`, `upstream/MeanVC2/runtime/src/speaker.py`, `.venv/Lib/site-packages/s3prl/upstream/wavlm/expert.py`.
- **Impact:** Rust cannot obtain a speaker embedding from raw WAV through a complete WavLM graph.
- **Dependencies:** WavLM export partition or custom Rust/Python orchestration.
- **Investigation:** Replace Python-level `pad_sequence` tracing with fixed-batch WavLM inputs or export WavLM and ECAPA as independently validated partitions.

## 2. ECAPA only exports a feature-to-embedding partition

- **Evidence:** `scripts/export_ecapa_probe.py` exports a graph accepting `[1,1024,frames]`.
- **Relevant files:** `scripts/export_ecapa_probe.py`, `crates/exvc1-speaker/`.
- **Impact:** WavLM hidden-state extraction and weighted hidden-state selection are still outside the Rust ECAPA graph.
- **Dependencies:** A validated WavLM partition or independently implemented WavLM feature extraction.

## 3. Dynamic KV-cache growth is not validated

- **Evidence:** `scripts/export_dit_cache_probe.py` exports fixed cache shapes. `docs/DEVELOPMENT_LOG.md` records that bounded cache growth is unvalidated.
- **Relevant files:** `scripts/export_dit_cache_probe.py`, `crates/exvc1-decoder/`, upstream `src/infer/dit_kvcache.py`.
- **Impact:** Streaming continuity and bounded memory may be incorrect.
- **Dependencies:** Repeated cache state tests across chunks and an explicit cache lifecycle contract.

## 4. No full Rust offline/streaming pipeline

- **Evidence:** `exvc1 convert` and `exvc1 stream` are absent or placeholders; no raw-WAV end-to-end Rust orchestration exists.
- **Relevant files:** `crates/exvc1-runtime/src/main.rs`, ASR/ECAPA/DiT/Vocos crates.
- **Impact:** Component probes cannot be described as a complete inference engine.
- **Dependencies:** Working speaker/WavLM path, BN extraction integration, mel synthesis, Vocos integration, and streaming state.

## 5. Vocos parity is fixed-fixture only

- **Evidence:** `benchmarks/RESULTS.md` records 30560-frame fixture results. There is no natural-speech, noise, or multi-duration waveform test.
- **Relevant files:** `crates/exvc1-vocoder/`, `scripts/probe_vocos.py`.
- **Impact:** The Rust Vocos implementation is promising but not established for general audio quality.
- **Dependencies:** Authorized real speech fixtures and tolerance/SNR validation across durations and mel ranges.

## 6. Development log contains stale and corrected Vocos statements

- **Evidence:** `docs/DEVELOPMENT_LOG.md` includes an initial large-error report and later corrected results.
- **Impact:** A reader may see contradictory status.
- **Dependencies:** Documentation cleanup; no implementation change required.

## 7. Malformed asset acquisition table

- **Evidence:** `docs/ACQUISITION_MANIFEST.md` contains a malformed WavLM table row.
- **Impact:** The handoff may lose or misread source provenance.
- **Dependencies:** Documentation cleanup only.

## 8. License files absent

- **Evidence:** No `LICENSE`, `COPYING`, or `NOTICE` exists in `upstream/MeanVC2/` or the ExVc1 root.
- **Impact:** Attribution and redistribution obligations are unresolved.
- **Dependencies:** Upstream/asset legal review and creation of a root notice package.

## 9. 4 GB and gaming compatibility are not measured

- **Evidence:** Existing baseline hardware is 16 GB RAM with RTX 4050.
- **Impact:** Low-end and gaming claims are unsupported.
- **Dependencies:** Constrained-memory and sustained workload tests on representative hardware.

## 10. Python dependencies are not fully reproducible

- **Evidence:** `upstream/MeanVC2/requirements.txt` contains an unresolved fairseq/omegaconf constraint, and no Python lock file exists in ExVc1.
- **Impact:** Fresh environment setup may differ.
- **Dependencies:** A source-controlled compatible Python constraints file or lock workflow.
