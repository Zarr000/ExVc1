# Development Log

## 2026-12-17 M5-A2 WavLM-Large + ECAPA ONNX export (PASS, A2 only)

- Added `scripts/export_wavlm_onnx.py` (manifest preflight, checkpoint/config
  consistency, single-utterance wrapper around the actual upstream modules that
  bypasses only S3PRL list-batching `aten::pad_sequence`, legacy TorchScript
  export with dynamic sample/frame axes, no-overwrite guard, graph contract
  inspection). Exported `assets/onnx/wavlm_ecapa_v1.onnx`: 1,296,383,814 bytes,
  SHA-256 `806b1c568a08c6fe927572779c33f9381bb2d434350d96c21ed27b76a4055dcc`,
  opset 17 / IR 8, 5,716 nodes, standard ops only, no external tensor data,
  `onnx.checker` PASS. Pinned in `assets/manifest.json` as
  `wavlm_ecapa_v1_onnx`.
- Added `scripts/validate_wavlm_onnx.py` (separate reference and ORT stages;
  independent upstream `model(wav)` path with passive hidden-state hooks,
  `_get_feat` aggregate, CPU ONNX Runtime session, structural/contract checks,
  repeatability, per-output metrics). Result: PASS at 8,000 / 16,000 / 24,000
  samples (24 / 49 / 74 frames), 27/27 outputs pass each length under
  `atol=1e-4, rtol=1e-4` peak-relative gate; `wavlm_features` max abs
  `2.899e-4`/`3.700e-4`/`3.471e-4` (relative `2.2e-6`/`2.9e-6`/`2.8e-6`),
  `speaker_embedding` max abs `6.191e-6`/`4.984e-6`/`4.143e-6`, repeatability
  bitwise exact at max abs `0.0`. Single-utterance `F.layer_norm` wrapper was
  bitwise exact to upstream for all outputs; manual-norm lowering shows the
  documented sub-ulp input sensitivity at `hidden_state_23`.
- Added `tests/reference/test_wavlm_onnx_export.py` (8 focused tests: preflight
  hashes/tamper, checkpoint-config consistency, signature/contract rejection,
  fake-model dynamic export/parity/repeatability/no-overwrite, tensor metric
  verdicts, manifest hash checks, repository manifest pin): 8 passed. Reports
  remain Git-ignored under `reports/wavlm_onnx_v1/`; no upstream, existing ONNX
  asset, or ECAPA behavior changed. A2 only; no Rust integration or complete
  speaker inference claimed.

## 2026-12-17 M5-B B4 full Rust/Python sequential parity (PASS)

- Added `scripts/reference/b4_sequential_parity.py`, an independent Python
  reference generator that drives the pinned upstream `runtime/run_rt.py`
  `VCRunner._vc_step` path (`runtime/src/dit.py`, `runtime/src/modules.py`),
  never reads Rust output, and records pre-step per-layer K/V, both ODE eval
  velocities/x/caches, final x, post-step K/V, cache lengths/caps, offsets,
  noise-cache state, GTM K/V, and emitted mel for both presets. Seed `20261216`,
  8 sequential windows per preset, plus a 4-window real prefix and 3 seeded
  reset-boundary steps. Generated 1,060 files in the ignored
  `reports/dit_kv_v1/b4_reference`; `upstream_unchanged: true`. Regenerating
  into a second directory produced byte-identical SHA-256 for all 1,060 tensor
  files (only the manifest timestamp differed).
- Added the opt-in `#[cfg(test)]` harness
  `crates/exvc1-decoder/src/b4_parity_tests.rs` (`b4_rust_sequential_parity`,
  reference path via `EXVC1_B4_REFERENCE_DIR`; skips cleanly when absent). It
  compares the cached Rust path against only the Python `.npy` expectations and
  writes the ignored `reports/dit_kv_v1/b4_report/rust_parity_report.json`.
  Result: **PASS**, 1,624 comparisons, 0 failures; both presets pass all
  window, reset, and regression checks.
- Numerical results under the documented cross-framework cached tolerance
  `1e-4` (matching B2-B's `PARITY_MAX_ABS_TOL`; B4 worst `1.287e-5` max abs and
  `2.697e-6` normalized relative max, inside the existing measured band):
  40 ms worst absolute `9.059906e-6` (`reset/prefix_post/v2`), worst relative
  L2 `1.617659e-6`, worst normalized relative max `2.290618e-6`; 120 ms worst
  absolute `1.287460e-5` (`reset/prefix_post/v3`), worst relative L2
  `1.906719e-6`, worst normalized relative max `2.697010e-6`. Per-layer post
  K/V max abs is at most `8.1062e-6` (40 ms) and `1.0252e-5` (120 ms); GTM
  K/V `1.3113e-6`/`1.6689e-6` and `1.1921e-6`/`1.6689e-6` under `1e-5`;
  no-cache DiT fixture velocity `1.9073e-6`/`1.6689e-6` under `1e-5`.
  Offsets, frame counts, caps, noise-cache state, post-step == eval-2 cache
  (88 checks/preset), and reset-zero snapshots are exact.
- Reset boundary (seeded offset over a real re-run saturated prefix; not an
  organic 4000-frame stream): 40 ms offsets before `[3992,3996,4000]`, used
  `[3992,3996,0]`, after `[3996,4000,4]`; 120 ms before
  `[3984,3996,4008]`, used `[3984,3996,0]`, after `[3996,4008,12]`;
  snapshots at reset are zero and rebuilt post frames are `[4,4,4,4]` /
  `[12,12,12,12]`; noise cache survives reset bitwise.
- Regressions pass for both presets: no-cache graph path unchanged; no-cache
  `DitOde` keeps KV empty while offset/noise advance; independent cached
  sessions are bitwise-identical and isolated; cached/no-cache sessions share no
  mutable state; reset does not affect another session; stale snapshots are
  rejected after offset advance and content-preserving reset; malformed inputs
  and a post-latch ORT graph failure leave cache/offset/revision/noise
  unchanged.
- Extended `crates/exvc1-decoder/tests/dit_cache.rs` with
  `graph_error_after_step_latch_does_not_commit_cache_or_noise` and a
  noise-cache-presence assertion in the malformed-condition test; updated
  `scripts/reference/tests/test_reference_tools.py` for the decoder's two
  explicit Rust IO contracts (no-cache and cached v2).
- Verification: `cargo clippy --locked --workspace --all-targets -- -D warnings`
  clean; `cargo test --locked --workspace` 125 passed, 0 failed (B4 reference
  present); changed files rustfmt-clean (`cargo fmt --all -- --check` reports
  only the pre-existing unrelated blank-line diff in
  `crates/exvc1-asr/tests/asr_state.rs:391`, left untouched); Python
  `tests/reference/test_dit_cache_streaming.py` 7 passed;
  `scripts/reference/tests` 24 passed; upstream contract `CONTRACT: OK`;
  fixture registry `registry matches disk`.
- Environment/scope boundary: Windows 10.0.26300, Intel Core i7-13620H, Rust
  1.99.1, ONNX Runtime CPUExecutionProvider; Python 3.11.18/torch 2.5.1+cu121
  CPU 1 thread/ORT 1.32.0. No ONNX assets or upstream files changed; no GPU
  provider, Vocos, speaker-encoder waveform route, organic 4000-frame ONNX
  stream, real-time/performance claim, or full voice conversion/waveform claim.
  See `docs/M5_B_DIT_KV_INSTRUMENTATION.md`.

## 2026-12-16 M5-B B3-B Option B Rust cache integration

- Added `crates/exvc1-decoder/src/gtm.rs`: Rust implementation of upstream
  `GlobalTimbreMemory` from the manifest-pinned `meanvc2_*_40ms.safetensors`
  checkpoints, projected once per session at load. Against the recorded
  `gtm_0.npy` / `gtm_1.npy` fixtures (`tests/gtm_parity.rs`, tolerance `1e-5`),
  max abs is `1.1921e-6`/`1.3113e-6` (40 ms K/V) and
  `1.0729e-6`/`1.6689e-6` (120 ms K/V).
- Extended `crates/exvc1-decoder/src/kv_cache.rs` with `PostStepKv`,
  `CacheError::TransportMismatch`, and `KvCache::commit_final_post_step`, which
  validates the graph's complete post-step cache (per-layer expected length and
  cap, finiteness, retained snapshot suffix bitwise) and stores it directly
  without re-trimming or re-capping. `commit_ode_step` is generic over
  `OdeKvEvaluation` and still commits only eval 2; existing `FreshKv` behavior
  is preserved.
- Extended `crates/exvc1-decoder/src/lib.rs` with v2 graph contract validation,
  `DitCacheStep`, `DitSession::load_cached*`, `DitSession::infer_cached`,
  `DitOde::load_cached*`, and the cached two-evaluation branch. Each step takes
  one immutable `KvSnapshot`; both evaluations use it; only eval 2 is committed;
  offset advances by `chunk_size`; reset at 4000 and the separate noise cache
  follow upstream ordering. `DitSession::infer` and `DitOde::load` remain
  no-cache.
- Added `VcSession::load_cached(onnx_dir, checkpoint, preset, speaker)` in
  `crates/exvc1-runtime/src/lib.rs` (per-session GTM/cache state); existing
  `VcSession::load` still uses the no-cache graph.
- Added tests: `tests/gtm_parity.rs` (2), `tests/dit_cache.rs` (4),
  `tests/kv_cache.rs` post-step/reset cases (29 total), and 2 cached
  `r1_integration.rs` cases (14 total). Measured Rust replay: 8-window final-x
  max abs `1.4305e-6` (40 ms) / `1.8775e-6` (120 ms); cached `VcSession`
  6-window emitted-mel max abs `1.2796e-6` / `1.6838e-6`; direct eval-1/eval-2
  velocity max abs `2.1458e-6`/`2.3842e-6` and `1.9073e-6`/`2.3842e-6`.
- Verification: `cargo fmt --all -- --check` clean; `cargo clippy --locked
  --workspace --all-targets -- -D warnings` clean; `cargo test --locked
  --workspace` 123 passed; Python `tests/reference/test_dit_cache_streaming.py`
  7 passed.
- Scope boundary: B4 Rust sequential parity is not claimed; no live
  Python-vs-Rust full-graph run or organic 4000-frame ONNX stream was performed;
  no benchmarks, real-time, Vocos, speaker-encoder waveform, or full-conversion
  claims. See `docs/M5_B_DIT_KV_INSTRUMENTATION.md`.

## 2026-12-13 R1 streaming integration (runtime boundary)

- Added `VcSession` in `crates/exvc1-runtime/src/lib.rs`: one per-stream owner for
  `FbankStream -> AsrSession/AsrState -> BnInterpolator -> BnBuffer -> DitOde`.
- Preset selection is explicit: VC `DitPreset::Ms40` uses the 80 ms ASR graph and VC
  `DitPreset::Ms120` uses the 160 ms graph; DiT condition choice is never derived from
  the ASR preset name.
- Added `DitOde` in `crates/exvc1-decoder/src/lib.rs` for the two-step no-cache DiT ODE,
  including upstream noise-cache and 4000-offset reset behavior. `DitSession::infer`
  validation is unchanged.
- Added shared-environment loaders (`AsrSession::load_with_environment`,
  `DitSession::load_with_environment`, `exvc1_asr::ort_environment`) because ONNX
  Runtime allows one environment per process.
- Implemented upstream ordering: sample carry, fbank early return, frame carry, ASR,
  empty-BN early return, interpolation, append 16 frames, at most four normal windows,
  consume-then-infer. Empty BN chunks append and drain nothing.
- File-mode EOF is explicit via `flush_eof`; realtime mode does not flush and `Drop`
  does not flush. Short `T > chunk_size` EOF conditions are preserved by `BnBuffer` and
  rejected explicitly by `vc_step` rather than padded.
- `VcSession::reset` clears fbank sample/frame state, ASR caches and offset,
  interpolation cache, BN buffer, DiT offset/noise cache, and scratch vectors.
- Added 12 integration tests in `crates/exvc1-runtime/tests/r1_integration.rs`:
  exact recorded-`bn_up` condition replay, raw-WAV pipelines for both presets,
  first DiT mel, empty-chunk/no-drain, four-window cap, short streams, reset,
  session isolation, drop/EOF behavior, short-condition and preset-mismatch errors,
  and speaker-length validation.
- Measured: recorded conditions exact (`0.0`, 52 and 16 windows); raw-WAV condition
  max abs `8.1837e-5` / `7.6890e-5`; EOF conditions `5.8174e-5` / `5.3942e-5`;
  first DiT mel `1.0729e-6` / `2.1458e-6`. The direct DiT velocity fixtures check at\n  `1.9073e-6` / `1.6689e-6`.
- Verification: `cargo fmt --check` clean; workspace tests 83 passed; Clippy clean;
  fixture registry matches disk; 24 Python reference tests pass; upstream contract OK.
- Scope boundary: no WavLM/ECAPA, Vocos, audio I/O, resampling, KV cache, or realtime
  scheduling. The first DiT window matches upstream because `pre_kv_cache` is `None`;
  later windows are not upstream-equivalent without the cache graph. No real-time,
  low-end, or full-conversion claim is made. See `docs/R1_INTEGRATION.md`.

## 2026-12-13 R0 documentation reconciliation (Stage 0A, docs only)

- Reconciled stale R0 statements against the closeout audit. No source code, models, ONNX files,
  fixtures, manifests, or generated runs were modified.
- WavLM configuration: stale UNVERIFIED statements corrected to RESOLVED. Verdict
  `CONFIG_MATCHES_ORIGINAL`, active config SHA-256 `B17F783C…53AB7`, 0 missing keys, 1 training-only
  unexpected key (`loss_calculator.projection.weight`).
- R0 evidence statuses: F-01, F-04, F-09 moved from PENDING-DEV-PC to RESOLVED; F-13 (Linux/rustc
  1.97.1, fmt/clippy not run) marked SUPERSEDED by the Windows rustc 1.99.1 run.
- Recorded the canonical golden location as `reports/streaming_v1/` and documented
  `reports/streaming_v1_post_wavlm/` as duplicate evidence (identical file hashes, synthetic
  speaker path, not an independent validation).
- Added F-16 (ASR identity: 80 ms and 160 ms ONNX byte-identical; JIT state_dicts identical,
  718 tensors / 57,386,592 parameters; presets differ only in runtime parameters) and F-17
  (`cache_embed` missing keys inert because `run_rt.py` calls DiT with `cache=None`; scoped to that
  path only).
- Corrected ASR parity attribution: the figures are Python JIT vs ONNX Runtime on all-zero fbanks;
  the Rust ASR probe checks shape and finiteness only.
- Withdrew any precise Vocos float32 figure. The six-decimal probe output cannot establish `4.70e-6`;
  precise float32 parity remains unverified.
- Resolved the WavLM download-source discrepancy between `LICENSE_AUDIT.md` and
  `ACQUISITION_MANIFEST.md` using `upstream/MeanVC2/initialization.py`.
- R0 status remains **CONDITIONALLY CLOSED**. See `docs/R0_CLOSEOUT.md`.

## 2026-12-13 WavLM original configuration verified

- Acquired the original Microsoft `WavLM-Large.pt` checkpoint (1261965425 bytes; SHA-256 `6FB4B3C3E6AA567F0A997B30855859CB81528EE8078802AF439F7B2DA0BF100F`).
- Extracted its embedded `cfg` and compared it with the hand-reconstructed config. The original uses `extractor_mode=layer_norm`, `normalize=True`, `mask_prob=0.8`, and `feature_grad_mult=1.0`; the fine-tuned weights show normalization parameters in all seven convolutional feature-extractor layers.
- Original-config load: 0 missing keys, 1 unexpected (`loss_calculator.projection.weight`), which is not part of the upstream inference `ECAPA_TDNN` module. Reconstructed config: 2 missing / 15 unexpected.
- Promoted the extracted original config to `assets/upstream-models/wavlm_large_cfg.pt`; runtime asset manifest and fixture provenance updated. Real-speech speaker parity remains pending.

## 2026-12-13 R0 reference re-baselining (tooling delivered; dev-PC execution pending — SUPERSEDED)

> **SUPERSEDED** by the entries above. The dev-PC execution has since happened: ONNX graphs were
> inspected, the WavLM config was resolved, and `streaming_v1` goldens were generated for both
> presets and verified reproducible. The body below is preserved as the historical record of what
> R0 delivered before that execution.

- Added the `streaming_v1` reference profile (upstream `runtime/run_rt.py`, supplied deterministic noise) and a harness that wraps it without modifying upstream; preserved the offline baseline as `offline_unseeded_v0` (unseeded, not a parity target). See `docs/REFERENCE_PROFILES.md`.
- Added `scripts/reference/` tools: upstream contract check, ONNX signature inspector (reads real graphs/sessions and checks the names the Rust crates use), WavLM config verifier (original checkpoint is the authority), float32 comparison tool, reproducibility checker, fixture registry builder; 22 unit tests for the tooling.
- Added `assets/fixtures_manifest.json` (hashes of repository fixtures and a digest of `upstream/MeanVC2` as received).
- Correction to earlier entries: the 2026-12-12 line "Rust ASR, ECAPA, DiT no-cache/cache, and Vocos components now have executable probes" overstates the sources. No Rust code loads the DiT cache graph; the ASR and ECAPA probes check output shape/finiteness only. The WAV-based Vocos figures are limited by 16-bit quantization. See `docs/R0_FINDINGS.md`.
- WavLM configuration concern is UNVERIFIED pending comparison with the original checkpoint's embedded config; no Hugging Face field mapping is assumed. **SUPERSEDED** — see "WavLM original configuration verified" above.
- Documentation fixes: ROADMAP M3 marked partial; MODEL_COMPONENTS Vocos row; ACQUISITION_MANIFEST malformed row; LICENSE_AUDIT stale ECAPA line and responsibility statement; NUMERICAL_PARITY clarifications; TESTING additions.
- No Rust crate, upstream file, existing benchmark artifact, `assets/manifest.json`, or existing script was modified.

## 2026-12-12 M5 neural component parity

- Fixed Vocos ISTFT by adding RustFFT inverse normalization (`1/N_FFT`).
- Independent ISTFT fixture: 30560 frames, max absolute error `1.5e-8`, RMSE `1e-9`.
- Full Rust Vocos fixture: 30560 frames, WAV 16-bit max absolute error `3.0517578125e-5`, RMSE `2.1593305064e-5`, SNR `51.29 dB`.
- Solved DiT legacy export by decomposing RMSNorm into mean-square/rsqrt/weight operations.
- Exported and validated 40 ms no-cache DiT ONNX: max absolute error `1.907348e-6`, RMSE `5.97e-7`.
- Exported and validated 120 ms no-cache DiT ONNX: max absolute error `1.668930e-6`, RMSE `4.99e-7`.
- Exported a 40 ms DiT KV-cache ONNX graph with four key/value pairs and fixed cache tensors.
- Partitioned and exported ECAPA-only ONNX: 256-dim output, max absolute error `9.574e-7`.
- Full WavLM/ECAPA ONNX remains blocked by `aten::pad_sequence`; it is documented as a component partition limitation.
- Rust ASR, ECAPA, DiT no-cache/cache, and Vocos components now have executable probes.
- Full offline/streaming voice conversion and 4 GB compatibility remain incomplete and are not claimed.

## 2026-12-12 M5-M6 boundary verification

- ASR Rust ONNX probes pass for 80 ms and 160 ms.
- ECAPA-only Rust ONNX probe passes with 256 finite embedding elements.
- 40 ms and 120 ms DiT no-cache Rust ONNX probes pass numeric fixtures.
- A 40 ms cache-bearing DiT ONNX graph exports with explicit key/value outputs.
- Vocos Rust ConvNeXt/ISTFT passes fixed full-waveform fixture.
- Full WavLM-Large ONNX export is blocked by `aten::pad_sequence`.
- KV-cache streaming shape growth and bounded state have not been validated end-to-end.
- `exvc1 convert` and `exvc1 stream` remain unavailable.
- M6, M7, M8, and M9 are not claimed complete.

## 2026-12-11 M2-M4

- Added an isolated Python 3.11 environment and resolved import issues through compatible dependencies.
- Acquired and checksummed `wavlm_large_finetune.pth`.
- Created synthetic source/reference fixtures and a reproducible baseline runner.
- Completed one-step end-to-end Python reference runs for both 40 ms and 120 ms presets on CPU and CUDA.
- Added the Rust workspace foundation: core asset manifest, audio WAV/resampling, and honest CLI.
- Rust unit tests pass: 2 tests.
- `exvc1 convert` explicitly reports native inference as unavailable instead of fabricating conversion output.
- Remaining blocker: full ONNX/native component export and Rust numerical parity are not complete.

## 2026-12-11 ONNX export probe

- Added a measured ONNX export probe for Vocos and ASR.
- Vocos export failed before ONNX generation because the TorchScript checkpoint exposes `decode` rather than `forward`, and direct method tracing was rejected.
- ASR export was not reached because the probe exits on the Vocos component first.
- No ONNX parity result or Rust-native inference claim is made.

## 2026-12-11 M5 ASR/Vocos component port

- Exported and validated both Fast-U2++ ASR checkpoints through ONNX Runtime CPU:
  - 80 ms: Rust/ONNX BN maximum absolute error `1.430511e-06`.
  - 160 ms: Rust/ONNX BN maximum absolute error `1.907348e-06`.
- Added `exvc1-asr` and Rust CLI probes for both ASR presets.
- Reconstructed Vocos ConvNeXt and ISTFT in Rust and preserved exact official tensors in `vocos.safetensors`.
- The Rust Vocos implementation currently runs but does not pass numerical parity: fixed-mel RMSE `5.063908`, max absolute error `43.474430` on the initial reconstruction; later corrected intermediates remain under investigation.
- Legacy Vocos ONNX export is blocked by unsupported `aten::complex`.
- Legacy DiT ONNX export is blocked by unsupported `aten::rms_norm`; Dynamo export is blocked by dynamic RoPE/einsum guards.

## 2026-12-11 M0/M1 acquisition

- Inspected the workspace and created the ExVc1 project layout.
- Confirmed Windows 11, 64-bit, 108 GB disk free, Python 3.14.7, Git 2.55.0, Rust 1.99.1, Cargo 1.99.1.
- Detected Intel UHD Graphics and NVIDIA GeForce RTX 4050 Laptop GPU.
- Cloned official source into `upstream/MeanVC2/` at commit `13acf84c1bf135ea5edad9c245b345289b06b33e`.
- Downloaded both ASR checkpoints, both VC checkpoints, and Vocos.
- Downloaded Microsoft's official WavLM-Large model from Hugging Face.
- Found the upstream GitHub WavLM URL returns 404.
- The ECAPA-TDNN fine-tuned `wavlm_large_finetune.pth` still requires manual acquisition from Google Drive.
- No baseline inference or model-loading test has been run yet.
- Exact next milestone: M2, isolated Python baseline.
