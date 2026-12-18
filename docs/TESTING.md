# Testing

## Python

Run the isolated baseline:

```powershell
.venv\Scripts\python.exe scripts\run_python_baseline.py --model 40ms --device cpu --steps 1
.venv\Scripts\python.exe scripts\run_python_baseline.py --model 120ms --device cpu --steps 1
```

The reference fixture is synthetic and explicitly not a real-person voice.

## Rust

```powershell
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace
cargo run -p exvc1 -- verify
cargo run -p exvc1 -- benchmark --seconds 10
```

The workspace holds **125** passing tests at the 2026-12-17 M5-B B4 closeout
(123 at the B3-B closeout, 83 at the R1 integration closeout):

- `exvc1` library: 2 unit tests.
- `exvc1` integration: 14 tests in `crates/exvc1-runtime/tests/r1_integration.rs`.
  The model-backed tests are serialized and need `assets/onnx/fastu2pp_80ms.onnx`,
  `fastu2pp_160ms.onnx`, `dit_40ms_no_cache.onnx`, `dit_120ms_no_cache.onnx`,
  `dit_40ms_cache_v2.onnx`, `dit_120ms_cache_v2.onnx`, and the manifest-pinned
  `assets/upstream-models/meanvc2_{40ms,120ms}_40ms.safetensors` checkpoints.
  The 2 cached-path tests cover 6-window mel replay, layer caps, reset, and
  session isolation for both presets.
- `exvc1-asr`: 12 unit tests, 12 stateful-ASR tests, 3 interpolation tests.
- `exvc1-audio`: 7 unit tests, 8 fbank parity tests.
- `exvc1-core`: 1 test.
- `exvc1-decoder`: 5 unit tests (including the opt-in B4 sequential-parity
  harness; it skips cleanly without the Git-ignored Python reference), 23
  BN-buffer tests, 29 KV-cache contract tests, 5 cached DiT replay/contract
  tests, 2 GTM parity tests, and 1 direct no-cache DiT velocity parity test.
- `exvc1-speaker`: no tests (probe only).
- `exvc1-vocoder`: 1 test.

The CLI component probes print values and assert nothing, so they are diagnostic, not
tests. Run the two full-conversion CLI commands with that limitation in mind:
`exvc1 convert` and `exvc1 stream` are not implemented.

## M5-B B4 sequential parity

Generate the independent Python reference (pinned upstream runtime, seed
`20261216`, 8 windows per preset plus the seeded reset-boundary probe) and run
the Rust comparison harness:

```powershell
.venv\Scripts\python.exe scripts\reference\b4_sequential_parity.py --out-dir reports\dit_kv_v1\b4_reference
$env:EXVC1_B4_REFERENCE_DIR = "reports/dit_kv_v1/b4_reference"
cargo test --locked -p exvc1-decoder --lib b4_rust_sequential_parity -- --nocapture
```

The harness writes `reports/dit_kv_v1/b4_report/rust_parity_report.json` (both
under Git-ignored `reports/`). At the 2026-12-17 B4 closeout: 1,624 comparisons,
0 failures, both presets PASS, worst max abs `9.059906e-6` (40 ms) /
`1.287460e-5` (120 ms) under the documented cached cross-framework tolerance
`1e-4` (GTM/no-cache `1e-5`; offsets/frames/caps/noise/post-vs-eval2/reset
exact). The reset probe is seeded over a real re-run 4-window prefix, not an
organic 4000-frame stream. Python reference unit tests:
`tests/reference/test_dit_cache_streaming.py` (7 passed) and
`scripts/reference/tests` (24 passed).

## M5-A2 WavLM ONNX export validation

Export (refuses to overwrite an existing graph) and validate the pinned
WavLM-Large + ECAPA speaker graph. The reference and ORT stages run in separate
child processes to avoid holding the 1.3 GB checkpoint and 1.3 GB ONNX graph at
once:

```powershell
.venv\Scripts\python.exe scripts\export_wavlm_onnx.py --threads 4
.venv\Scripts\python.exe scripts\validate_wavlm_onnx.py --stage reference --threads 4
.venv\Scripts\python.exe scripts\validate_wavlm_onnx.py --stage ort --threads 4 --require-manifest
.venv\Scripts\python.exe tests\reference\test_wavlm_onnx_export.py
```

At the 2026-12-17 A2 closeout: graph
`assets/onnx/wavlm_ecapa_v1.onnx` (1,296,383,814 bytes, SHA-256
`806b1c568a08c6fe927572779c33f9381bb2d434350d96c21ed27b76a4055dcc`), opset 17 /
IR 8, standard ops only, dynamic `samples` and `frames`, no external data,
`onnx.checker` PASS, manifest verification PASS. CPU ORT parity at 8,000 /
16,000 / 24,000 samples (24 / 49 / 74 frames): 27/27 outputs pass at each
length under the scale-aware FP32 gate (`atol=1e-4`, `rtol=1e-4`); aggregate
`wavlm_features` max abs `2.899e-4`/`3.700e-4`/`3.471e-4`, embedding max abs
`6.191e-6`/`4.984e-6`/`4.143e-6`, repeatability bitwise exact. WavLM is
strongly sensitive to sub-ulp waveform-normalization rounding; strict
elementwise near-zero counts are reported in the ignored
`reports/wavlm_onnx_v1/validation_report.json`. The 8 focused tests in
`tests/reference/test_wavlm_onnx_export.py` pass. Details:
`docs/M5_A2_WAVLM_ONNX_EXPORT.md`. This is A2 only; no Rust integration or
complete speaker inference is claimed.

## R1 integration tests

`crates/exvc1-runtime/tests/r1_integration.rs` covers:

- exact replay of recorded `bn_up` through `BnBuffer` to every recorded condition;
- raw WAV -> Fbank -> ASR -> interpolation -> BN buffer -> condition for both presets;
- the first DiT ODE mel against `reports/streaming_v1/*/mel/chunk_0000.npy`;
- empty fbank chunks and ASR-without-BN chunks draining nothing;
- the four-normal-window-per-push cap;
- short streams below one frame and below one ASR window;
- full reset and replay identity;
- session isolation;
- drop/realtime versus explicit file-mode EOF;
- short-condition, preset-mismatch, wrong-noise, and speaker-length errors;
- B3-B cached `VcSession::load_cached` streaming replay for both presets, including
  per-layer cap saturation, offset/cache progression, reset, and session isolation.

Measured R1 numbers and interpretation are recorded in `docs/R1_INTEGRATION.md` and
`docs/NUMERICAL_PARITY.md`.

## R0 reference tooling

No weights required:

```powershell
.venv\Scripts\python.exe -m unittest discover -s scripts\reference\tests -v
.venv\Scripts\python.exe scripts\reference\check_upstream_contract.py
.venv\Scripts\python.exe scripts\reference\build_fixture_manifest.py --verify
```

At the R1 closeout the registry reports `registry matches disk`, the Python tooling runs
24 tests, and the upstream contract reports `CONTRACT: OK`.

Require the weights / ONNX graphs: `inspect_onnx.py`, `inspect_wavlm_config.py`, `run_streaming_reference.py`, `check_reproducibility.py`. Procedure and acceptance criteria: `docs/R0_RUNBOOK.md`. Profile definitions: `docs/REFERENCE_PROFILES.md`. R0 status and results: `docs/R0_CLOSEOUT.md`.

Note: the Rust `vocos-probe` overwrites `benchmarks/vocos_rust.wav`; run it from a scratch copy.
