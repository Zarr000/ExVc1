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

The workspace holds **83** passing tests at the R1 integration closeout:

- `exvc1` library: 2 unit tests.
- `exvc1` integration: 12 tests in `crates/exvc1-runtime/tests/r1_integration.rs`.
  Nine are model-backed and serialized; the full file takes about 20 seconds and needs
  `assets/onnx/fastu2pp_80ms.onnx`, `fastu2pp_160ms.onnx`, `dit_40ms_no_cache.onnx`, and
  `dit_120ms_no_cache.onnx`.
- `exvc1-asr`: 12 unit tests, 12 stateful-ASR tests, 3 interpolation tests.
- `exvc1-audio`: 7 unit tests, 8 fbank parity tests.
- `exvc1-core`: 1 test.
- `exvc1-decoder`: 1 unit test, 23 BN-buffer tests, 1 direct DiT velocity parity test.
- `exvc1-speaker`: no tests (probe only).
- `exvc1-vocoder`: 1 test.

The CLI component probes print values and assert nothing, so they are diagnostic, not
tests. Run the two full-conversion CLI commands with that limitation in mind:
`exvc1 convert` and `exvc1 stream` are not implemented.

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
- short-condition, preset-mismatch, wrong-noise, and speaker-length errors.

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
