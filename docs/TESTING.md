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
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo run -p exvc1 -- verify
cargo run -p exvc1 -- benchmark --seconds 10
```

The workspace currently holds **three** unit tests: one in `exvc1-audio`, one in `exvc1-core`, one
in `exvc1-vocoder`. `exvc1-asr`, `exvc1-speaker`, `exvc1-decoder`, and `exvc1-runtime` have none.
The CLI component probes print values and assert nothing, so they are diagnostic, not tests.

## R0 reference tooling

No weights required:

```powershell
.venv\Scripts\python.exe -m unittest discover -s scripts\reference\tests -v
.venv\Scripts\python.exe scripts\reference\check_upstream_contract.py
.venv\Scripts\python.exe scripts\reference\build_fixture_manifest.py --verify
```

Require the weights / ONNX graphs: `inspect_onnx.py`, `inspect_wavlm_config.py`, `run_streaming_reference.py`, `check_reproducibility.py`. Procedure and acceptance criteria: `docs/R0_RUNBOOK.md`. Profile definitions: `docs/REFERENCE_PROFILES.md`. R0 status and results: `docs/R0_CLOSEOUT.md`.

Note: the Rust `vocos-probe` overwrites `benchmarks/vocos_rust.wav`; run it from a scratch copy.

Note: the fixture registry hashes documentation files under `benchmarks/`. Editing
`benchmarks/RESULTS.md` during documentation reconciliation changed its recorded SHA-256, so
`build_fixture_manifest.py --verify` now reports exactly one line,
`hash changed: benchmarks/RESULTS.md`, and `test_registry_matches_disk` fails for that reason alone.
The other 32 fixtures still match. Regenerating `assets/fixtures_manifest.json` is a manifest write
and is pending approval.
