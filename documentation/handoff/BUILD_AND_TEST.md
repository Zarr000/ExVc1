# ExVc1 Build and Test Guide

## Discovered tools

- Global Python: 3.14.7
- Isolated Python: 3.11.18 in `.venv/`
- Git: 2.55.0.windows.5
- Rust: 1.99.1
- Cargo: 1.99.1
- Operating system: Windows 11 64-bit
- PyTorch: 2.5.1+cu121
- ONNX/ONNX Runtime packages are installed in `.venv/`

Only `.venv/` packages and local lock/configuration files prove the Python environment. There is no source-level Python lock file for a fresh reproducible environment.

## Rust build

```powershell
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

The repository's established Rust validation commands match these.

## Asset verification

```powershell
cargo run -p exvc1 -- verify
```

This command was executed during development and reported all manifest assets present. It verifies only manifest-listed assets.

## CLI probes

```powershell
cargo run -p exvc1 -- info
cargo run -p exvc1 -- benchmark --seconds 10
cargo run -p exvc1 -- asr-probe --preset 80
cargo run -p exvc1 -- asr-probe --preset 160
cargo run -p exvc1 -- dit-probe --preset 40
cargo run -p exvc1 -- dit-probe --preset 120
cargo run -p exvc1 -- speaker-probe
cargo run -p exvc1 -- istft-probe
cargo run -p exvc1 -- vocos-probe
```

These component probes have been executed as reported in the development log. `convert` and `stream` are not implemented and must not be used as completion claims.

## Python reference

```powershell
.venv\Scripts\python.exe scripts\run_python_baseline.py --model 40ms --device cpu --steps 1
.venv\Scripts\python.exe scripts\run_python_baseline.py --model 120ms --device cpu --steps 1
```

The 40 ms and 120 ms CPU/CUDA runs were executed in prior development sessions. This handoff audit has not rerun the Python baseline.

## Export scripts

```powershell
.venv\Scripts\python.exe scripts\export_dit_probe.py --model 40ms
.venv\Scripts\python.exe scripts\export_dit_probe.py --model 120ms
.venv\Scripts\python.exe scripts\export_dit_cache_probe.py
.venv\Scripts\python.exe scripts\export_ecapa_probe.py
.venv\Scripts\python.exe scripts\probe_vocos.py
```

These scripts are source verification tools. The scripts and their exact success/failure outputs are recorded in `docs/DEVELOPMENT_LOG.md` and `benchmarks/RESULTS.md`.

## Audit status

Not executed as this handoff: a fresh `.venv` dependency install and Python baseline rerun. Executed in prior implementation sessions:

- Rust format, Clippy, tests, asset verify, CLI probes.
- Python CPU/CUDA baseline and export probes.

The final handoff audit should rerun the Rust commands in the target checkout before implementation continues.
