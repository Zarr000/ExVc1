# ExVc1 Project Overview

## Identity

ExVc1 is Zarr Team's Rust-native voice-conversion engine project derived from ASLP-lab's MeanVC2. The upstream source and model architecture remain MeanVC2 research and ASLP-lab's work. Zarr Team is responsible for ExVc1 integration, Rust implementation, diagnostics, and documented modifications.

## Relationship to MeanVC2

- The official upstream source is preserved at `upstream/MeanVC2/` at commit `13acf84c1bf135ea5edad9c245b345289b06b33e`.
- Official model weights and related assets are stored outside source in `assets/upstream-models/`.
- `upstream/MeanVC2/` must not be modified.
- The Python environment is the reference oracle for component and final-audio parity.
- The Rust implementation is not yet a complete replacement for the Python reference.

## Current architecture

The verified component structure is:

- **Core:** asset manifest, integrity verification, and shared errors.
- **Audio:** mono WAV reading/writing and linear resampling.
- **ASR:** Fast-U2++ 80 ms and 160 ms ONNX graphs executed through ONNX Runtime in Rust.
- **Speaker:** ECAPA-TDNN-only ONNX partition executed through ONNX Runtime. Full WavLM/ECAPA ONNX export is not currently working.
- **DiT:** 40 ms and 120 ms no-cache ONNX graphs plus a 40 ms cache graph, executed through ONNX Runtime.
- **Vocos:** reconstructed Rust ConvNeXt and ISTFT implementation loaded from a converted `vocos.safetensors` checkpoint.
- **Runtime CLI:** `info`, `verify`, `benchmark`, `asr-probe`, `dit-probe`, `speaker-probe`, `vocos-probe`, `istft-probe`; `convert` is intentionally nonfunctional until full native integration exists.

## Supported inference components

Verified as component-level probes:

- Fast-U2++ ASR 80 ms and 160 ms ONNX execution.
- ECAPA partition ONNX execution with normalized 1024-dimensional WavLM features.
- DiT no-cache 40 ms and 120 ms ONNX execution.
- DiT 40 ms KV-cache ONNX graph export.
- Vocos ConvNeXt/ISTFT Rust reconstruction at fixture level.

Not verified as a complete pipeline:

- WavLM-Large full ONNX export.
- Speaker reference processing from raw WAV to final speaker embedding in one Rust path.
- UTTE end-to-end Rust orchestration.
- End-to-end BN + speaker + DiT + Vocos offline conversion.
- Streaming microphone input or persistent cache growth.
- Quality improvement experiments.
- Low-end 4 GB RAM and gaming workload validation.

## Python reference role

Python remains the baseline implementation and reference oracle. `scripts/run_python_baseline.py` runs 40 ms and 120 ms checkpoints and creates deterministic synthetic fixtures. Export probes separately validate ASR, ECAPA, DiT, and Vocos fixture parity.

## Windows objective

The target remains Windows 10/11 64-bit, low-end Intel or AMD CPU, integrated or absent GPU, and an aggressive 4 GB RAM compatibility goal. This goal is not proven by the current development PC. The PC used for development reports 16 GB RAM and an NVIDIA RTX 4050.

No current benchmark proves real-time gaming compatibility, low-end CPU compatibility, 4 GB memory compatibility, or sustained streaming stability.
