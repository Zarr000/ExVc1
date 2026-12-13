# Runtime Backend Decision

No inference backend is claimed as production-ready yet.

Candidate evaluation:

- **ONNX Runtime:** Strong Windows support and broad CPU/GPU coverage; best candidate for JIT/DiT/Vocos export after dynamic-cache experiments.
- **Candle:** Rust-native model loading and safetensors support; custom operator and dynamic KV-cache coverage must be measured.
- **tract:** Pure-Rust ONNX inference and low deployment complexity; operator coverage and streaming tensor support require tests.
- **Burn:** Rust-native training/runtime ecosystem; conversion and Windows CPU support are less proven for this checkpoint.
- **tch-rs:** Best compatibility fallback but remains tied to LibTorch.

Decision remains pending actual ONNX/operator export and numerical parity tests.
