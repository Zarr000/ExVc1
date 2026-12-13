# Model Component Portability Matrix

| Component | Reference implementation | Input | Output | Weights | Rust strategy |
|---|---|---|---|---|---|
| Resampling | torchaudio/librosa | waveform, source rate | 16 kHz waveform | None | Implement linear/linear-phase resampler with strict tests |
| ASR | Fast-U2++ TorchScript JIT | 80-bin fbank frames | BN, typically 256-dim | fastu2pp 80/160 ms | ONNX Runtime Rust implementation; 80/160 ms dummy probes pass shape checks |
| Speaker WavLM | s3prl WavLM-Large | 16 kHz waveform | hidden states | Fine-tune .pth | ONNX export/candle; verify checkpoint key compatibility |
| ECAPA-TDNN | PyTorch | WavLM states | 256-dim embedding | Fine-tune .pth | Candle/tract/custom Rust once ONNX parity is proven |
| UTTE/conditioning | PyTorch DiT modules | BN and speaker embedding | timbre-conditioned tensors | VC safetensors | ONNX or native tensor runtime |
| DiT/CFM | PyTorch KV-cache module | current/future BN, noise, timesteps, cache | predicted mel frames | VC safetensors | ONNX custom dynamic cache export or native implementation |
| Vocos | TorchScript JIT | 80-bin mel | 16 kHz waveform | vocos.pt | Rust ConvNeXt/ISTFT reconstruction; fixed-fixture agreement only (Gaussian-noise mel, compared as 16-bit WAV); float32 parity not yet established (docs/R0_FINDINGS.md, C-2) |

Native Rust inference is not complete. CPU ASR/VC/Vocos and speaker loading currently run only in the Python reference.
