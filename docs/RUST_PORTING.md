# Rust Porting

The Rust workspace provides:

- Asset manifest loading and SHA-256/size verification.
- Mono 16 kHz WAV reading/writing and linear resampling.
- A native Kaldi-compatible fbank (`exvc1-audio`) with measured parity against the
  `streaming_v1` torchaudio fixtures.
- Stateful sliding-window ASR (`exvc1-asr`) with attention/convolution caches and
  measured BN parity against the streaming goldens.
- BN interpolation (`exvc1-asr`) with exact parity on the recorded fixtures.
- DiT BN lookahead buffering (`exvc1-decoder`) with exact condition parity.
- DiT no-cache inference and the two-step ODE wrapper (`exvc1-decoder`).
- R1 per-stream runtime orchestration (`VcSession` in `exvc1-runtime`):
  Fbank -> stateful ASR -> BN interpolation -> BN buffer -> DiT mel state.
- An honest CLI for `info`, `verify`, component probes, and synthetic `benchmark`.

`exvc1 convert` and `exvc1 stream` still report that full native conversion is
unavailable. `VcSession` is a library integration boundary that stops at the DiT mel
state; it does not include WavLM/ECAPA, Vocos, audio devices, or a KV cache.

## Component status

| Component | Status | Evidence |
| --- | --- | --- |
| Fbank | COMPLETE for the streaming profile | max abs ~`1.55e-3` against torchaudio (`docs/NUMERICAL_PARITY.md`) |
| Stateful ASR | COMPLETE for the ONNX graphs | BN max abs `7.63e-6` (80 ms), `8.11e-6` (160 ms) |
| BN interpolation | COMPLETE | exact (`0.0`) on recorded fixtures |
| DiT BN buffer | COMPLETE | exact (`0.0`) on recorded conditions |
| DiT ODE, first window | COMPLETE for no-cache graph | first mel `1.07e-6` / `2.15e-6` |
| DiT KV cache | DEFERRED/BLOCKED | no Rust cache contract; later windows not upstream-equivalent |
| WavLM/ECAPA | PARTIAL | ECAPA-only ONNX probe exists; full export blocked by `aten::pad_sequence` |
| Vocos | PARTIAL | Rust reconstruction; 16-bit WAV parity, precise float32 unverified |
| End-to-end conversion | BLOCKED | no speaker encoder + vocoder + audio I/O integration |

See `docs/R1_INTEGRATION.md` for the orchestration API, streaming semantics, and
limitations.

## Historical note

An initial ONNX export probe found that the Vocos TorchScript checkpoint exposes
`decode` instead of `forward`; wrapper and direct-method tracing attempts were
incompatible with Torch 2.5.1. The Vocos ConvNeXt/ISTFT implementation was later
reconstructed in Rust. DiT export works after decomposing RMSNorm. A 40 ms KV-cache
graph exports, but no Rust code loads or advances that graph.
