# Rust Porting

The Rust foundation currently provides:

- Asset manifest loading and SHA-256/size verification.
- Mono 16 kHz WAV reading/writing.
- Linear resampling with unit tests.
- An honest CLI for `info`, `verify`, and synthetic `benchmark`.

Native neural inference is not implemented. `exvc1 convert` explicitly reports the external Python reference and exits rather than producing a fake output.

An initial ONNX export probe found that the Vocos TorchScript checkpoint exposes `decode` instead of `forward`; wrapper and direct-method tracing attempts were incompatible with Torch 2.5.1.

ASR export is now implemented in Rust through ONNX Runtime with 80 ms and 160 ms validated dummy-tensor probes.

The Vocos ConvNeXt/ISTFT implementation has been reconstructed in Rust. Its fixed-mel waveform passes at float32/16-bit quantized tolerance (SNR `51.29 dB`).

DiT export now works after decomposing RMSNorm. 40 ms and 120 ms no-cache graphs pass Rust/Python velocity parity. A 40 ms KV-cache graph exports with explicit key/value inputs/outputs; bounded streaming cache parity remains to be validated.
