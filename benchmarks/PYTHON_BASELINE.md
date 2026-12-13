# Python Baseline

Environment: Windows 11 64-bit, Python 3.11.18, PyTorch 2.5.1+cu121, NVIDIA RTX 4050.

Fixture: 2-second synthetic source and synthetic authorized reference at 16 kHz.

| Model | Device | Feature seconds | Inference seconds | Output seconds | RTF |
|---|---|---:|---:|---:|---:|
| 40 ms | CPU | 1.364 | 0.628 | 1.91 | 0.329 |
| 40 ms | CUDA | 1.473 | 0.647 | 1.91 | 0.339 |
| 120 ms | CPU | 1.050 | 0.258 | 1.91 | 0.135 |
| 120 ms | CUDA | 1.327 | 0.329 | 1.91 | 0.172 |

All runs used one CFM step and loaded ASR, speaker, VC, and Vocos checkpoints successfully. CUDA was slower than CPU in this short one-step fixture; this is not a general performance conclusion. Peak RAM, component streaming latency, and multi-step quality runs remain to be measured.
