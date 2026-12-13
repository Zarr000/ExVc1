# MeanVC2 Upstream Architecture

MeanVC2 is a recognition-synthesis streaming voice conversion system:

1. 16 kHz mono audio is converted to 80-bin Kaldi filterbank features.
2. Fast-U2++ JIT ASR checkpoints extract bottleneck features.
3. WavLM-Large plus an ECAPA-TDNN fine-tuned checkpoint extracts a 256-dim speaker embedding.
4. UTTE/timbre conditioning is consumed by a 512-dim, 4-layer DiT decoder.
5. Conditional Flow Matching performs 1-NFE or short-step chunk synthesis.
6. Future-Receptive Chunking extends each current chunk with a 40 ms future block.
7. Vocos JIT vocoder converts mel frames back to 16 kHz waveform samples.

The measured 40 ms preset uses a 4-frame current chunk and 4-frame future block. The 120 ms preset uses a 12-frame current chunk and 4-frame future block.
