# ExVc1 M5 Neural Component Port — Execution Plan

Status: **PARTIAL / NOT CLOSED**
Parity target: MeanVC2 `runtime/run_rt.py` at recorded upstream pin `13acf84c1bf135ea5edad9c245b345289b06b33e`.
Data policy: use only generated synthetic signals, explicit consented recordings, or properly licensed material. The present parity sequence should use the supplied synthetic fixtures and synthetic reference voice.

This plan deliberately excludes the full CLI, WASAPI/audio-device I/O, quality changes, low-end optimization, release packaging, and performance claims.

## Gate 0 — Preserve the reference contract

Before porting model code, retain `docs/M3_M5_AUDIT.md` as the contract. Use `runtime/run_rt.py` as the streaming source of truth; do not import assumptions from `src/infer/infer_e2e.py` without a separately versioned comparison.

Required state and tensor logging for a golden run:

- reference WAV after mono conversion/resampling;
- target speaker WavLM layer outputs, learned layer weights, aggregated 1024-channel features, and raw 256-dimensional ECAPA output;
- static GTM K/V for the target speaker;
- per-chunk BN condition, DiT noise input, DiT offset, per-layer K/V input/output, both ODE velocity outputs, and current-chunk mel;
- Vocos input after `(mel+1)/2`, previous-mel state, decoded waveform before overlap, crossfade samples, retained waveform tail, and final EOF flush.

Do not create new “golden” artifacts by overwriting existing fixture folders. Use a new run directory/profile version and include hashes and environment metadata.

## Workstream A — WavLM + ECAPA speaker representation

### A1. Reproduce the exact reference route in Python

**Implementation status (updated 2026-12-16):** A1 passive instrumentation is
implemented in `scripts/reference/instrument_streaming_speaker_a1.py`, with
synthetic-tensor unit tests in
`tests/reference/test_speaker_a1_instrumentation.py` and tensor contracts/run
instructions in `docs/M5_A1_SPEAKER_INSTRUMENTATION.md`. It calls the pinned
upstream streaming API and does not alter the network. The manifest-pinned WavLM
config and fine-tuned checkpoint are present and pass preflight SHA-256
verification, and S3PRL 0.4.18 is installed in the project environment.
Model-backed A1 CPU (2026-12-13) and CUDA (2026-12-14) instrumentation runs
completed with bitwise-exact hidden-state aggregation and raw `[1,256]` ECAPA
outputs. A1 validates the upstream Python speaker path only: A2 export, A3
Python/ONNX/Rust stage parity, A4 Rust session integration, and Rust speaker
inference/parity remain incomplete. No full Rust speaker inference is claimed.

Use the existing `wavlm_large_finetune.pth` plus matching `wavlm_large_cfg.pt`. The small config reconstructs the WavLM architecture; the fine-tuned checkpoint provides its weights. Do not download the separate Microsoft 1.26 GB base checkpoint unless the recorded fine-tuned checkpoint/config pair proves insufficient.

Instrument `runtime/src/speaker.py` for a synthetic target-reference WAV and record:

1. post-read/downmix/resample waveform;
2. every hooked WavLM hidden-state tensor and the number/order of returned representations;
3. learned `feature_weight` logits and their softmax values;
4. weighted WavLM feature tensor `[1,1024,T]` before and after InstanceNorm1d;
5. ECAPA stage outputs and final `[1,256]` raw embedding.

The source's docstring incorrectly claims an L2-normalized output; its executable code explicitly returns the raw ECAPA projection without normalization. The raw value is the parity target.

### A2. Export WavLM without the list-padding wrapper

**Implementation status (updated 2026-12-17): PASS (A2 only).**
`scripts/export_wavlm_onnx.py` now exports the pinned upstream WavLM-Large +
ECAPA modules through a single-utterance `[1, L]` wrapper that bypasses only
the S3PRL list-padding wrapper (`pad_sequence`), keeping the 25 hidden states
in upstream hook order, the learned weighted aggregate, and the raw `[1, 256]`
ECAPA embedding. The versioned graph is
`assets/onnx/wavlm_ecapa_v1.onnx` (1,296,383,814 bytes, SHA-256
`806b1c568a08c6fe927572779c33f9381bb2d434350d96c21ed27b76a4055dcc`),
pinned in `assets/manifest.json` as `wavlm_ecapa_v1_onnx`. It uses opset 17 /
IR 8, standard ops only, dynamic sample and frame axes, no external tensor
data, and passes `onnx.checker`. `scripts/validate_wavlm_onnx.py` compares the
unmodified upstream PyTorch single-utterance path against CPU ONNX Runtime at
8,000 / 16,000 / 24,000 samples (24 / 49 / 74 frames): all 27 outputs pass the
scale-aware FP32 parity gate each length, repeatability is bitwise exact, and
the documented contract outputs pass (`wavlm_features` peak-relative error
<= 2.9e-6, `speaker_embedding` <= 1.6e-5; strict near-zero elementwise
sensitivity is documented). Eight focused tests pass in
`tests/reference/test_wavlm_onnx_export.py`. Details, full per-output metrics,
and limitations: `docs/M5_A2_WAVLM_ONNX_EXPORT.md`. This remains A2 only: no
Rust integration, complete speaker pipeline, A3/A4 parity, or waveform output
is claimed.

The previous full speaker export path was blocked by `aten::pad_sequence` in
the s3prl wrapper. The A2 investigation bypassed the list-of-waveforms batching
wrapper for the single-reference inference case and called the WavLM model
through a single `[B,T]` tensor path, while retaining the exact hidden-state
hooks and weighted aggregation.

Required export checks:

- dynamic input sample length or an explicitly declared fixed-length constraint;
- all required hidden-state outputs or the learned weighted aggregate;
- FP32 CPU execution first;
- PyTorch-vs-ONNX comparisons for the aggregate feature tensor and ECAPA embedding;
- multiple synthetic waveform lengths, not only a one-second zero waveform;
- successful export/load in the target ONNX Runtime version.

If the direct export remains unsupported, split at the exact WavLM feature/ECAPA boundary or implement the WavLM model in a Rust tensor backend. Do not replace WavLM with a smaller unrelated embedding model or an arbitrary final-layer shortcut.

### A3. Integrate the ECAPA partition

The existing `ecapa_only.onnx` export and `EcapaSession` establish a useful partition: features `[1,1024,T]` → raw `[1,256]`. They do not establish WavLM parity because the archived comparison used random Gaussian features.

Add tests that take the same **actual synthetic reference WAV** through Python WavLM aggregation, ONNX WavLM (or the validated alternative), then ECAPA in Python/ONNX/Rust. Compare:

- feature tensor shape and max-absolute/RMSE error;
- embedding max-absolute/RMSE error and cosine similarity;
- absence of normalization drift;
- short/long reference durations and channel layouts.

No stage passes based only on shape/finiteness.

### A4. Session integration boundary

Add an explicit Rust speaker-reference loader/session API only after A1–A3 pass. It should own model state and return the raw 256-float embedding. `VcSession::load` currently accepts that embedding from its caller; preserve that API boundary until the upstream-equivalent waveform path is verified. Then add a factory/constructor rather than hiding unverified preprocessing inside `VcSession`.

## Workstream B — DiT attention KV cache

### B1. Specify the per-layer cache contract

**Implementation status (2026-12-14):** the contract below is now measured, not
predicted. `scripts/reference/instrument_streaming_dit_kv_b.py` replays the
recorded streaming fixtures through the pinned runtime and confirms both cap
lists, the warm-up sequence, and the trim-then-slide order bitwise at
`cache_max_abs = 0.0` across 52 windows (40 ms) and 16 windows (120 ms). It also
shows the caps are per-layer, so cached frames occupy different absolute
positions in layers 2/3 than in layers 0/1 once layer 0 saturates. Contracts and
results: `docs/M5_B_DIT_KV_INSTRUMENTATION.md`.

For the 40 ms preset (`chunk=4`, `block=4`):

- per-layer `t_p = [2,2,1,1]`, `t_f = [1,0,0,0]`;
- maximum cached K/V lengths `[12,12,8,8]` frames.

For the 120 ms preset (`chunk=12`, `block=4`):

- same `t_p` and `t_f` lists;
- maximum cached K/V lengths `[36,36,24,24]` frames.

Each returned cache excludes the final four future-context frames and retains the latest `(t_p+1)*chunk_size` frames. Cache lengths grow during warm-up and then remain at each layer's cap.

### B2. Repair and validate the cache export

The present `scripts/export_dit_cache_probe.py` imports the **inference-side** `src/infer/dit_kvcache.py` and `src/infer/modules_kvcahe.py`, not the model implementation used by `runtime/run_rt.py` (`runtime/src/dit.py` and `runtime/src/modules.py`). The inference-side cache code removes the future block but does not apply the streaming runtime's per-layer sliding-window caps. The probe also exports only 40 ms, seeds all four layers with fixed 4-frame K/V tensors, omits dynamic time axes, and runs one call. It is not a faithful streaming cache graph.

First align the exporter with the exact streaming runtime implementation, including the per-layer trim and `gtm_kv` behavior. Only then build candidate exports for both presets with either:

- dynamic time axes on each input/output K/V tensor and verified dynamic attention-mask/RoPE behavior; or
- a static-capacity cache representation with explicit valid lengths/masks that is proven numerically equivalent to the reference.

Do not assume the current graph works for later chunks. Validate every cache length from initial state through warm-up and steady-state truncation.

### B3. Implement the Rust cache state

**Implementation status (updated 2026-12-16):** the B3-A state machine and B3-B
Option B Rust wiring (v2 graph consumption, GTM projection, cached `DitSession`/
`DitOde`/`VcSession` paths, snapshot sharing, final-eval-only commit, offset/reset
handling) are implemented and validated against the recorded `streaming_v1`
fixtures for both presets. See `docs/M5_B_DIT_KV_INSTRUMENTATION.md`. B4 is
complete (below).

Represent four layer cache pairs independently. Validate shape, dtype, finite values, and maximum capacity. The Rust call protocol must:

1. snapshot the persistent pre-step cache;
2. run ODE stage 1 with that snapshot;
3. update `x` using the stage-1 velocity;
4. run ODE stage 2 with the *same* pre-step cache snapshot;
5. update `x` using the stage-2 velocity;
6. commit only the stage-2 returned K/V cache;
7. keep the 4-frame noise cache separate from K/V state;
8. reset K/V and RoPE offset together at the upstream 4,000-frame reset boundary.

### B4. Sequential parity gate

**Implementation status (2026-12-14):** the Python side of this gate is
satisfied for both presets, using the runtime streaming path rather than the
inference-side exporter. The 4,000-frame reset is exercised by a seeded probe
(`runner.vc_offset = 4000`, state restored afterwards), not reached organically:
the replayed fixtures top out at offset 204 (40 ms) and 180 (120 ms). Two
independent 40 ms replays produced byte-identical output hashes, so the oracle is
reproducible. The ONNX and Rust comparisons this gate also requires remain
outstanding. B3-B Rust wiring is now implemented and checked against the recorded
streaming fixtures.

**B4 implementation status (updated 2026-12-17): PASS.** Independent Python
reference generation (`scripts/reference/b4_sequential_parity.py`, pinned
upstream `run_rt.py`/`dit.py`/`modules.py`, seed `20261216`, 8 windows per
preset plus a 4-window real prefix + 3-step seeded reset-boundary probe) was
compared by the Rust harness `crates/exvc1-decoder/src/b4_parity_tests.rs`
against the cached Rust path for both presets: 1,624 comparisons, 0 failures.
Worst max abs is `9.059906e-6` (40 ms) / `1.287460e-5` (120 ms) under the
documented cached cross-framework tolerance `1e-4`; structural offsets, frames,
caps, noise cache, post-step == eval-2 cache, and reset-zero state are exact.
No-cache regression, session isolation, transactional failure, and stale
snapshot rejection pass. This is a seeded reset-boundary probe, not an organic
4000-frame stream; see `docs/M5_B_DIT_KV_INSTRUMENTATION.md`.

Capture a deterministic synthetic streaming run from Python for both presets. Compare `runtime/run_rt.py` and candidate ONNX/Rust at every chunk (do not use the inference-side exporter module as the sole Python oracle):

- stage-1 and stage-2 velocities;
- each layer's K/V output tensor and retained frame count;
- DiT offset and reset behavior;
- current-chunk mel frames (only `x[:, :chunk_size, :]` are emitted).

Run enough chunks to reach cache warm-up, cache saturation, and the 4,000-frame offset reset. First-window parity is necessary but insufficient. No KV-cache milestone passes until multi-window sequential parity passes.

## Workstream C — Vocos waveform generation

### C1. Establish precise float32 parity

The Rust `Vocos::infer` implementation reconstructs the backbone and centered ISTFT, but the recorded full waveform score is based on 16-bit WAV output and cannot prove float32 parity.

Use the upstream TorchScript Vocos `decode()` and Rust `Vocos::infer()` on identical float32 mel tensors. Keep input conversion explicit: upstream applies `(mel+1)/2` before `decode()`. Compare raw float32 waveform vectors before WAV quantization with enough printed precision and saved intermediate artifacts.

### C2. Add a stateful streaming wrapper

Implement a separate stateful wrapper around `Vocos::infer` with:

- the prior two mel frames;
- the last 160 decoded waveform samples;
- the same first-chunk crop, later-chunk crossfade, and 160-sample tail retention as upstream;
- an explicit EOF flush that emits the retained tail exactly once;
- reset semantics between sessions.

Do not put stream state into the stateless `Vocos::infer` primitive.

### C3. Boundary and sequence tests

Test one chunk, two chunks, many chunks, final partial input, and EOF. Compare the complete concatenated float32 waveform to Python output, not only isolated decoder calls or 16-bit WAVs. Check output length, sample alignment, discontinuity at boundaries, max absolute error, RMSE, and SNR.

## Workstream D — Full neural-path acceptance

Only after A, B, and C individually pass:

1. feed the supplied synthetic source WAV into the Rust Fbank/ASR/BN pipeline;
2. use the supplied synthetic authorized reference WAV for speaker embedding;
3. run sequential DiT with per-layer KV state and fixed noise;
4. run streaming Vocos with matching chunk boundaries and EOF flush;
5. compare all intermediate tensors and final float32 waveform against a deterministic Python run.

Acceptance requires both 40 ms and 120 ms presets. It also requires a test where state is reset and a new session begins. This closes neural component integration, not real-time operation or 4 GB RAM support.

## 5. Recommended order and stop conditions

| Order | Work item | Exit evidence | Stop condition |
|---|---|---|---|
| 1 | Recreate Python speaker tensor trace on synthetic reference | Saved exact stage tensors/hashes and deterministic rerun | Missing/ambiguous checkpoint config, non-deterministic state, or source/data licensing issue |
| 2 | WavLM export spike; then ECAPA chained parity | Multi-length FP32 PyTorch/ONNX/Rust comparisons | Export cannot reproduce hook aggregation; do not substitute a different speaker representation |
| 3 | Dynamic/static DiT cache export for both presets | Sequential ONNX parity including each layer cache | Graph only accepts first call or cache output lengths differ from upstream |
| 4 | Rust DiT cache state + sequential ODE parity | Both ODE passes use same pre-cache; second output committed | Any cache drift, offset reset mismatch or incorrect emitted mel crop |
| 5 | Vocos float32 stateless parity | Raw float32 output comparison | Only quantized WAV parity available or mismatch unexplained |
| 6 | Stateful Vocos wrapper and chunk parity | Whole-stream float32 waveform parity and exact EOF tail | Boundary length/crossfade mismatch |
| 7 | Integrated synthetic stream test | End-to-end per-stage and final waveform parity for both presets | Any neural component remains only shape/finiteness-tested |

## 6. Required inputs before model-backed M5 work can be run

The source-only handoff does not include the required files. On the machine that already holds the verified assets, M5 needs access to the following existing local artifacts (do not redownload them if the manifest hashes already match):

- `assets/upstream-models/wavlm_large_cfg.pt` (1,908 bytes);
- `assets/upstream-models/wavlm_large_finetune.pth` (about 1.30 GB);
- `assets/upstream-models/meanvc2_40ms_40ms.safetensors` and `meanvc2_120ms_40ms.safetensors`;
- the existing ASR checkpoints or verified ONNX exports;
- the Vocos TorchScript checkpoint and/or `vocos.safetensors`;
- `assets/onnx/ecapa_only.onnx` and the current DiT/ASR ONNX exports;
- deterministic synthetic reference/source inputs and per-stage fixtures.

The separate `wavlm_large.pt` base checkpoint is not required by the recorded runtime when the fine-tune checkpoint and matching config are used. Avoid acquiring duplicate 1.26 GB WavLM weights.

This environment also lacks `cargo`/`rustc`, Python `onnx`/`onnxruntime`, and the model binaries. Thus no Rust compile/test, model-backed export, or sequential numerical parity can be honestly reported from this handoff. The source audit and implementation plan can proceed; neural-port completion cannot be claimed until the gates above are executed on an equipped machine.

**Environment correction (2026-12-14):** the paragraph above describes the
2026-12-13 source-only handoff. On the machine holding the verified assets,
`cargo 1.99.1` and `rustc 1.99.1` are present and the section 6 model assets are
installed, so the Python oracle work in B1 and B4 has run here. Rust compile and
test are likewise available, so B3 is not blocked on this machine.
