# R1 Streaming Integration

**Status: COMPLETE for the R1 integration boundary; PARTIAL for the full engine.**

R1 connects the already-ported native components into one per-stream runtime path:

```text
x32768 samples
  -> FbankStream            (exvc1-audio)
  -> AsrSession + AsrState  (exvc1-asr)
  -> BnInterpolator         (exvc1-asr)
  -> BnBuffer               (exvc1-decoder)
  -> ConditionWindow
  -> DitOde / DitSession    (exvc1-decoder, no-cache graph)
```

The path stops at the DiT mel state. It does not run WavLM/ECAPA, a vocoder, audio
capture/playback, resampling, or a KV-cache graph. It is therefore **not** a complete
voice-conversion engine and makes no end-to-end audio claim.

## Scope discovered

The repository documents R0 and the four R1 work streams (Fbank, stateful ASR, BN
interpolation, DiT BN buffer), but contained no explicit R1 integration plan and no
orchestration layer. The R1 boundary was taken from the user request and from the
upstream ordering in `upstream/MeanVC2/runtime/run_rt.py`:

- `_encode_chunk` (lines 170-242): sample cache, fbank, frame cache, sliding ASR,
  encoder-output cache, interpolation, `bn_up is None` early return.
- `process_chunk` (lines 323-352): append one 16-frame `bn_up`, drain at most four
  condition windows, consume each window before DiT inference.
- `process_file` (lines 358-422): explicit EOF flush; realtime (lines 516-526) does
  not flush.
- `_vc_step` (lines 248-286): two ODE steps, noise cache, offset reset at 4000.

## Implementation

| Concern | Owner | Notes |
| --- | --- | --- |
| Stream session and ordering | `crates/exvc1-runtime/src/lib.rs` | `VcSession` owns every stateful component for one stream |
| Sample/frame carry | `VcSession` | `fbank_leftover` holds the un-consumed fbank frames; `FbankStream` holds the sample overlap |
| Fbank | `exvc1-audio` | Existing `FbankStream`; unchanged |
| ASR | `exvc1-asr` | Existing `AsrSession::push_chunk`; new `load_with_environment` only |
| BN interpolation | `exvc1-asr` | Existing `BnInterpolator`; unchanged |
| BN lookahead | `exvc1-decoder` | Existing `BnBuffer`; unchanged |
| Condition -> DiT ODE | `crates/exvc1-decoder/src/lib.rs` | New `DitOde`; `DitSession::infer` validation unchanged |
| Preset selection | `exvc1-runtime` | `DitPreset` selects the VC graph and the ASR graph through `asr_preset_for` |
| CLI | `exvc1-runtime/src/main.rs` | Unchanged; `convert` still reports that full native conversion is unavailable |

The ASR and DiT graphs are loaded into one process-wide ONNX Runtime environment.
`AsrSession::load_with_environment` and `DitSession::load_with_environment` were added
for that purpose; `ort_environment()` exposes the ASR crate's single environment.

## Public API

```rust
pub const SAMPLE_CHUNK: usize = 2560;
pub const SPEAKER_DIM: usize = 256;

pub const fn asr_preset_for(preset: DitPreset) -> AsrPreset;
pub const fn dit_graph_file(preset: DitPreset) -> &'static str;

pub struct VcSession { /* per-stream state */ }

impl VcSession {
    pub fn load(onnx_dir: &Path, preset: DitPreset, speaker: &[f32]) -> Result<Self, VcError>;
    pub fn push_scaled_samples(
        &mut self,
        samples: &[f32],
        windows: &mut Vec<ConditionWindow>,
    ) -> Result<ChunkSummary, VcError>;
    pub fn flush_eof(&mut self, windows: &mut Vec<ConditionWindow>) -> Result<usize, VcError>;
    pub fn vc_step(&mut self, window: &ConditionWindow, noise: &[f32])
        -> Result<Vec<f32>, VcError>;
    pub fn reset(&mut self);
    // read-only state accessors for tests and diagnostics
}
```

`ConditionWindow` stores row-major `[frames, 256]` values and derives the frame count
from the length. `ChunkSummary` reports fbank frames, ASR calls, BN frames,
interpolated frames, and windows produced by one push.

`VcSession::vc_step` expects the caller's raw `[cond_frames, 80]` noise draw for the
window. Deterministic fixtures supply the recorded `noise.npy`; a real caller supplies
its own RNG output. The returned buffer is the final two-step ODE state
`[cond_frames, 80]`; its first `chunk_size` rows are the mel input (the transpose of
upstream's `[1, 80, chunk_size]`).

### Preset mapping

| VC preset (`DitPreset`) | ASR graph | DiT graph | `chunk_size` | `block_size` | condition |
| --- | --- | --- | --- | --- | --- |
| `Ms40` | `AsrPreset::Ms80` | `dit_40ms_no_cache.onnx` | 4 | 4 | 8 frames |
| `Ms120` | `AsrPreset::Ms160` | `dit_120ms_no_cache.onnx` | 12 | 4 | 16 frames |

The mapping is explicit; it is never derived from the ASR enum name.

## Streaming semantics

1. `push_scaled_samples` feeds the whole input slice to `FbankStream`, which retains
   samples that cannot complete a 400-sample frame.
2. If no fbank frame was completed, the method returns immediately: no ASR call, no
   offset change, no frame carry change, no buffer drain.
3. Otherwise it prepends the carried fbank frames and runs `AsrSession::push_chunk`.
   The unconsumed tail (upstream `frame_cache = fbanks[i:]`) is copied back into
   `fbank_leftover`.
4. If the ASR produced no BN frames, it returns before touching the interpolation
   cache or the BN buffer.
5. Otherwise `BnInterpolator` produces exactly 16 frames (or 0 while it waits for a
   second BN frame), the 16 frames are appended to `BnBuffer`, and at most four normal
   condition windows are removed from the buffer.
6. Windows are appended to the caller's vector; a window is consumed from the buffer
   before the caller invokes `vc_step`, matching upstream's non-rollback failure
   behavior.

Chunk boundaries are semantically meaningful because upstream emits at most one
16-frame interpolation per `_encode_chunk` call. The committed parity fixtures use
2560-sample file-mode chunks (`SAMPLE_CHUNK`). Other chunk sizes are valid for realtime
callers, but they regroup BN frames and therefore produce a different condition stream;
they must not be compared to those goldens. This is upstream behavior, not an R1
limitation.

File mode calls `flush_eof` at end of stream. Realtime mode must not call it. There is
no `Drop` implementation, so dropping a session discards residual state without
emitting a window.

### EOF and short conditions

`flush_eof` uses the upstream `BnBuffer::pop_eof` branch exactly. In normal streams it
emits the final 8-frame (40 ms) or 16-frame (120 ms) condition. `pop_eof` can preserve a
short `chunk_size < T < cond_frames` condition; that condition is not padded or
truncated by the session. `vc_step` rejects any window whose frame count is not the
preset's normal condition length with `VcError::UnsupportedCondition { .. }`. The
recorded fixtures do not reach that branch through `push_bn_up`.

### Reset and isolation

`VcSession::reset` clears:

- the fbank sample buffer and carried fbank frames;
- ASR attention/convolution caches and the ASR offset;
- the BN interpolation cache;
- the BN lookahead buffer;
- the DiT offset and noise cache;
- all session scratch vectors.

It preserves the preset and speaker embedding. Every stream owns its own `VcSession`;
there is no mutable global state except the ONNX Runtime environment.

## Model compatibility evidence

All model-backed tests use `assets/onnx/fastu2pp_80ms.onnx`,
`fastu2pp_160ms.onnx`, `dit_40ms_no_cache.onnx`, and `dit_120ms_no_cache.onnx`,
with the committed `streaming_v1` fixtures.

| Check | 40 ms | 120 ms | Tolerance |
| --- | --- | --- | --- |
| Recorded `bn_up` replay -> conditions (exact) | `0.0` | `0.0` | exact |
| Exported DiT velocity fixture (`t=1, r=0, offset=0`) | `1.9073e-6` | `1.6689e-6` | `1e-5` |
| Raw WAV -> conditions, max abs | `8.1837e-5` | `7.6890e-5` | `2e-4` |
| Raw WAV -> EOF condition, max abs | `5.8174e-5` | `5.3942e-5` | `2e-4` |
| First DiT ODE mel, max abs | `1.0729e-6` | `2.1458e-6` | `1e-5` |

Counts:

- 40 ms: 51 normal windows plus 1 EOF window; exact replay matches all 52 recorded
  conditions (104 recorded ODE-step rows, two per window).
- 120 ms: 15 normal windows plus 1 EOF window; exact replay matches all 16 recorded
  conditions (32 recorded ODE-step rows).

B3-B cached-path additions (2026-12-16, separate `VcSession::load_cached` API;
the no-cache results above are unchanged):

| Check | 40 ms | 120 ms | Tolerance |
| --- | --- | --- | --- |
| Cached `VcSession` 6-window emitted mel, max abs | `1.2796e-6` | `1.6838e-6` | `1e-5` |
| Cached `DitOde` 8-window final x vs recorded upstream, max abs | `1.4305e-6` | `1.8775e-6` | `1e-5` |
| Cached GTM K/V projection, max abs (K / V) | `1.1921e-6` / `1.3113e-6` | `1.0729e-6` / `1.6689e-6` | `1e-5` |

These B3-B rows compare against the recorded `streaming_v1` fixtures. B4
(2026-12-17) now adds the live Python-vs-Rust full cached-path sequential parity
gate: an independent upstream Python reference was generated for both presets
(8 windows plus a seeded 4000-boundary probe over a real re-run prefix), and the
Rust cached path passed 1,624 comparisons with 0 failures. Worst max abs is
`9.059906e-6` (40 ms) / `1.287460e-5` (120 ms) under the documented cached
cross-framework tolerance `1e-4`; offsets, frames, caps, noise cache,
post-step == eval-2 cache, and reset state are exact. See
`docs/M5_B_DIT_KV_INSTRUMENTATION.md` for methodology, per-layer results, and
limitations (seeded reset probe, CPU ORT only, synthetic tensors).

The raw-WAV comparison is Rust-versus-recorded-PyTorch, not a live Python run. Its
error is dominated by the existing fbank and ASR parity limits; BN interpolation
itself is exact on recorded `bn_up` fixtures.

The ONNX DiT graphs declare dynamic temporal and condition dimensions, but
`DitSession::infer` intentionally enforces the fixed 8/16-frame contract used by the
committed fixtures. The session therefore rejects short EOF conditions rather than
silently padding them.

## What is not implemented

- **WavLM/ECAPA speaker encoding**: the caller supplies the 256-float embedding.
- **Vocoder**: no Vocos call and no waveform output.
- **Audio capture/playback, WASAPI, resampling**: no device or file I/O layer.
- **KV cache**: the default `VcSession::load` / `DitOde::load` path still runs the
  no-cache graph; its later windows are not upstream-equivalent because upstream
  advances its KV cache. The separate B3-B `VcSession::load_cached` path (added
  2026-12-16) uses the v2 cache graphs and per-session `KvCache`/GTM state; B4
  (2026-12-17) validated this cached path against a live independent Python
  reference for both presets under the documented cross-framework tolerance. It
  is a seeded reset probe, not an organic 4000-frame stream; see
  `docs/M5_B_DIT_KV_INSTRUMENTATION.md`.
- **Full streaming orchestration**: chunk sizes are caller-defined; no clock, jitter
  buffer, overlap-add, or realtime scheduling is provided.
- **Performance**: no RTF, latency, memory, low-end, or 4 GB claim is made. The tests
  measure numerical behavior only.

## Verification

```powershell
cargo fmt --all -- --check
cargo test --locked --workspace
cargo clippy --locked --workspace --all-targets -- -D warnings
.venv\Scripts\python.exe scripts\reference\build_fixture_manifest.py --verify
.venv\Scripts\python.exe -m unittest discover -s scripts\reference\tests
```

Measured at the R1 integration closeout:

- `cargo fmt --all -- --check`: clean.
- `cargo test --locked --workspace`: 83 tests passed, 0 failed. The 12 R1 integration
  tests include the model-backed 40 ms and 120 ms pipelines.
- `cargo clippy --locked --workspace --all-targets -- -D warnings`: clean.
- Fixture registry: `registry matches disk`.
- Python reference tooling: 24 tests passed.
- Upstream contract check: `CONTRACT: OK`.

B4 closeout verification (2026-12-17): `cargo test --locked --workspace`
125 passed, 0 failed; Clippy clean; changed files rustfmt-clean (the repo-wide
`cargo fmt --all -- --check` still reports only the pre-existing unrelated
blank-line diff in `crates/exvc1-asr/tests/asr_state.rs:391`); fixture registry
matches disk; Python `tests/reference/test_dit_cache_streaming.py` 7 passed,
`scripts/reference/tests` 24 passed; B4 report PASS (1,624 comparisons,
0 failures).

## Files

- `crates/exvc1-runtime/src/lib.rs` (new session and preset mapping)
- `crates/exvc1-runtime/tests/r1_integration.rs` (new integration tests)
- `crates/exvc1-decoder/tests/dit_parity.rs` (direct velocity-fixture test)
- `crates/exvc1-runtime/Cargo.toml` (`thiserror`)
- `crates/exvc1-decoder/src/lib.rs` (`DitOde`, shared-environment loaders)
- `crates/exvc1-asr/src/lib.rs` (`load_with_environment`, `ort_environment`)
- `Cargo.lock` (runtime dependency edge)
- `docs/R1_INTEGRATION.md` (this document)
- `docs/ROADMAP.md`, `docs/DEVELOPMENT_LOG.md`, `docs/RUST_PORTING.md`,
  `docs/TESTING.md`, `docs/NUMERICAL_PARITY.md`,
  `documentation/handoff/MILESTONE_STATUS.md`,
  `documentation/handoff/CLAUDE_HANDOFF.md`
