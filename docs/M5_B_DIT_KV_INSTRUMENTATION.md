# M5 Workstream B — DiT attention KV cache instrumentation

Status: **Python oracle (B1) and streaming cache ONNX export (B2-B) implemented and
validated for both presets, 2026-12-16. Rust B3-B wiring and B4 sequential parity
remain pending.**

Reference target: `upstream/MeanVC2/runtime/run_rt.py` at MeanVC2 commit
`13acf84c1bf135ea5edad9c245b345289b06b33e`, specifically the streaming DiT path
in `runtime/src/dit.py` and `runtime/src/modules.py`. Per the plan, the
inference-side `src/infer/dit_kvcache.py` is **not** used as the oracle.

## What was added

- `scripts/reference/instrument_streaming_dit_kv_b.py` passively wraps
  `runner.vc` in a recording proxy and attaches forward hooks to the existing
  upstream attention processors. It calls the pinned runtime streaming API; it
  does not copy, rewrite, replace, or export the network.
- Golden tensors are consumed from the existing
  `reports/streaming_v1/<preset>/run_a` fixtures. The instrument replays those
  inputs through the real model and reconstructs every cache transition in NumPy
  to compare against what upstream produced.
- Every output is written as `.npy` with a sha256-hashed index, and the upstream
  tree digest is recorded before and after the run.

The oracle changes no files outside its `--out-dir`; it does not modify upstream,
Rust, DiT, Vocos, runtime, or model assets.

## Measured cache contract (Gate B1)

`caps[L] = (t_p[L] + 1) * chunk_size`, with `t_p = [2, 2, 1, 1]` and
`t_f = [1, 0, 0, 0]` confirmed identical across both presets.

| Preset | chunk | block | cond frames | caps | windows | evals |
|---|---|---|---|---|---|---|
| 40 ms | 4 | 4 | 8 | `[12, 12, 8, 8]` | 52 | 104 |
| 120 ms | 12 | 4 | 16 | `[36, 36, 24, 24]` | 16 | 32 |

Both rows match the lengths the plan predicted in B1, independently.

Warm-up, per layer, from cold:

- 40 ms: layers 0/1 `[4, 8, 12, 12, …]`, layers 2/3 `[4, 8, 8, 8, …]`
- 120 ms: layers 0/1 `[12, 24, 36, 36, …]`, layers 2/3 `[12, 24, 24, 24, …]`

Upstream order, reproduced exactly and verified bitwise (`cache_max_abs = 0.0`
over every window of both presets):

    cache_next = concat(cached, fresh, axis=time)[:, :, :-block_size, :][:, :, -cap:, :]

Collapsing the trim and the slide into one index expression is wrong; the two
steps are separate and the instrument checks them as written above.

### Caps are per-layer, and so are positions

Layers 2/3 saturate before layers 0/1, so the same tensor index carries
different absolute positions depending on the layer. At the final 40 ms window
(offset 204): cached lengths `[12, 12, 8, 8]`, oldest positions
`[192, 192, 196, 196]`, all converging on newest position 211. A port that
tracks one shared cache length will diverge from the reference as soon as
layer 0 saturates.

## RoPE position contract

Derived from the pinned source, then verified against real tensors:

- `run_rt.py:272-277` passes `cache=None` alongside `kv_cache`, so the
  token-level `cache_embed` branch (`dit.py:319-325`) never executes in
  streaming. `cache_embed.weight`/`.bias` are absent from the checkpoint and are
  tolerated as missing on load — consistent with dead code, not a lost feature.
- `dit.py:327` builds frequencies spanning `offset + cond_frames`;
  `apply_rotary_pos_emb` tails them onto the tensor it receives
  (`freqs[:, -t.shape[-2]:, :]`). So concatenated key index `i` holds absolute
  position `(offset + cond_frames) - key_len + i`, and query index `j` holds
  `offset + j`.
- Rotation is applied **after** the concatenation (`modules.py:314-318`), so the
  persisted cache holds **unrotated** K/V. The cache therefore transports frames
  byte for byte with no re-rotation; this is checked one step at a time against
  the previous window's committed stage-2 output.

Verified across all 136 evals of both presets: one `apply_rotary_pos_emb`
construction per eval, frequency span equal to `offset + cond_frames`,
`rot_dim == dim_head == 64` (full head dimension rotated), and each attention
mask spanning the full per-layer concatenated key. Zero position conflicts.

## Two-eval ODE protocol

Confirmed for every window: both ODE stages receive the **same** pre-step cache
snapshot, only the stage-2 returned cache is persisted, and the two stages'
outputs differ from each other. The 4-frame noise cache is separate from K/V
state and survives the reset boundary.

## Reset boundary — forced, not observed

`reset_probe` seeds `runner.vc_offset = 4000`, runs one step, then restores the
saved cache, offset and noise state. At the threshold both evals saw no cache,
the offset reset and then advanced by `chunk_size`, and the cache rebuilt from
scratch at `[4, 4, 4, 4]`. The noise cache survived but was replaced, not
cleared.

This is a seeded probe: the 52-window 40 ms stream reaches offset 204 and the
16-window 120 ms stream reaches 180, so neither hits 4000 naturally. Reaching it
organically would need roughly 1000 windows of replay. `runner_restored: true`
records that the probe left no residue in the main run.

## Numerical results

Cross-process tensor comparison uses a published tolerance, `FLOAT_TOL = 1e-5`,
written into the manifest alongside the measured maxima. Bitwise identity is not
achievable across processes because matmul and softmax reduction order differ
between runs; the fixture records the same band itself
(`fbank_grid_max_abs_diff_over_common_frames ~= 9.5e-7`), so the tolerance sits
about 10x above it. Comparisons **inside** one forward — cache reconstruction,
tail-versus-fresh — remain bitwise, because those tensors come from the same
kernels in the same run.

| Metric | 40 ms | 120 ms |
|---|---|---|
| `cache_max_abs` | 0.0 (bitwise) | 0.0 (bitwise) |
| `tail_vs_fresh_max_abs` | 0.0 (bitwise) | 0.0 (bitwise) |
| `cond_max_abs` | 0.0 (bitwise) | 0.0 (bitwise) |
| `x_max_abs` | 9.5e-7 | 9.5e-7 |
| `velocity_max_abs` | 2.4e-6 | 2.4e-6 |
| `mel_max_abs` | 8.9e-7 | 1.1e-6 |

All 17 checks pass on both presets; exit status 0. The emitted-mel crop B4 asks
for (`x[:, :chunk_size, :]` only) is covered by the per-window mel comparison,
which ran for 52/52 and 16/16 windows.

### Determinism

Two independent full 40 ms replays produced byte-identical sha256 indices across
all 2,907 output files. The oracle is reproducible, so a Rust mismatch is
attributable to the port rather than to run-to-run variance.

## Running B

    .venv/Scripts/python.exe scripts/reference/instrument_streaming_dit_kv_b.py \
        --preset 40ms --golden reports/streaming_v1/40ms/run_a \
        --out-dir reports/dit_kv_v1/40ms_full_<stamp>

`--preset 120ms` with `reports/streaming_v1/120ms/run_a` for the second
geometry; `--max-windows N` for a fast smoke run. Exit 0 means every check
passed; a nonzero exit prints the failing check names. Requires the model assets
listed in the plan's section 6 and the pinned upstream checkout.

## Repository hygiene

The upstream submodule pointer remains
`13acf84c1bf135ea5edad9c245b345289b06b33e` and no tracked upstream file
changed; the run records the tree digest before and after and asserts equality.
One investigation probe created untracked bytecode at
`upstream/MeanVC2/runtime/src/__pycache__`; it was removed with a targeted
delete (no `git clean`/`git reset`) and the tree re-verified clean. Run artifacts
live under `reports/`, which is not version-controlled.

## Rust B3-A state machine

`crates/exvc1-decoder/src/kv_cache.rs` implements the per-layer caps,
trim-then-slide transition, immutable pre-step snapshot, and step-start reset
ordering. `begin_step` is the only reset owner; `advance_offset` only advances
after a completed window. The tests in `crates/exvc1-decoder/tests/kv_cache.rs`
cover both presets, the 3996 -> 4000/4008 boundary, value-level trim/slide
ordering, stale and duplicate commit rejection, and input validation.

### B3-A.1 freshness hardening

A monotonic `revision: u64` was added to `KvCache` and `KvSnapshot`.
`begin_step`, `reset`, `advance_offset`, and a successful commit each advance it
with `checked_add`; overflow panics rather than wrapping, because a reused
revision could admit a stale step. `commit_final_eval` rejects a step whose
snapshot revision **or** offset differs from the cache's current state, then
still compares layer contents, so a stale step can no longer be accepted merely
because the buffers happen to match. That was the concrete hole: a `reset` on an
already-empty cache at offset zero left content byte-identical, so a snapshot
from before the reset committed cleanly. `reset` now advances the revision even
when it changes nothing, and `StepState` is `#[must_use]`.

Key positions are now explicit about negativity. `checked_key_position` returns
`None` for an out-of-range index or a position below zero, and `key_position`
panics instead of returning a negative RoPE index; `begin_step` cannot produce
such a snapshot, since the offset always covers the cached frames.

`commit_ode_step(step, &[eval1, eval2])` is the two-evaluation entry point: it
consumes the step and stores `evals[1]` only, so upstream's "persist the second
ODE evaluation" rule (`run_rt.py:280-281`) is structural rather than a calling
convention. `commit_final_eval` remains the single-evaluation primitive and the
transition oracle.

### Corrected transport-prefix invariant

The B2-A audit proposed comparing the first `min(O, L)` output frames against
the last same number of snapshot frames. That is wrong once a layer saturates.
With `L` snapshot frames, `C` conditioning frames, `B` block frames,
`N = C - B` retained new frames, and `O` output frames, the correct retained
prefix is `R = min(L, max(0, O - N))` and the invariant is
`post_step[0..R] == snapshot[L-R..L]`, compared bitwise. A unit test and a
two-preset test assert both the arithmetic and the actual transition at warm and
saturated lengths.

The B2-B graph output and Python-side transport validator now exist (see below);
the Rust state machine still consumes fresh K/V, not graph cache tensors, and no
Rust/Python sequential parity has been run. Wiring Option B post-step outputs
into the Rust state machine is B3-B work.

## B2-B streaming cache ONNX export

The B2-B export implements Option B: the graph returns the velocity plus the
**complete post-step K/V cache for all four layers**, and Rust owns snapshotting,
running both ODE evaluations on the same pre-step snapshot, selecting the second
evaluation's cache, persisting it, advancing the offset and resetting.

### Files

- `scripts/export_dit_cache_streaming.py` — exporter, graph-contract assertions,
  structural inspection.
- `scripts/validate_dit_cache_streaming.py` — ONNX checker/ORT sweep, numerical
  parity against the runtime, cold-start and control checks, sequential replay.
- `tests/reference/test_dit_cache_streaming.py` — 7 no-pytest unit tests for the
  exporter helpers, cap-slice equivalence and contract validation.
- `assets/onnx/dit_40ms_cache_v2.onnx`, `assets/onnx/dit_120ms_cache_v2.onnx` —
  the new versioned graphs (Git-ignored, pinned in `assets/manifest.json`).
  The pre-existing `dit_40ms_cache.onnx` was not overwritten or modified.

### Export architecture

The exporter imports the **streaming runtime** `src.dit.DiT` from
`upstream/MeanVC2/runtime` (never `src/infer/dit_kvcache.py`) and loads the
checkpoint the runtime way:

- `DiT(**config["model"])` with `config_40ms_40ms.json` /
  `config_120ms_40ms.json`;
- `load_state_dict(weights, strict=False)`, asserting unexpected keys are empty
  and missing keys are exactly `cache_embed.weight`, `cache_embed.bias` (the
  dead mel-cache branch; `cache=None` in streaming). Any other missing key fails
  the export loudly.

`StreamingDitCache` wraps the unmodified upstream `DiT` and calls it with
`is_inference=True`, `cache=None`, `kv_cache=[(k1,v1)...(k4,v4)]` and
`gtm_kv=(gtm_k,gtm_v)`. For each layer it applies an **unconditional**
`x[:, :, -cap:, :]` to the returned post-step K and V. Upstream's
`if new_kv_cache[0].shape[2] > max_cache_frames` (`modules.py:300`) is a Python
branch evaluated at trace time, so it cannot generalize; a negative slice start
clamps, so the unconditional wrapper slice is identical to upstream's branch for
every length (`<= cap` keeps all frames, `> cap` keeps the last `cap`) and is
idempotent. Tracing at saturation also bakes upstream's own branch, so the final
graph contains both the block-level and wrapper-level cap slices; both are
equivalent. `tests/reference/test_dit_cache_streaming.py` proves the slice
equality and idempotence for lengths `0..cap+6`, and the validation sweep covers
every legal length.

RMSNorm is exported with `native_rms_norm=False` (decomposed) because
`F.rms_norm` has no opset-17 lowering; the numerical reference uses the runtime
default `native_rms_norm=True`, so the decomposition difference is measured as
part of the parity error rather than hidden. The checkpoint is unchanged.

Each preset is exported as a separate graph, at a saturated example (input cache
length = per-layer cap, `offset = max(cap)`) with opset 17. All 16 cache
tensors (8 inputs, 8 outputs) have their frame axis (dim 2) declared dynamic with
16 distinct dimension symbols; no other input is declared dynamic in this
version (`x` and `cond` keep the preset's fixed `cond_frames`).

### Graph contracts

Inputs (16, in order) and outputs (9, in order):

| # | Input | dtype | shape (40 ms / 120 ms) |
|---|---|---|---|
| 0 | `x` | FLOAT | `[1, 8, 80]` / `[1, 16, 80]` |
| 1 | `t` | FLOAT | `[1]` |
| 2 | `r` | FLOAT | `[1]` |
| 3 | `cond` | FLOAT | `[1, 8, 256]` / `[1, 16, 256]` |
| 4 | `spks` | FLOAT | `[1, 256]` |
| 5 | `gtm_k` | FLOAT | `[1, 32, 256]` |
| 6 | `gtm_v` | FLOAT | `[1, 32, 256]` |
| 7 | `offset` | INT64 | `[]` (scalar) |
| 8–15 | `k1,v1,k2,v2,k3,v3,k4,v4` | FLOAT | `[1, 2, cache_len_0..7, 64]` |

| # | Output | dtype | shape |
|---|---|---|---|
| 0 | `velocity` | FLOAT | `[1, cond_frames, 80]` |
| 1–8 | `k1_out,v1_out,...,k4_out,v4_out` | FLOAT | `[1, 2, out_len_0..7, 64]` |

Graph metadata (identical counts for both presets):

| Property | 40 ms | 120 ms |
|---|---|---|
| path | `assets/onnx/dit_40ms_cache_v2.onnx` | `assets/onnx/dit_120ms_cache_v2.onnx` |
| size | 53,839,659 bytes | 53,839,659 bytes |
| SHA-256 | `48164b306a563ca659d9734e5f7649c21776654db85946ffd2cee6317df94342` | `f18f1a40b6516fd5de2a43b68d8e518ed48e8bdfe3d0b4ba07f7c7f6c3a7158e` |
| opset / IR | 17 / 8 | 17 / 8 |
| nodes / initializers | 2267 / 89 (53,390,272 B) | 2267 / 89 (53,390,272 B) |
| ONNX checker | pass | pass |
| unsupported ops (opset 17 schemas) | none | none |
| ORT | CPUExecutionProvider | CPUExecutionProvider |

Structural checks enforced by both exporter and validator:

- Every cache input feeds only a `Concat` node (cache projection/concat is
  inside the graph).
- 8 future-block trim slices (`Slice` with `ends=[-4]`, `axes=[2]`) — K and V
  per layer.
- 16 frame-axis cap slices (`Slice` with `ends=[INT64_MAX]`, `axes=[2]`): per
  layer K/V, once inside the block (`-12`/`-8` for 40 ms, `-36`/`-24` for
  120 ms) and once at the wrapper output.
- 4 mask `Range` limits each trace to `Shape(Concat(k<layer>, fresh_k))`, i.e.
  the attention mask length is data-driven from the current concatenated cache
  length, not frozen at the trace length.
- 1 RoPE `Range` limit traces to `Cast(Add(offset, const))` with const `8`
  (40 ms) / `16` (120 ms), so absolute positions follow `offset + cond_frames`.
- No cache input/output has a static dim-2 value; all 16 are symbolic.
- The graph contains only standard opset-17 operators; `onnx.checker` passes;
  ORT CPU runs every sweep case.

### Validation matrix

Reference is the actual runtime streaming path `DiT.forward(is_inference=True,
cache=None)` with `native_rms_norm=True`, using the same `(t, r)` pairs as
`run_rt._vc_step`: `(1.0, 0.5)` and `(0.5, 0.0)`. Each case compares all 9
outputs (velocity + 8 K/V caches) against the runtime.

| Preset | Swept cache lengths | Offset families | Extra states | Cases × 2 stages |
|---|---|---|---|---|
| 40 ms | `0, 4, 8, 12` (all chunk multiples) | `offset = len` and `offset = 204` | pre-reset 3996, post-reset cold 0 | 20 records |
| 120 ms | `0, 12, 24, 36` (all chunk multiples) | `offset = len` and `offset = 204` | pre-reset 3988, post-reset cold 0 | 20 records |

Both ODE stages are covered per case; each stage gets the same pre-step cache
inputs in this per-eval comparison. Output cache lengths for each input length:

- 40 ms: `0 -> [4,4,4,4]`, `4 -> [8,8,8,8]`, `8 -> [12,12,8,8]`,
  `12 -> [12,12,8,8]` (layers 2/3 cap early).
- 120 ms: `0 -> [12,12,12,12]`, `12 -> [24,24,24,24]`,
  `24 -> [36,36,24,24]`, `36 -> [36,36,24,24]`.

Sequential replay (8 windows, two ODE stages per window, 40 ms at offsets
0,4,...,28; 120 ms at 0,12,...,84): each window snapshots the graph's current
cache for both stages, persists only the stage-2 graph output as the next
window's cache, advances the offset by `chunk_size`, and feeds the Euler-updated
`x` to the next stage/window. The torch reference follows the same protocol.

### Numerical results

`PARITY_MAX_ABS_TOL = 1e-4` and `CONTROL_MIN_MAX_ABS = 1e-2` are fixed in the
validator; parity passed on both presets (exit 0) and both controls fail loudly
at orders of magnitude above their floor.

| Metric | 40 ms | 120 ms |
|---|---|---|
| matrix worst max abs (all cases/tensors) | `9.894e-6` (`v2_out`) | `1.562e-5` (`v4_out`) |
| matrix worst normalized rel. (`max_abs / max|ref|`) | `2.220e-6` | `2.636e-6` |
| mean abs averaged over all cases/tensors | `4.707e-7` | `4.876e-7` |
| sequential worst max abs (8 windows) | `5.841e-6` (`k3_out`) | `9.298e-6` (`k4_out`) |
| sequential worst normalized rel. | `1.297e-6` | `1.578e-6` |
| cold start: torch `kv_cache=None` vs zero-length cache | `0.0` (bitwise) | `0.0` (bitwise) |
| cold start: graph vs upstream `None` | `7.629e-6` | `1.562e-5` |
| cold start graph output lengths | `[4,4,4,4]` | `[12,12,12,12]` |
| control: wrong head-slice RoPE max abs | `3.814` | `5.165` |
| control: all-visible mask max abs | `2.474` | `1.439` |
| offset gauge invariance, torch / graph (`offset+4` delta) | `2.027e-6` / `2.623e-6` | `2.503e-6` / `2.444e-6` |

Per-output worst max abs (matrix):

| Output | 40 ms | 120 ms |
|---|---|---|
| `velocity` | `4.321e-6` | `3.815e-6` |
| `k1_out` / `v1_out` | `2.623e-6` / `2.384e-6` | `2.563e-6` / `3.815e-6` |
| `k2_out` / `v2_out` | `3.830e-6` / `9.894e-6` | `3.338e-6` / `5.245e-6` |
| `k3_out` / `v3_out` | `4.172e-6` / `6.676e-6` | `5.841e-6` / `1.049e-5` |
| `k4_out` / `v4_out` | `4.292e-6` / `7.868e-6` | `4.649e-6` / `1.562e-5` |

Tolerance justification: the export uses decomposed RMSNorm while the runtime
reference uses `F.rms_norm`, and ONNX Runtime's float32 accumulation order
differs from PyTorch's; observed worst max abs is `1.562e-5` against tensor
magnitudes around 6–7, normalized ~`2.6e-6`. `1e-4` gives ~6.4× headroom above
the observed maximum without weakening the earlier float32 comparisons. Pure
element-wise relative error is not a useful summary here because individual
entries near zero inflate it (up to `0.495` on 40 ms); the normalized relative
error (`max_abs / max|ref|`) is reported instead. The RoPE and mask controls
falsify silent alignment/attention regressions: both exceed `1e-2` by >100×
while the real graph parity stays below `1e-4`.

### Reproduce

    .venv/Scripts/python.exe scripts/export_dit_cache_streaming.py --preset both
    .venv/Scripts/python.exe scripts/validate_dit_cache_streaming.py --preset both --windows 8
    .venv/Scripts/python.exe tests/reference/test_dit_cache_streaming.py

Latest structured output: `reports/dit_kv_v1/b2b_final/20261216T024513Z/parity.json`
(Git-ignored). The exporter's structural report is written with
`--report <path>` and was kept outside the repository this run.

### Known limitations

- The graph is stateless: snapshotting, both evals on one snapshot, selecting
  eval 2, persisting the cache without re-trim/re-cap, offset advancement and
  reset remain Rust-side (B3-B) and are not wired yet.
- The graphs assume the runtime's legal streaming states: cache lengths are
  multiples of `chunk_size` (`0, 4, 8, 12` / `0, 12, 24, 36`) and `offset >=`
  the largest per-layer cache length. The mask grid in upstream
  `try_cached_mask` is built for chunk-aligned lengths; non-chunk-multiple
  lengths are not validated (and are not reachable from `_vc_step`).
- Separate graphs per preset; no single combined preset graph.
- Only ONNX Runtime CPU is validated; CUDA/DirectML providers were not tested.
- The old `dit_40ms_cache.onnx` remains in place untouched (legacy static
  graph); Rust `dit_parity.rs` still consumes only the no-cache exports. No
  consumer has been switched to v2 yet.
- Synthetic random tensors were used, not real speech; Vocos, the speaker path
  and the full voice conversion pipeline were not invoked.

## What is not claimed

This validates the upstream **Python** streaming DiT cache path, produces the
oracle B4 requires, and validates the B2-B ONNX cache graphs against that
runtime in Python. No Rust/ONNX numerical parity is claimed. A Rust cache state
machine exists (gate B3-A, `crates/exvc1-decoder/src/kv_cache.rs`) with contract
tests in `crates/exvc1-decoder/tests/kv_cache.rs`; it is not wired into
`DitSession`, `DitOde`, or `VcSession`, and `crates/exvc1-decoder/tests/dit_parity.rs`
still exercises only the `{stem}_no_cache.onnx` export. B3-B (Rust Option B
consumption/wiring) and B4 (Rust sequential parity) remain pending. Vocos, the
speaker path and the conversion pipeline are not invoked. The synthetic
reference and source signals are generated fixtures, not a real person's voice.

One correction to the plan's closing note: this machine has `cargo 1.99.1` and
`rustc 1.99.1`, so B3 is not blocked here. That statement in
`docs/M5_EXECUTION_PLAN.md` described the 2026-12-13 source-only handoff.
