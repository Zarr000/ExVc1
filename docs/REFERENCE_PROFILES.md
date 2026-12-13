# Reference Profiles

ExVc1 has **one product and model identity**. The 40 ms and 120 ms configurations are
runtime-selectable *execution presets*, each backed by its upstream checkpoint and matching
ASR configuration. They are not separate products (no Lite/Balanced/Quality). Neither preset
is assumed better; a default will be chosen only after latency, CPU, memory and quality are
measured.

| Preset | VC chunk + future block | ASR graph | ASR window / stride | ASR offset init / step | ASR required cache |
|---|---|---|---|---|---|
| `40ms`  | 40 ms + 40 ms (80 ms total)   | Fast-U2++ 80 ms  | 11 / 8  | 4 / 2 | 4 |
| `120ms` | 120 ms + 40 ms (160 ms total) | Fast-U2++ 160 ms | 19 / 16 | 8 / 4 | 8 |

The ASR values are extracted programmatically from upstream `run_rt.py` by
`scripts/reference/check_upstream_contract.py`. `crates/exvc1-asr/src/lib.rs:32-34` currently
encodes only the window and required-cache values (`80 => (11, 4)`, `160 => (19, 8)`); stride and
offset init/step are not yet implemented in Rust.

The 80 ms and 160 ms ASR ONNX graphs are byte-identical and their source JIT state_dicts are
identical. The presets share one ASR model and differ only in these runtime parameters; see
`docs/R0_FINDINGS.md` F-16.

## Profiles

Results from different profiles must never be mixed, compared as if equivalent, or overwritten.
A changed procedure gets a new profile version and a new directory.

### `streaming_v1` — PRIMARY parity target

* **Oracle:** `upstream/MeanVC2/runtime/run_rt.py` (`VCRunner`), used unmodified through
  `scripts/reference/run_streaming_reference.py`.
* **Behaviour (verified in upstream source):** 160 ms input chunks (2560 samples at 16 kHz); Kaldi
  fbank with a carried sample/frame grid; stateful Fast-U2++ ASR with att/cnn caches and an offset
  that resets at 4000; BN interpolated per chunk with `align_corners=True`; precomputed GTM K/V
  (`gtm_kv`); sliding-window KV cache `(t_p + 1) * chunk_size` frames; 2 ODE steps (`N = 2`);
  4-frame noise carry-over between chunks; KV/offset reset at 4000 frames; Vocos with 2-frame
  overlap and a 160-sample linear crossfade.
* **Determinism:** CPU, upstream's single-thread setting kept, `process_file(seed=42)`, and noise
  *supplied* (see below).
* **Fixtures (canonical location):** `reports/streaming_v1/<preset>/<run>/`, each with a
  `fixture_manifest.json` carrying a SHA-256 for every file. Three runs per preset (`run_a`,
  `run_b`, `run_c`). Generated on the development PC that holds the weights.
* **Status (R0 closeout):** harness and checkers delivered and unit-tested; goldens generated for
  both presets and verified reproducible (see below).
* **Not yet tracked by Git:** `reports/` is not version-controlled and the project root is not a
  Git repository. Retention and tracking of these ~78 MB of goldens is an open decision; see
  `docs/R0_CLOSEOUT.md`.

### Reproducibility evidence (closeout)

Checked with `scripts/reference/check_reproducibility.py`:

* `run_a` vs `run_b` (independent repeat): byte-identical for both presets.
* `run_a` vs `run_c` (noise replayed from `run_a/noise.npy`): byte-identical for both presets. The
  comparison reports the expected `settings.noise` difference (generated vs replayed); the fixture
  files themselves match.
* 253 files compared at 40 ms, 108 at 120 ms.

### Duplicate directory — `reports/streaming_v1_post_wavlm/`

This directory holds the same runs repeated after the WavLM config promotion. Its file set, per-file
SHA-256 values, settings, and asset checks are **identical** to `reports/streaming_v1/` for both
presets (0 differing files). The generated fixtures use a `synthetic_gaussian` speaker embedding, so
the WavLM path is bypassed and the promotion could not change them.

Treat it as **duplicate evidence, not an independent numerical validation**. It shows only that the
promotion did not alter synthetic-speaker runs. It is not deleted, and it is not a second parity
check.

### `offline_unseeded_v0` — HISTORICAL, preserved unchanged

* **Source:** `scripts/run_python_baseline.py` -> `benchmarks/baseline_*`.
* **What it is:** a re-implementation of upstream's *offline* path (`src/infer/infer_e2e.py`
  conventions): unbounded KV cache, no `gtm_kv`, one global `align_corners=True` interpolation of
  the whole BN sequence, default `--steps 1`.
* **Known properties:** the torch RNG is **not seeded**, so it is not reproducible; the CUDA runs
  load the DiT through `load_checkpoint(..., device="cuda")`, which rounds weights through fp16;
  the speaker embedding was produced under the earlier hand-reconstructed WavLM config, which has
  since been replaced by the config extracted from the original checkpoint. The historical
  `benchmarks/baseline_*` files were not regenerated.
* **Rule:** kept as a smoke baseline only. It is **not** a parity target for streaming. Do not
  edit the script or overwrite `benchmarks/baseline_*`; their hashes are in
  `assets/fixtures_manifest.json`.

### `component_fixture_v0` — single-point component probes

`assets/onnx/dit_*.bin`, `benchmarks/vocos_*.bin`. Random-input, single-configuration probes. They
show that one operator-level comparison matched at one point; they are not representative-data
parity.

## Noise policy

Rust and PyTorch do not share RNG implementations. Parity tests therefore use **explicit noise
fixtures**:

* The harness injects noise by replacing the single `torch.randn(1, L, 80, ...)` call inside
  upstream's `_vc_step` (the signature is asserted by the contract check). Draws come from a seeded
  NumPy generator or from `--noise-file`, and are saved as `noise.npy` `[N, L, 80]` float32.
* Rust parity tests consume `noise.npy`. Production Rust may use any Gaussian generator; its output
  is then compared statistically, never bit-for-bit.
* `noise.npy` holds the raw draws. The effective DiT input (after upstream overwrites the first
  block with the carried-over noise) is recorded as `dit/x.npy`.

## Speaker-embedding sources in fixtures

Each manifest records which one was used: `fixed_file`, `synthetic_gaussian` (smoke only; not
derived from any voice), or `wavlm_ecapa` (uses the config extracted from the original WavLM
checkpoint; the config now matches the original, but real-speech speaker parity remains pending).

The generated `streaming_v1` goldens use `synthetic_gaussian` (seed 1), so they are independent of
the WavLM path. Fixtures that must stay independent of the WavLM question should use `fixed_file` or
`synthetic_gaussian`.

## Real speech

No real-speech fixtures exist. See `docs/REAL_SPEECH_DATA_POLICY.md`.
