# R0 Closeout

**Status: CONDITIONALLY CLOSED.**

R0 is the reference-establishment and reproducibility batch. This document is the single record of
what passed, what is still open, and what is deferred. It supersedes stale status lines elsewhere;
those files now point here.

R0 is **not** fully closed. Do not mark it so without the three items in "What formal closure still
requires".

## What passed (mechanical scope)

Re-verified on the development PC during the closeout audit. Commands are in "Reproduction".

| Item | Result |
|---|---|
| Fixture registry | 33 fixtures, `registry matches disk` at audit time |
| Python reference-tool tests | 22/22 pass |
| Upstream contract check | `CONTRACT: OK` |
| ONNX graph inspection | 6 graphs read from real files and ORT sessions; all Rust contracts `status: ok`; zero `MISMATCH`; DiT cache graph `no_rust_consumer` |
| WavLM configuration | `CONFIG_MATCHES_ORIGINAL`; 0 missing keys, 1 training-only unexpected key |
| Streaming reproducibility, 40 ms | `run_a` vs `run_b` and `run_a` vs `run_c`: 253 files byte-identical |
| Streaming reproducibility, 120 ms | `run_a` vs `run_b` and `run_a` vs `run_c`: 108 files byte-identical |
| Fbank streaming vs whole-file | max abs diff `9.5367431640625e-07` over common frames, both presets |
| Upstream integrity around runs | `unchanged: true`; tree digest `cf2a5e3a…`, 42 files |
| Rust `cargo fmt --all -- --check` | pass (Windows, rustc 1.99.1) |
| Rust `cargo test --locked --workspace` | pass — **3 unit tests total** |
| Rust `cargo clippy --locked --workspace --all-targets -- -D warnings` | pass |
| `cargo run -p exvc1 -- verify` | `All verified assets are present.` |
| ISTFT parity | `max_abs_error=0.000000015`, `rmse=0.000000001` |
| DiT no-cache parity | 40 ms `1.907e-6`, 120 ms `1.669e-6` |
| ASR / speaker probes | shape + finiteness only: BN 2 / 4 frames; 256 finite embedding elements |

The three Rust tests are: one in `exvc1-audio`, one in `exvc1-core`, one in `exvc1-vocoder`.
`exvc1-asr`, `exvc1-speaker`, `exvc1-decoder`, and `exvc1-runtime` have none. **R0 does not
establish comprehensive test coverage.** The component probes print values and assert nothing.

## Resolved findings

### WavLM configuration (was C-1, UNVERIFIED)

* Original `WavLM-Large.pt`: 1,261,965,425 bytes, SHA-256
  `6FB4B3C3E6AA567F0A997B30855859CB81528EE8078802AF439F7B2DA0BF100F`.
* Active config `assets/upstream-models/wavlm_large_cfg.pt`: 1,908 bytes, SHA-256
  `B17F783CA70A14F4AECC1AAEFE4280BB63362EDCD42A891F47D6A99619253AB7`.
* Verdict `CONFIG_MATCHES_ORIGINAL`. 0 missing keys, 1 unexpected:
  `loss_calculator.projection.weight`, a training-only key absent from the inference `ECAPA_TDNN`.
* Establishes config provenance and key compatibility. Does **not** establish speaker-embedding
  parity on real speech, or redistribution permission.
* The post-promotion A/B run compares the promoted config with itself (cosine `1.000000`, max abs
  diff `0.0`), so it proves promotion happened, not correctness. The pre-promotion `0.679810` is a
  sensitivity observation, not a quality score.

### ONNX signatures (was F-04, PENDING-DEV-PC)

All six graphs read from the actual files. ASR uses `fb/offset/req/att/cnn` -> `bn/att_out/cnn_out`,
matching what the Rust crate feeds and reads. The export-script names (`fbanks/…/cnn_cache`) are not
the graph's names. The Rust wrapper does not read `att_out` or `cnn_out`; state feedback is future
work.

### ASR model identity (F-16)

* 80 ms and 160 ms ONNX are byte-identical: SHA-256
  `fcbf858fc235caedede0625b53b1813aa7f872affdb8a3bba5ba542f74ab77a1`, 75,785,394 bytes.
* Source JIT checkpoints differ in file bytes (246,292,087 vs 246,275,643) but their state_dict
  contents are identical: 718 tensors, 57,386,592 parameters, digest
  `14bfa9e05595a4a97ddc47b95d371c64bb4f322d61cf0f654ddc13db409bdc2f`.
* The presets differ only in runtime window/stride, offset init/step, and required cache. One model,
  two runtime configurations — consistent with the one-product framing.

### DiT `cache_embed` (F-17)

The two missing keys (`cache_embed.weight`, `cache_embed.bias`) are inert **on the tested streaming
path**: `run_rt.py` calls DiT with `cache=None`, and `runtime/src/dit.py` reads `cache_embed` only
inside `if cache is not None:`. Scoped to that path. Says nothing about the offline path, a
non-`None` cache, or the exported DiT cache ONNX graph.

## Open numerical question

**Precise Vocos float32 parity is not established.**

* The shipped Vocos figures (`3.0517578125e-5`, `RMSE 2.1593e-5`, `SNR 51.29 dB`) come from 16-bit
  WAV comparison — one quantization step, nothing finer.
* The scratch-copy `vocos-probe` prints six decimals: `max_abs_error=0.000005, rmse=0.000000`.
  That is a coarse bound. It cannot distinguish `4.70e-6` from `4.5e-6`.
* **Do not record `4.70e-6` or any precise float32 figure as a result.** A precise artifact requires
  a raw float32 Rust dump plus `scripts/reference/compare_float32.py`.
* `vocos-probe` overwrites `benchmarks/vocos_rust.wav`. Run it only from a scratch copy.

## Golden fixtures

* Canonical location: `reports/streaming_v1/<preset>/run_{a,b,c}/`. Not `tests/reference/`.
* ~78 MB total. **Not version-controlled.** The project root is not a Git repository.
* `reports/streaming_v1_post_wavlm/` is a duplicate: same file set, same per-file SHA-256, same
  settings and asset checks as `reports/streaming_v1/`. It is duplicate evidence, not an independent
  numerical validation — the runs use a synthetic speaker embedding, so the WavLM path is bypassed.
* Neither directory is to be deleted or moved until retention and tracking are decided.

## Licensing

**Unresolved. Public distribution is blocked.** There is no verified permission to redistribute all
upstream code, checkpoints, and third-party assets. No `LICENSE`, `COPYING`, or `NOTICE` exists in
the repository root or in `upstream/MeanVC2/`, although the upstream README and Hugging Face metadata
state Apache 2.0. WavLM provenance: Microsoft UniLM GitHub release
(`https://github.com/microsoft/UniLM/releases`), exact asset URL from upstream `initialization.py`.
The ECAPA fine-tune provenance and redistribution terms remain unresolved.

## What formal closure still requires

1. Documentation reconciliation — **done** in this stage; see the change list below.
2. A deliberate decision on Git initialization and golden-fixture tracking (`reports/` ~78 MB,
   `assets/upstream-models/*` excluded by `.gitignore`, `tests/fixtures/` currently excluded too).
3. A reviewable baseline/commit trail. Without a repository there is no diff to review.

## Deferred work (not completed, not implied)

* Real-speech numerical parity and listening evaluation — no dataset selected
  (`docs/REAL_SPEECH_DATA_POLICY.md`).
* 4000-frame cache/offset reset validation — not exercised. The 2 s input reaches max offset 204
  (40 ms) / 180 (120 ms).
* Real-mel Vocos validation — the fixture is a seeded Gaussian-noise mel.
* Full Rust end-to-end inference orchestration — `convert` / `stream` absent.
* Rust DiT KV-cache integration — the cache graph has no Rust consumer.
* Real-time audio capture and playback.
* Low-end CPU and 4 GB RAM performance validation — baseline host is 16 GB + RTX 4050.
* Gaming workload benchmarks.
* Licensing and redistribution review.
* Broader test coverage for ASR, speaker, decoder, and runtime crates.

## Reproduction

```powershell
# No weights needed
.venv\Scripts\python.exe scripts\reference\build_fixture_manifest.py --verify
.venv\Scripts\python.exe scripts\reference\check_upstream_contract.py
.venv\Scripts\python.exe -m unittest discover -s scripts\reference\tests -v

# Golden reproducibility (both presets)
.venv\Scripts\python.exe scripts\reference\check_reproducibility.py reports\streaming_v1\40ms\run_a reports\streaming_v1\40ms\run_b
.venv\Scripts\python.exe scripts\reference\check_reproducibility.py reports\streaming_v1\40ms\run_a reports\streaming_v1\40ms\run_c
.venv\Scripts\python.exe scripts\reference\check_reproducibility.py reports\streaming_v1\120ms\run_a reports\streaming_v1\120ms\run_b
.venv\Scripts\python.exe scripts\reference\check_reproducibility.py reports\streaming_v1\120ms\run_a reports\streaming_v1\120ms\run_c

# Rust gates
cargo fmt --all -- --check
cargo test --locked --workspace
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo run -p exvc1 -- verify
cargo run -p exvc1 -- istft-probe
cargo run -p exvc1 -- dit-probe --preset 40
cargo run -p exvc1 -- dit-probe --preset 120
```

### Known drift introduced by this stage

The fixture registry hashes documentation files. Correcting `benchmarks/RESULTS.md` therefore changes
its recorded SHA-256, so `build_fixture_manifest.py --verify` now reports exactly one entry:

```
hash changed: benchmarks/RESULTS.md
```

and `test_registry_matches_disk` fails for that reason alone. Exactly one of 33 entries differs.

Current on-disk value, for whoever regenerates the registry after review:

```
path    benchmarks/RESULTS.md
size    2346
sha256  1952a642dda6320174efb4cdb24544eb6a0abf6fcbf8d51a5afd3744f5111511
recorded (stale)  d7400424ee2ebbb319fd3f13f66c6ed3b22f399fb9494ea1d1b64725a3575f99
```

Regenerating `assets/fixtures_manifest.json` is a manifest write and was out of scope for this stage.
Until it is regenerated after review, the other 32 fixtures still verify and every numeric artifact is
unchanged. `check_upstream_contract.py` still reports `CONTRACT: OK` and `cargo fmt --check` still
passes.
