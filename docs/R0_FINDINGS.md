# R0 Findings Registry

Every finding from the initial repository audit, with its evidence class and what closes it.

Evidence tags: **[S]** verified in source, **[X]** verified by executing something, **[D]** reported by
documentation only, **[I]** inferred risk, **[U]** unknown/unverifiable from the source-only archive.

Status: **VERIFIED**, **UNVERIFIED**, **CORRECTED** (an earlier audit statement was withdrawn or
changed), **PENDING-DEV-PC** (tooling delivered; needs the machine that holds the weights/graphs),
**RESOLVED** (evidence now exists; the finding no longer blocks), **SUPERSEDED** (a later entry in
this file replaced the status).

## Corrections to the initial audit report

### C-1 — WavLM configuration concern: RESOLVED (was UNVERIFIED)

Two earlier positions are withdrawn; the finding is now closed on config provenance.

Withdrawn 1: the initial audit compared the reconstructed Fairseq-style configuration with Hugging
Face configuration fields (`feat_extract_norm`, `do_stable_layer_norm`, `do_normalize`) and implied
a mapping between the two naming systems. **That mapping was not demonstrated and is withdrawn as
evidence.** Hugging Face fields are not an authority for a Fairseq/s3prl configuration.

Withdrawn 2: R0 then left the question UNVERIFIED because the original checkpoint had not been
acquired. It has since been acquired and inspected.

Resolution — evidence `reports/wavlm_cfg_report_postpromotion.json` [X]:

* Original Microsoft checkpoint `WavLM-Large.pt`: 1,261,965,425 bytes, SHA-256
  `6FB4B3C3E6AA567F0A997B30855859CB81528EE8078802AF439F7B2DA0BF100F` (re-hashed during the
  closeout audit).
* Its embedded `cfg` was extracted and promoted to `assets/upstream-models/wavlm_large_cfg.pt`
  (1,908 bytes, SHA-256 `B17F783CA70A14F4AECC1AAEFE4280BB63362EDCD42A891F47D6A99619253AB7`).
* Verdict: `CONFIG_MATCHES_ORIGINAL` — all fields equal.
* Fine-tuned checkpoint load with the active config: **0 missing keys, 1 unexpected key**
  (`loss_calculator.projection.weight`). The inference `ECAPA_TDNN` in
  `upstream/MeanVC2/runtime/src/speaker.py` neither defines nor consumes `loss_calculator`; the key
  is a training-only parameter outside that module. The earlier hand-reconstructed config produced
  2 missing / 15 unexpected keys.
* Weight-derived conv-feature-extractor structure: 7 conv layers, 1-D normalization parameters on
  all seven, consistent with `extractor_mode: layer_norm`.

What this establishes: config provenance and checkpoint-key compatibility.
What it does **not** establish: WavLM/ECAPA numerical parity on real speech, real-speech embedding
quality, or redistribution permission. The pre-promotion synthetic A/B cosine (`0.679810`) is a
sensitivity observation only, not a quality score. The post-promotion A/B run compares the promoted
config with itself (cosine `1.000000`, max abs diff `0.0`) and therefore proves only that promotion
was applied, not that the embedding is correct.

Consequence for fixtures: streaming fixtures that must not depend on the speaker path still use
`--spk-embedding` / `--spk-synthetic-seed`. The generated goldens use `synthetic_gaussian` and are
unaffected by this resolution either way.

### C-2 — Vocos float parity: not established (confirmed at closeout)

The audit stated that a comparison involving 16-bit WAV files showed roughly 1e-6 float agreement
while also acknowledging that quantization hides the true float error. **That conclusion is
withdrawn.** A 16-bit comparison cannot support a float-parity statement.

Facts, with what each does and does not show:

* The documented numbers (`max 3.0517578125e-5`, `RMSE 2.1593e-5`, `SNR 51.29 dB`) reproduce from the
  shipped WAVs [X]. `3.0517578125e-5` is exactly 1/32768, one 16-bit step. They show agreement to
  about one quantization step on a Gaussian-noise mel, nothing finer.
* The Rust `vocos-probe` does compute a float32-vs-float32 error (Rust output vs
  `benchmarks/vocos_python.bin`) [S], but prints it with six decimals (`{:.6}`,
  `crates/exvc1-runtime/src/main.rs:148-155`), so errors near 1e-6 are not resolved, and no result
  from it is recorded in the docs. **It also overwrites `benchmarks/vocos_rust.wav`** (line 147).
* The independent ISTFT stage figure (`1.5e-8`) comes from `istft-probe`, which prints nine decimals
  and compares unquantized data [S][X]. It covers the ISTFT stage only, on one noise-derived
  spectrum. Re-run at closeout: `max_abs_error=0.000000015`, `rmse=0.000000001`.
* The vocoder fixture is a seeded Gaussian-noise mel (`scripts/probe_vocos.py`), not a real mel [S].

**No float32-to-float32 parity claim is made for the full Vocos port.** Method to establish one:
`scripts/reference/compare_float32.py REFERENCE CANDIDATE` on raw float32 data (R0 runbook, step 4).
Producing a full-precision Rust float32 dump needs either a Rust change or a separate diagnostic
program; neither is authorized in R0 (decision requested in the R0 report).

Closeout note — do not quote a precise float32 figure. A probe run from a scratch copy of the built
binary at closeout printed `max_abs_error=0.000005, rmse=0.000000` at six decimals. That is
consistent with an error in the low single-digit 1e-6 range, but it cannot distinguish 4.70e-6 from
4.5e-6 or 5.4e-6. Any figure such as `4.70e-6` is **not** a verified result and must not be recorded
as one. Precise float32 parity stays unverified until a sufficiently precise, reproducible artifact
exists. `vocos-probe` must not be run in the project tree because it overwrites
`benchmarks/vocos_rust.wav`.

## Findings

| ID | Finding | Evidence | R0 status / how to close |
|---|---|---|---|
| F-01 | Baseline and ONNX exports follow upstream's *offline* path (`src/infer/`); upstream's streaming runtime (`runtime/run_rt.py`, `runtime/src/`) is a different code path (bounded KV, `gtm_kv`, per-chunk interpolation, 2 ODE steps, crossfaded vocoder). | [S] | RESOLVED: `streaming_v1` harness + contract check delivered; goldens generated for both presets at `reports/streaming_v1/`. |
| F-02 | `run_python_baseline.py` never seeds torch; shipped CPU vs CUDA mels correlate 0.63 (40 ms) / 0.83 (120 ms); CUDA path rounds DiT weights through fp16. | [S][X] | Preserved and labelled `offline_unseeded_v0`; not a parity target. |
| F-03 | WavLM reconstructed config vs original. | [X] | RESOLVED, see C-1: `CONFIG_MATCHES_ORIGINAL`; 0 missing / 1 training-only unexpected key. Real-speech speaker parity remains pending. |
| F-04 | Rust ASR feeds `fb/offset/req/att/cnn` and reads `bn`; the archived export script names `fbanks/offset/req_cache/att_cache/cnn_cache` -> `bn, att_cache_out, cnn_cache_out`. | [S] names; [X] hashes | RESOLVED: `reports/onnx_signature_report.json` reads the real graphs and ORT sessions. Both ASR graphs use `fb/offset/req/att/cnn` -> `bn/att_out/cnn_out`; all six Rust contracts `status: ok`, zero mismatches. See the ASR identity note below. |
| F-05 | DiT cache graph: fixed `[1,2,4,64]` cache shapes, no dynamic axes, a zero "warm" cache unlike upstream's real start state (`kv_cache=None`), output never compared, no Rust loader. | [S] | Unchanged by R0 (belongs to the DiT work after approval). `inspect_onnx.py` reports it as `no_rust_consumer`. |
| F-06 | Vocos float parity. | see C-2 | CORRECTED: not established. No precise float32 figure may be quoted. |
| F-07 | Rust probes print values but assert nothing; only 3 Rust unit tests exist; 4 crates have none. | [S][X] | Still open. Rust change; out of R0 scope. Confirmed at closeout: 3 tests total (audio 1, core 1, vocoder 1); asr, speaker, decoder, runtime have 0. |
| F-08 | Pipeline stages absent in Rust: Kaldi fbank, ASR state feedback, BN interpolation, ODE/noise loop, mel transform, vocoder overlap, audio I/O. | [S] | Out of R0 scope. Streaming goldens now provide the per-stage references. |
| F-09 | Upstream loads checkpoints with `strict=False` and never inspects the result. | [S] | RESOLVED for the streaming path: every manifest records each `load_state_dict` result; WavLM covered by `inspect_wavlm_config.py`. |
| F-10 | Archive has no `.git`; the documented upstream commit cannot be checked. | [S] | Digest of `upstream/MeanVC2` as received recorded in `assets/fixtures_manifest.json`; harness verifies upstream unchanged around each run (`unchanged: true`). |
| F-11 | Documentation drift (M3 `[x]`; Vocos "not passing"; log line claiming cache-graph probes; stale ECAPA licence line; malformed manifest row). | [S] | Fixed in R0; further drift corrected at closeout (`docs/R0_CLOSEOUT.md`). |
| F-12 | `vocos-probe` overwrites `benchmarks/vocos_rust.wav`. | [S] | Runbook: run probes from a scratch copy; registry hash verifies the original. |
| F-13 | Linux build and the 3 unit tests pass under rustc 1.97.1; workspace type-checks with ORT 1.31.0; fmt/clippy not run. | [X] | SUPERSEDED: Windows build verified at closeout under rustc 1.99.1. `cargo fmt --check`, `cargo test --locked --workspace`, and `cargo clippy --locked --workspace --all-targets -- -D warnings` all pass. |
| F-14 | Real-speech evaluation data not selected. | n/a | PENDING; see `docs/REAL_SPEECH_DATA_POLICY.md`. |
| F-15 | Licensing/redistribution unresolved; no LICENSE/NOTICE in repo or upstream checkout. | [S] | Zarr Team licensing audit; public distribution blocked. See `docs/LICENSE_AUDIT.md`. |


## F-16 — ASR model identity (closeout finding)

The 80 ms and 160 ms ASR presets share one model.

* ONNX: `assets/onnx/fastu2pp_80ms.onnx` and `fastu2pp_160ms.onnx` are **byte-identical** —
  SHA-256 `fcbf858fc235caedede0625b53b1813aa7f872affdb8a3bba5ba542f74ab77a1`, 75,785,394 bytes,
  weights digest `2df3312a7d08ebc967dcd1d8414a2adfe48ec71970c240b890e486e96a14dc7a`,
  17,642,496 ONNX parameters, 830 nodes.
* Source JIT checkpoints: `fastu2pp_80ms.pt` (246,292,087 bytes) and `fastu2pp_160ms.pt`
  (246,275,643 bytes) differ in file bytes, but their state_dict contents are identical —
  718 tensors, 57,386,592 parameters, digest `14bfa9e05595a4a97ddc47b95d371c64bb4f322d61cf0f654ddc13db409bdc2f`.
* The two presets differ only in runtime arguments: ASR window/stride (11/8 vs 19/16), offset
  init/step (4/2 vs 8/4), and required cache (4 vs 8), as recorded by
  `check_upstream_contract.py`. The Rust crate encodes only window and required cache
  (`crates/exvc1-asr/src/lib.rs:32-34`: `80 => (11, 4)`, `160 => (19, 8)`); stride and offset
  init/step are not yet implemented on the Rust side.

Consequence: the preset difference is configuration, not weights. This is consistent with the
one-product, runtime-preset framing in `docs/REFERENCE_PROFILES.md`. The two files are still kept
separately because upstream ships both.

Evidence: `reports/onnx_signature_report.json` `pair_comparisons`; JIT digests recomputed during the
closeout audit.


## F-17 — DiT `cache_embed` missing keys are inert in the tested streaming path

Both streaming manifests record the DiT load as `missing_count: 2` — `cache_embed.weight` and
`cache_embed.bias` — with `unexpected_count: 0`.

These keys are not consumed on the tested path. `upstream/MeanVC2/runtime/run_rt.py` calls the DiT
with `cache=None`, and `upstream/MeanVC2/runtime/src/dit.py` reads `cache_embed` only inside the
`if cache is not None:` branch. `cache_embed` is therefore initialized but never applied, so the
missing keys cannot change the streaming output.

Scope: this holds **only** for the `run_rt.py` streaming path where `cache=None`. It says nothing
about the offline path, about a path that supplies a non-`None` `cache`, or about the exported
DiT cache ONNX graph (F-05). Do not generalize it.

Evidence: `reports/streaming_v1/*/run_*/fixture_manifest.json` `load_state_dict_reports`; upstream
source read during the closeout audit.
