# Reference fixtures

Generated golden fixtures for the **`streaming_v1`** profile (primary parity target; see
`docs/REFERENCE_PROFILES.md`).

## Canonical location

The goldens live in the report tree, **not** in this directory:

```
reports/streaming_v1/<preset>/<run>/      preset = 40ms | 120ms, run = run_a | run_b | run_c
    fixture_manifest.json     profile, settings, environment, asset verification,
                              load_state_dict reports, self-checks, SHA-256 of every file
    noise.npy                 supplied noise [N, L, 80] float32 (Rust tests consume this)
    spk_embedding.npy, gtm/   speaker embedding and precomputed GTM K/V
    fbank/ asr/ bn_up/ dit/ mel/ vocoder/ wav_chunks/   per-stage intermediates
    output.wav
```

`reports/` is not version-controlled and is not part of a Git repository (the project root has no
`.git`). Retention and tracking of these files is an open decision; see `docs/R0_CLOSEOUT.md`.
Do not move them until that decision is made.

`reports/streaming_v1_post_wavlm/` is a duplicate of the same runs generated after the WavLM config
promotion. Every file hash is identical. It is duplicate evidence, not an independent numerical
validation — the runs use a synthetic speaker embedding, so the WavLM path is bypassed.

## Status

**Generated and reproducible.** Both presets have `run_a`, `run_b`, and `run_c`; `run_a` vs `run_b`
and `run_a` vs `run_c` are byte-identical under `scripts/reference/check_reproducibility.py`.
Regeneration procedure: `docs/R0_RUNBOOK.md`, step 3.

Rules:

* Contains synthetic-derived data only. No real-speech recordings, and nothing derived from a real
  person's voice, until `docs/REAL_SPEECH_DATA_POLICY.md` is satisfied.
* Never overwrite a run directory. A new procedure gets a new profile version.
* Do not mix with `benchmarks/` (historical profile `offline_unseeded_v0`).
* The 4000-frame cache/offset reset is **not** exercised by these runs: the 2 s input reaches a
  maximum offset of 204 (40 ms) / 180 (120 ms).
