# R0 Runbook (machine that holds the weights and ONNX graphs)

R0 tooling was written and unit-tested on a source-only archive. The steps below produce the
evidence that archive cannot: real ONNX signatures, the WavLM config comparison, reproducible
`streaming_v1` goldens, and a Vocos float-comparison path. Run them from the repository root.
Paste each command's full output back for review. Do not edit upstream or Rust sources.

> **Status (closeout):** steps 1–3 have been run on the development PC; step 4 remains partial. See
> `docs/R0_CLOSEOUT.md` for the recorded results. This runbook is kept as the regeneration
> procedure, not as a pending checklist.

Conventions: commands use the repo's PowerShell style (`.venv\Scripts\python.exe`). Reports go to
`reports\` (create it; it is not part of the source handoff).

## Step 0 - integrity (no weights needed)

```powershell
.venv\Scripts\python.exe scripts\reference\build_fixture_manifest.py --verify
.venv\Scripts\python.exe scripts\reference\check_upstream_contract.py
.venv\Scripts\python.exe -m unittest discover -s scripts\reference\tests -v
```

Expected: `registry matches disk`; `CONTRACT: OK`; all tests OK (ONNX tests are skipped unless
`onnx` is installed: `pip install onnx onnxruntime`).

## Step 1 - inspect the real ONNX graphs (resolves F-04)

```powershell
.venv\Scripts\python.exe scripts\reference\inspect_onnx.py --out reports\onnx_signature_report.json
```

Read: the actual input/output names and shapes of every graph; whether `fastu2pp_80ms.onnx` and
`fastu2pp_160ms.onnx` are byte-identical and whether their `weights_digest` is the same; every
`[MISMATCH]` line in the Rust-contract section; the `assets/manifest.json` cross-check.
Exit status 1 means at least one Rust/ONNX name mismatch. Decide graph validity from this report,
not from the export scripts.

## Step 2 - WavLM configuration (resolves F-03 / C-1)

Obtain the original WavLM-Large checkpoint (`WavLM-Large.pt`). Record where it came from, its
SHA-256 and its licence terms in `docs/ACQUISITION_MANIFEST.md` before relying on it. Then:

```powershell
.venv\Scripts\python.exe scripts\reference\inspect_wavlm_config.py `
    --original-checkpoint <path>\WavLM-Large.pt --build-model `
    --ab-wav tests\fixtures\authorized_synthetic_reference.wav `
    --scratch-dir reports\wavlm_cfg_scratch --out reports\wavlm_cfg_report.json
```

`torch.load` is called with `weights_only=True`; add `--allow-unsafe-pickle` only if that fails
and you trust the file. The final `VERDICT` is one of `UNVERIFIED`, `CONFIG_MATCHES_ORIGINAL`,
`CONFIG_DIFFERS_FROM_ORIGINAL`. Read the weight-derived conv-extractor pattern and the
`strict=False` key counts for both variants. The A/B cosine (synthetic sine input) shows sensitivity
only. If the verdict is "differs", do not change anything yet; report it.

## Step 3 - streaming_v1 goldens (resolves F-01, F-09)

Requires the upstream runtime dependencies (`torch`, `torchaudio`, `soundfile`, `numpy`, `einops`,
`x-transformers`; `s3prl` only for `--target-wav`). Smoke fixtures use the synthetic input and a
synthetic speaker embedding (no real voice). For each preset (`40ms`, `120ms`):

```powershell
$P = "40ms"   # then repeat everything below with "120ms"
$COMMON = @("--preset", $P, "--input", "tests\fixtures\synthetic_source.wav", "--spk-synthetic-seed", "1", "--seed", "42")
$OUT = "reports\streaming_v1\$P"   # canonical location; do not move without a tracking decision
.venv\Scripts\python.exe scripts\reference\run_streaming_reference.py @COMMON --out-dir "$OUT\run_a"
.venv\Scripts\python.exe scripts\reference\run_streaming_reference.py @COMMON --out-dir "$OUT\run_b"
.venv\Scripts\python.exe scripts\reference\check_reproducibility.py "$OUT\run_a" "$OUT\run_b"
# replay test: the saved noise must reproduce the run exactly
.venv\Scripts\python.exe scripts\reference\run_streaming_reference.py @COMMON --noise-file "$OUT\run_a\noise.npy" --out-dir "$OUT\run_c"
.venv\Scripts\python.exe scripts\reference\check_reproducibility.py "$OUT\run_a" "$OUT\run_c"
```

The run_a vs run_c comparison reports a difference in the `noise` setting (generated vs replayed);
the fixture files themselves must still be byte-identical.

Read in each run's console output and `fixture_manifest.json`:

* `load_state_dict[...]: missing=0 unexpected=0` for every checkpoint loaded; anything else is a
  silent-mismatch finding. (Upstream's own `cache_embed` is absent from `src/infer` but present in
  `runtime/src`; report exactly what you see rather than assuming.)
* `self_checks`: `fbank_grid_max_abs_diff_over_common_frames` (streaming vs whole-utterance fbank
  grid), output sample count vs input, finite output, `offsets_seen_min_max`,
  `max_kv_in_frames_seen` (the bounded-cache window), and `upstream.unchanged: true`.
* The input is 2 s, so the 4000-frame reset is **not** exercised. A long-input run (>= 41 s of
  synthetic signal) is needed for that and is not part of R0.

## Step 4 - Vocos float32 comparison (resolves C-2; partial in R0)

Rust `vocos-probe` writes `benchmarks\vocos_rust.wav`. Do not run it in the repository. Use a
scratch copy so the preserved benchmark artifact stays untouched:

```powershell
robocopy . ..\ExVc1-scratch /E /XD target .venv .git
cd ..\ExVc1-scratch
cargo run --release -p exvc1 -- vocos-probe
cargo run --release -p exvc1 -- istft-probe
```

Record both printed lines. `vocos-probe` prints the **float32** Rust-vs-Python error but with six
decimals; a printed `0.000001` means roughly 1e-6 within rounding of the print, and `0.000000`
means below about 5e-7. That is a coarse float bound and nothing more. A full-precision comparison
needs a raw float32 dump of the Rust output, which cannot be produced without a Rust change; once
one exists:

```powershell
.venv\Scripts\python.exe scripts\reference\compare_float32.py benchmarks\vocos_python.bin <rust_output_f32.bin> --json reports\vocos_float_compare.json
```

## Step 5 - register results

```powershell
.venv\Scripts\python.exe scripts\reference\build_fixture_manifest.py --verify   # must still say: registry matches disk
```

Each streaming run is self-describing through its own `fixture_manifest.json`. The goldens live at
`reports\streaming_v1\`; they are not currently version-controlled and must not be moved until
tracking is decided. They contain synthetic-derived data only.

## R0 sign-off criteria (for the reviewer)

1. `inspect_onnx.py` report received; graph signatures and the 80/160 ms identity question resolved
   from the actual graphs. — **Met:** `reports/onnx_signature_report.json`, zero contract mismatches;
   the two ASR graphs are byte-identical.
2. WavLM verdict received with the original checkpoint, or the concern explicitly kept UNVERIFIED.
   — **Met:** `CONFIG_MATCHES_ORIGINAL`; 0 missing, 1 training-only unexpected key.
3. For both presets: run_a and run_b byte-identical, run_c (noise replay) byte-identical, no
   `load_state_dict` key mismatches or each one explained, `upstream.unchanged: true`.
   — **Met:** all eight comparisons byte-identical; `upstream.unchanged: true`. The DiT
   `cache_embed` missing keys are explained in `docs/R0_FINDINGS.md` (F-17): inert on the
   `cache=None` streaming path.
4. Vocos: coarse float bound recorded, and an explicit decision on how to obtain a full-precision
   float32 comparison. — **Partial.** Coarse bound recorded (`0.000005` at six decimals). No
   full-precision artifact exists, and no precise figure may be quoted. Decision still open.
5. Real-speech evaluation remains PENDING until a dataset satisfies
   `docs/REAL_SPEECH_DATA_POLICY.md`. — **Still PENDING.**

Formal closure also needs the Git/tracking decision and a reviewable commit trail; see
`docs/R0_CLOSEOUT.md`.
