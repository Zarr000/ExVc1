# M5 Workstream A — Gate A1 speaker instrumentation

Status: **IMPLEMENTED AND VALIDATED - model-backed CPU trace 2026-12-13, CUDA trace 2026-12-14**

Reference target: `upstream/MeanVC2/runtime/run_rt.py` at MeanVC2 commit
`13acf84c1bf135ea5edad9c245b345289b06b33e`, specifically its `VCRunner.__init__`
speaker path and `runtime/src/speaker.py` implementation.

## What was added

- `scripts/reference/instrument_streaming_speaker_a1.py` passively hooks the
  existing upstream `ECAPA_TDNN` model. It calls the upstream
  `init_speaker_model()` and `extract_embedding()` functions; it does not copy,
  rewrite, replace, or export the network.
- `tests/reference/test_speaker_a1_instrumentation.py` verifies the exact
  feature-weight aggregation expression on synthetic tensors. These are helper
  tests, not model-parity tests.
- The script checks both model assets against `assets/manifest.json` before
  importing the model stack, records the checkpoint `load_state_dict` report,
  captures tensors as `.npy`, hashes every output, and repeats inference to
  check bitwise reproducibility.

No upstream, Rust, DiT, Vocos, runtime, or model asset files are changed.

## Reference path and representation ordering

`runtime/run_rt.py` loads the target/reference WAV through
`runtime/src/speaker.py:extract_embedding()`. That function reads audio with
SoundFile, averages channels if stereo, converts to float32, and resamples to
16 kHz with `torchaudio.transforms.Resample` only when the input sample rate is
not already 16 kHz. The model receives `[1, samples]`.

The streaming speaker module builds WavLM-Large from `wavlm_large_cfg.pt` and
loads the fine-tuned `wavlm_large_finetune.pth` state dict with
`strict=False`. The expected compatibility report for the manifest-pinned
checkpoint is zero missing keys and one unused training-only key:
`loss_calculator.projection.weight`.

The `hidden_states` hook list is built from 24 transformer-layer hooks plus one
final encoder-output hook. For each transformer layer, the hook records the
*input* to that layer (`input[0].transpose(0, 1)`), not that layer's output. The
25th item records the final encoder output (`output[0]`). All representations
are expected to have `[B,T,1024]` layout so upstream can stack and weight them.

The trace captures these representations from a forward hook on
`model.feature_extract.model.encoder`, not on the expert itself: S3PRL builds the
feature mapping in `UpstreamBase.__call__` only after every forward hook has
already fired, and `UpstreamExpert.forward` returns `None`. See "Validation
results" below for the root cause and the implemented fix.

Upstream aggregation is reproduced in the exact operation order:

1. `stack(hidden_states, dim=0)` → `[25,B,T,1024]`.
2. `softmax(feature_weight, dim=-1)` → `[25]`.
3. Broadcast weights and sum over the 25 representations → `[B,T,1024]`.
4. Transpose to `[B,1024,T]` and add `1e-6`.
5. Apply `InstanceNorm1d(1024)`.
6. ECAPA TDNN → SE-Res2 blocks → attentive statistics pooling → batch norm → linear projection.

The instrumentation recomputes step 1–4 using the captured WavLM tensors and
checks that the result is bitwise identical to the actual input observed at the
`InstanceNorm1d` pre-hook. It also captures the InstanceNorm output and ECAPA
stage outputs.

**The final speaker embedding is the raw `[1,256]` linear output. No L2
normalization is applied.** The upstream function docstring says otherwise,
but the executable function returns `emb` directly and includes an explicit
comment that normalization is intentionally absent. A1 follows executable
behavior.

## Existing export probes and config evidence

The existing `scripts/export_speaker_probe.py` exports the combined waveform to
speaker-embedding model using a one-second zero waveform, then compares that
single PyTorch result with ONNX Runtime. It is not an intermediate-tensor trace
and does not establish parity on the target-reference fixture.

The existing `scripts/export_ecapa_probe.py` wraps only the ECAPA portion and
feeds it random Gaussian `[1,1024,100]` feature tensors. Its ONNX comparison can
check the exported ECAPA graph against the same PyTorch wrapper input, but it
does not validate the WavLM waveform path or learned hidden-state aggregation.
A1 does not use either export as its source of truth; it traces the upstream
PyTorch streaming path directly. The previous M5 plan records the combined
export's `aten::pad_sequence` issue, which remains an export limitation rather
than a blocker to Python instrumentation.

There are two config reports in the source ZIP. The earlier
`reports/wavlm_cfg_report.json` describes a pre-promotion reconstructed config
that differs from the original WavLM config. The later
`reports/wavlm_cfg_report_postpromotion.json` records the promoted config as an
exact field match to the original embedded config, with the manifest SHA-256
`b17f783ca70a14f4aecc1aaefe4280bb63362edcd42a891f47d6a99619253ab7`. The
active `assets/manifest.json` agrees with the post-promotion report. Both the config and the fine-tuned checkpoint are now present under
`assets/upstream-models/` and pass preflight SHA-256 verification against the
active manifest; report metadata is not substituted for the files.

## Why this uses the runtime speaker module

The streaming runner imports `runtime/src/speaker.py` and calls its
`init_speaker_model()` and `extract_embedding()` functions while constructing
`VCRunner`. That is the A1 reference route. The separate evaluation path in
`src/eval/verification.py` constructs the training/preprocessing implementation
from `preprocess/models/ecapa_tdnn.py` and uses its own `get_emb()` wrapper;
it is not the streaming runner's model-construction path. A1 therefore imports
only the runtime module and does not mix the evaluation implementation into the
streaming trace.

## Expected shapes

The default `tests/fixtures/authorized_synthetic_reference.wav` is mono,
16,000 Hz, 32,000 samples (2 seconds). With the pinned WavLM-Large convolution
front end, the expected hidden-state frame count is 99. The time dimension is
kept dynamic in the output manifest because different input durations produce
different frame counts.

| Captured tensor | Expected shape for the default 2 s fixture |
|---|---:|
| Post-read/downmix/resample waveform | `[1,32000]` |
| Each WavLM representation | `[1,99,1024]` |
| Learned feature-weight logits | `[25]` |
| Softmax weights | `[25]` |
| Weighted aggregation before transpose | `[1,99,1024]` |
| InstanceNorm input (after transpose and `+1e-6`) | `[1,1024,99]` |
| InstanceNorm output | `[1,1024,99]` |
| ECAPA layer1–layer4 | `[1,512,99]` each |
| Concatenated layer2/3/4 before conv | `[1,1536,99]` |
| Conv output / post-ReLU tensor | `[1,1536,99]` |
| Attentive statistics pooling | `[1,3072]` |
| BatchNorm output | `[1,3072]` |
| Raw ECAPA embedding | `[1,256]` |

## Running A1

From the repository root:

```powershell
.venv/Scripts/python.exe scripts/reference/instrument_streaming_speaker_a1.py --preflight-only
.venv/Scripts/python.exe scripts/reference/instrument_streaming_speaker_a1.py `
  --reference-wav tests/fixtures/authorized_synthetic_reference.wav `
  --output reports/speaker_a1/run_a1_001
```

Every Python command must use the project venv interpreter. The bare
`python` on PATH is a different installation (Python 3.14.7) holding none of the
project packages, so it reports every dependency as missing. The full run
refuses to overwrite an existing output directory. It defaults to
CPU, one Torch thread, seeded Python/NumPy/Torch RNGs, cuDNN disabled (matching
the streaming runner), and deterministic Torch algorithms enabled. It executes
at least two identical forward passes and requires bitwise identity for every
captured tensor. A failed trace or reproducibility check exits nonzero.

A successful run writes:

- `fixture_manifest.json` with input/source/model hashes, load compatibility,
  settings, environment, tensor shapes, L2 norm as a diagnostic only, and
  reproducibility results;
- `input/waveform_post_downmix_resample.npy`;
- 25 individual arrays under `wavlm/`, including weight logits, softmax and
  weighted aggregation;
- ECAPA intermediate arrays under `ecapa/`, including raw embedding and the
  direct `extract_embedding()` return.

Bitwise reproducibility between two Python passes is **not** Rust/Python parity.
The script does not invoke DiT, Vocos, or the conversion pipeline.

## Required local assets and dependencies

`assets/manifest.json` pins the two required speaker assets. Both are now
present under `assets/upstream-models/` and pass preflight SHA-256
verification:

| File | Required size | Required SHA-256 |
|---|---:|---|
| `wavlm_large_cfg.pt` | 1,908 bytes | `b17f783ca70a14f4aecc1aaefe4280bb63362edcd42a891f47d6a99619253ab7` |
| `wavlm_large_finetune.pth` | 1,301,926,579 bytes | `51f07e3b94d9e0262a6a675ef5a087be3dd09e8c62e9d886827f44f82fe7f94b` |

Required Python packages for this path: `torch==2.5.1`,
`torchaudio==2.5.1`, `numpy>=1.26,<2.1`, `soundfile>=0.12`, `s3prl>=0.4`,
`fairseq>=0.12`, and `omegaconf>=2.3`, as declared in the upstream
`requirements.txt`. Preflight records versions and blocks model execution when
these declared constraints are missing or mismatched; it does not install or
upgrade dependencies.

The separate Microsoft `WavLM-Large.pt` base checkpoint (about 1.26 GB) is not
needed for the streaming speaker path when the matching small config is
provided. The ECAPA-only ONNX graph is not used for A1.

## Validation results

### Interpreter root cause of the earlier "all dependencies missing" report

The first preflight used the bare `python` on PATH (example path:
`C:\Users\<user>\AppData\Local\Programs\Python\Python314\python.exe`,
Python 3.14.7), which has none of the project packages, so every
`importlib.util.find_spec` probe returned `None`. Nothing was broken; the wrong
interpreter was invoked. The project venv interpreter
`.venv\Scripts\python.exe` (Python 3.11.18) holds the full declared stack and
preflight reports `status: ok`:

| Package | Installed | Constraint |
|---|---|---|
| torch | 2.5.1+cu121 | ==2.5.1 |
| torchaudio | 2.5.1+cu121 | ==2.5.1 |
| numpy | 2.0.2 | >=1.26,<2.1 |
| soundfile | 0.14.0 | >=0.12 |
| s3prl | 0.4.18 | >=0.4 |
| fairseq | 0.12.2 | >=0.12 |
| omegaconf | 2.4.0 | >=2.3 |

Both speaker assets are present and pass preflight SHA-256 verification:
`wavlm_large_cfg.pt` (1,908 B, `b17f783c...`) and `wavlm_large_finetune.pth`
(1,301,926,579 B, `51f07e3b...`). The separate Microsoft `WavLM-Large.pt` base
checkpoint is not required when the matching config is supplied.

### Hook-placement fix

S3PRL 0.4.18 assembles the feature mapping in `UpstreamBase.__call__`
(`.venv/Lib/site-packages/s3prl/upstream/interfaces.py`) only after
`nn.Module.__call__` has already fired every forward hook, and
`UpstreamExpert.forward` has no `return` statement, so it returns `None` by
design. A forward hook on the expert itself can never observe the mapping; the
original instrumentation asserted `isinstance(output, dict)` there and always
raised `UpstreamExpert output is not a mapping`.

The capture hook now attaches to `model.feature_extract.model.encoder`, the
outermost module inside that forward. When the encoder hook runs, all 25 S3PRL
handlers (24 transformer-layer inputs plus the encoder output) have already
appended to the expert's `_hook_hiddens` buffer in registration order, exactly
the order `UpstreamBase` later zips into `result["hidden_states"]`. The hook
snapshots that buffer, verifies `len(entries) == model.feat_num`, and stores a
mapping carrying `hidden_states`, `_hidden_states_info`, and
`last_hidden_state` so `finalize()` consumes the same structure the upstream
path indexes. Every strict assertion is preserved: 25 representations,
`[1,T,1024]` each, bitwise aggregation match against the actual `InstanceNorm1d`
input, raw `[1,256]` output, no L2 normalization.

`tests/reference/test_speaker_a1_instrumentation.py` was updated so
`_FakeFeatureExtract` mirrors the real contract (forward returns `None`; the
mapping is built in `__call__` after the hooks fire; an ordered `_hook_hiddens`
buffer; nested `model.encoder` with 24 Identity layers). The passive-trace test
now exercises the same capture path as the live model.

### Instrumentation tests

pytest is not installed in the venv (`-m pytest` exits `No module named
pytest`); no dependency was added. The four test functions are plain asserts
and were run with the same venv interpreter through a stdlib runner that
supplies `tempfile` directories for the `tmp_path` argument: 4 passed, 0 failed.

### Model-backed CPU run (2026-12-13)

`reports/speaker_a1/run_20261213T131856Z`, exit code 0, 44 trace files:

- Checkpoint load: `missing_keys == []`,
  `unexpected_keys == ["loss_calculator.projection.weight"]`, `strict=False`.
- 25 WavLM representations, each `[1, 99, 1024]`.
- Recomputed aggregation bitwise-identical to the actual `InstanceNorm1d` input
  (`aggregation_max_abs_difference == 0.0`); softmax weights sum to 1.0.
- Raw ECAPA embedding `[1, 256]`, L2 norm 2.754011418451272 (not 1.0, confirming
  no normalization); `extract_embedding()` returns the linear-layer output.
- Two seeded forward passes bitwise identical for every captured tensor.
- Determinism: 1 Torch thread, cuDNN disabled, deterministic algorithms on,
  seed 20261213 (matching the streaming runner).

### Model-backed CUDA run (2026-12-14)

`reports/speaker_a1/run_cuda_20261214`, exit code 0, 44 trace files: same
structural results, 25x `[1,99,1024]`, bitwise-exact aggregation, raw `[1,256]`
embedding with L2 norm 2.753996539339513, repeat-bitwise-identical, no
normalization. The CUDA embedding differs from the CPU embedding at roughly the
1e-5 relative level, expected device floating-point behavior and not a parity
signal. The two runs are reported independently; neither invalidates the other.

### Repository hygiene

The read-only investigation probe created untracked bytecode at
`upstream/MeanVC2/runtime/src/__pycache__`; it was removed with a targeted
delete (no `git clean`/`git reset`). The submodule pointer remains
`13acf84c1bf135ea5edad9c245b345289b06b33e` and no tracked upstream file
changed. Run artifacts live under `reports/`, which is not version-controlled.

### What is not claimed

These runs validate the upstream Python speaker path only. No Rust/Python
numerical parity is claimed; DiT, Vocos, and the conversion pipeline are not
invoked. The synthetic reference WAV
(`tests/fixtures/authorized_synthetic_reference.wav`, SHA-256 `b6f4eff4...`) is
not a real person's voice.
