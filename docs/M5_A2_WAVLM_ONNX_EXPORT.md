# M5-A2 WavLM-Large + ECAPA ONNX Export

Status: **PASS (M5-A2 only)**.

This milestone exports and validates the single-utterance WavLM-Large + ECAPA
speaker feature graph. It does not claim Rust integration, a complete speaker
inference pipeline, M5-A3/A4 parity, or waveform synthesis.

## Root cause

`ECAPA_TDNN.forward` in the pinned upstream `runtime/src/speaker.py` passes a
Python list of waveforms into the S3PRL `UpstreamExpert.forward`. That wrapper
calls `torch.nn.utils.rnn.pad_sequence` to turn the list into a padded batch,
which the legacy TorchScript ONNX exporter cannot lower (`aten::pad_sequence`).

The list is single-utterance bookkeeping only. It contains one `[1, L]`
waveform, and the padding mask built by the wrapper is all-false. The WavLM
mathematics (feature extractor, `post_extract_proj`, all 24 encoder layers with
relative-position attention/GRU gating, the 25 hidden representations, learned
aggregation, and ECAPA-TDNN) does not require list padding.

## Export strategy

`scripts/export_wavlm_onnx.py` wraps the *actual loaded upstream modules* and
bypasses only the S3PRL list-batching infrastructure:

1. Verify the manifest-pinned `wavlm_large_finetune.pth` and
   `wavlm_large_cfg.pt` sizes and SHA-256 hashes.
2. Load the upstream `ECAPA_TDNN` with `strict=False` and check the expected
   load report (`missing_keys=[]`, `unexpected_keys=["loss_calculator.projection.weight"]`)
   and all 35 config fields.
3. Run the single-utterance `[1, L]` path directly: waveform normalization,
   WavLM feature extractor, `layer_norm`, `post_extract_proj`, dropout-input,
   position conv residual, Transformer encoder layers, and final encoder
   `layer_norm`. Passing no padding mask is bitwise identical to the upstream
   all-false mask for one unpadded utterance.
4. Emit the 25 hidden representations in upstream hook order:
   `hidden_state_00..23` are each encoder layer input transposed by the
   pre-hook (`[1, T, 1024]`); `hidden_state_24` is the encoder output after the
   final `layer_norm`.
5. Emit the exact `_get_feat` aggregate expression
   (`softmax(feature_weight)` weighted sum, transpose to `[1, 1024, T]`, then
   `+ 1e-6`) as `wavlm_features` before InstanceNorm.
6. Run the upstream ECAPA `instance_norm`, `layer1..4`, concat, `conv` + ReLU,
   attentive statistics pooling, `bn`, and `linear`, emitting the raw
   `[1, 256]` embedding with no L2 normalization.

The export wrapper uses `F.layer_norm` for the PyTorch-equivalence path and the
mathematically equivalent mean / biased-variance / `rsqrt(var + 1e-5)` formula
for the ONNX path, because legacy tracing cannot keep `F.layer_norm(wav, wav.shape)`
dynamic in `L`. The wrapper using `F.layer_norm` was verified bitwise exact
against the unmodified upstream path for all 25 hidden states, `wavlm_features`,
and `speaker_embedding`.

Exporter choice: legacy TorchScript tracing (`dynamo=False`). `dynamo=True`
ignored `dynamic_axes` for the input, and `torch.export.export` specialized the
temporal length because upstream `MultiheadAttention.forward` asserts a constant
`tgt_len` value. The legacy exporter produced dynamic sample and frame axes.

The exporter refuses to overwrite an existing graph and removes only its own
partial output on failure. It writes a deterministic versioned file and a
hash/report sidecar under Git-ignored `reports/wavlm_onnx_v1/`.

## Graph contract

`assets/onnx/wavlm_ecapa_v1.onnx`

- Size: `1,296,383,814` bytes
- SHA-256: `806b1c568a08c6fe927572779c33f9381bb2d434350d96c21ed27b76a4055dcc`
- Producer: PyTorch 2.5.1, legacy exporter
- Opset: `ai.onnx` 17; IR version 8
- Operations: 5,716 nodes, 679 initializers, 0 functions, 0 custom-domain or
  unsupported ops
- External tensor data: **not used** (single protobuf file; no `.onnx.data`)
- `onnx.checker.check_model`: PASS
- Manifest entry: `assets/manifest.json` -> `wavlm_ecapa_v1_onnx`
  (`../onnx/wavlm_ecapa_v1.onnx`, size and SHA-256 verify)

Signatures:

| Name | Dtype | Shape | Dynamic axis |
| --- | --- | --- | --- |
| `wav` (input) | FLOAT | `[1, samples]` | axis 1 `samples` |
| `hidden_state_00..hidden_state_24` | FLOAT | `[1, frames, 1024]` | axis 1 `frames` |
| `wavlm_features` | FLOAT | `[1, 1024, frames]` | axis 2 `frames` |
| `speaker_embedding` | FLOAT | `[1, 256]` | none |

`wavlm_features` is consumed by the single `InstanceNormalization` node
(epsilon `1e-5`); `speaker_embedding` is produced by the final `Gemm` node.

## Validation method

`scripts/validate_wavlm_onnx.py` runs two separate child processes so the 1.3 GB
PyTorch checkpoint and the 1.3 GB ONNX graph are not held at the same time:

- **reference**: independently loads the pinned upstream `ECAPA_TDNN`, calls the
  unmodified upstream path `model(wav)` (including the list wrapper and
  `pad_sequence`), captures the 25 hidden states with passive hooks matching the
  upstream S3PRL hook order, computes the `_get_feat` aggregate expression, and
  saves reference tensors plus the exact input waveforms to a scratch work
  directory.
- **ort**: runs `onnx.checker`, manifest hash verification, structural/contract
  assertions, deterministic ORT `CPUExecutionProvider` session creation, and
  parity/repeatability at each waveform length. It writes the ignored
  `reports/wavlm_onnx_v1/validation_report.json`.

Deterministic non-zero synthetic waveforms (tone + noise, distinct seed per
length) were tested at lengths 8,000 / 16,000 / 24,000 samples, producing 24 /
49 / 74 frames.

## Results

Structural checks: PASS. Manifest verification: PASS. ONNX checker: PASS.
ORT session creation: PASS. Repeatability (two runs per length, all 27 outputs):
bitwise exact, max abs `0.0`. Available providers included
`CPUExecutionProvider`; the session used only `CPUExecutionProvider` with 4
intra-op and 1 inter-op threads.

Parity (PyTorch independent reference vs CPU ONNX Runtime; FP32; `atol=1e-4`,
`rtol=1e-4`) for the required contract outputs:

| Length | Frames | Output | Shape | Elements | Max abs | Mean abs | Relative error | Exact |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 8,000 | 24 | `wavlm_features` | `[1,1024,24]` | 24,576 | 2.899e-4 | 1.390e-5 | 2.221e-6 | no |
| 8,000 | 24 | `speaker_embedding` | `[1,256]` | 256 | 6.191e-6 | 1.461e-6 | 1.623e-5 | no |
| 8,000 | 24 | worst hidden (`hidden_state_23`) | `[1,24,1024]` | 24,576 | 5.493e-3 | 5.291e-4 | 8.244e-6 | no |
| 16,000 | 49 | `wavlm_features` | `[1,1024,49]` | 50,176 | 3.700e-4 | 1.414e-5 | 2.915e-6 | no |
| 16,000 | 49 | `speaker_embedding` | `[1,256]` | 256 | 4.984e-6 | 1.252e-6 | 1.263e-5 | no |
| 16,000 | 49 | worst hidden (`hidden_state_23`) | `[1,49,1024]` | 50,176 | 1.051e-2 | 3.933e-4 | 1.698e-5 | no |
| 24,000 | 74 | `wavlm_features` | `[1,1024,74]` | 75,776 | 3.471e-4 | 1.396e-5 | 2.757e-6 | no |
| 24,000 | 74 | `speaker_embedding` | `[1,256]` | 256 | 4.143e-6 | 1.121e-6 | 1.162e-5 | no |
| 24,000 | 74 | worst hidden (`hidden_state_23`) | `[1,74,1024]` | 75,776 | 1.043e-2 | 5.307e-4 | 1.648e-5 | no |

All 27 outputs at all three lengths pass the primary scale-aware gate
(`finite + shape match + max_abs <= atol + rtol * reference_abs_max`):
27/27 at each length. Relative error is `max_abs / reference_abs_max`.
The full per-output table with shape, element count, max abs, mean abs,
relative error, exact equality, repeatability, primary tolerance, and strict
elementwise allclose counts is in the ignored validation report JSON.

Strict elementwise `np.allclose(atol=1e-4, rtol=1e-4)` is recorded separately.
`speaker_embedding` passes strict elementwise at all lengths; `wavlm_features`
fails one element out of 50,176 at 16,000 (and passes at 8,000 and 24,000);
high-magnitude hidden states have near-zero elements outside strict `atol` even
though their peak-relative error is at most `1.7e-5`.

Why: the fine-tuned WavLM is extremely sensitive to sub-ulp waveform
normalization rounding. In the independent reference probe, a mathematically
equivalent PyTorch manual normalization differed from `F.layer_norm` by at most
`3.9e-9` in the normalized waveform but amplified to `3.92e-3` at
`hidden_state_23`, `4.58e-5` at `wavlm_features`, and `1.55e-6` at
`speaker_embedding`. ONNX Runtime reduction/op ordering introduces similar
sub-ulp differences at longer lengths. Hidden-state ordering, shapes, and
finiteness are exact, and the contract outputs remain within peak-relative
tolerance. This is a documented limitation of cross-framework FP32 parity for
this checkpoint, not a semantic change to WavLM or ECAPA.

## Tests

`tests/reference/test_wavlm_onnx_export.py` (8 focused tests, run directly
because pytest is not installed in the project venv) covers:

- manifest asset verification (verified, missing, size tamper, same-size SHA-256
  tamper);
- checkpoint/config consistency and expected load report;
- ONNX signature/dynamic-axis contract assertions and rejection of violations;
- fake-model export with dynamic lengths, required outputs, parity, repeatability,
  and no-overwrite guard;
- tensor comparison metrics and scale-aware/strict verdicts;
- manifest ONNX entry hash/size/missing/tamper verification;
- repository manifest pin for `wavlm_ecapa_v1_onnx`.

All 8 pass. Model-backed WavLM-Large parity evidence is the separate validation
report above, not the synthetic-model unit test.

## Reproduction

```powershell
.venv\Scripts\python.exe scripts\export_wavlm_onnx.py --threads 4
.venv\Scripts\python.exe scripts\validate_wavlm_onnx.py --stage reference --threads 4
.venv\Scripts\python.exe scripts\validate_wavlm_onnx.py --stage ort --threads 4 --require-manifest
.venv\Scripts\python.exe tests\reference\test_wavlm_onnx_export.py
```

The exporter fails if `assets/onnx/wavlm_ecapa_v1.onnx` already exists; remove
or version-bump deliberately rather than overwriting a validated graph.

## Limitations

- M5-A2 validates export and single-utterance PyTorch-vs-ONNX parity only.
- Synthetic deterministic waveforms only; no real speech dataset parity claim.
- CPU execution only; no CUDA/TensorRT provider parity claim.
- No L2 normalization of `speaker_embedding`; the raw `[1,256]` output is the
  contract.
- Large validation and export reports stay under Git-ignored
  `reports/wavlm_onnx_v1/`; the ONNX artifact stays under the ignored
  `assets/onnx/` directory and is pinned by manifest size/SHA-256.
- Upstream `upstream/MeanVC2` was not modified; existing ONNX assets and ECAPA
  behavior were not changed.
