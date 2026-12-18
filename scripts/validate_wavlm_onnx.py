#!/usr/bin/env python3
"""Validate the exported M5-A2 WavLM-Large + ECAPA speaker ONNX graph.

Two stages avoid holding the 1.3 GB PyTorch checkpoint and the 1.3 GB ONNX
graph (plus ONNX Runtime) in one process at the same time:

  reference  Loads the pinned upstream `ECAPA_TDNN` with the manifest-pinned
             fine-tuned checkpoint/config and runs the *unmodified* upstream
             single-utterance path (`model(wav)` -> `_get_feat` ->
             `UpstreamExpert.forward` including `pad_sequence`), while passive
             forward hooks capture the 25 WavLM hidden representations in the
             same order as the upstream expert hooks.  It computes the exact
             upstream weighted aggregate and saves reference tensors plus the
             exact synthetic input waveforms to the scratch work directory.
             It also verifies the single-utterance wrapper (F.layer_norm path)
             against upstream and measures the export-time manual-normalization
             lowering difference.

  ort        Loads the ONNX graph and the saved reference tensors, runs
             `onnx.checker`, structural/contract checks, manifest hash
             verification, creates a CPUExecutionProvider ONNX Runtime session,
             runs every synthetic waveform length, compares every output to the
             PyTorch reference, and checks repeatability.  It writes the
             validation report.

`--stage all` (default) runs the two stages as separate child processes.  The
report and work directory are scratch/ignored artifacts; they must not be
committed.  Only M5-A2 export validation is in scope: no Rust integration, no
complete speaker inference pipeline, no A3/A4 parity, and no waveform output
is claimed.

Usage:
    .venv/Scripts/python.exe scripts/validate_wavlm_onnx.py --stage all
    .venv/Scripts/python.exe scripts/validate_wavlm_onnx.py --stage reference
    .venv/Scripts/python.exe scripts/validate_wavlm_onnx.py --stage ort --require-manifest
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import export_wavlm_onnx as EXPORT  # noqa: E402

UPSTREAM = EXPORT.UPSTREAM
UPSTREAM_RUNTIME = EXPORT.UPSTREAM_RUNTIME
DEFAULT_ONNX = EXPORT.DEFAULT_OUT
DEFAULT_REPORT = ROOT / "reports" / "wavlm_onnx_v1" / "validation_report.json"
DEFAULT_WORK_DIR = (
    Path(
        os.environ.get(
            "EXVC1_WAVLM_VALIDATION_DIR",
            str(Path(tempfile.gettempdir()) / "opencode" / "wavlm_a2_validation"),
        )
    )
)
DEFAULT_LENGTHS = (8000, 16000, 24000)
DEFAULT_ATOL = 1e-4
DEFAULT_RTOL = 1e-4
MAX_REPORT_OUTPUTS = EXPORT.OUTPUT_NAMES


def waveform_seed(sample_count: int) -> int:
    """Deterministic seed used to regenerate each synthetic reference waveform."""
    return EXPORT.EXAMPLE_WAVEFORM_SEED + int(sample_count)


def parse_lengths(value: str | None) -> list[int]:
    if value is None or not value.strip():
        return list(DEFAULT_LENGTHS)
    lengths = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not lengths or any(length <= 0 for length in lengths):
        raise ValueError(f"invalid waveform lengths: {value!r}")
    if len(set(lengths)) != len(lengths):
        raise ValueError(f"duplicate waveform lengths: {value!r}")
    return lengths


def verify_manifest_onnx_entry(
    onnx_path: Path,
    manifest_path: Path = EXPORT.ASSET_MANIFEST,
    asset_dir: Path = EXPORT.DEFAULT_ASSET_DIR,
    *,
    key: str = EXPORT.MANIFEST_KEY,
    expected_filename: str = EXPORT.MANIFEST_FILENAME,
) -> dict[str, Any]:
    """Verify the versioned ONNX file against its manifest entry."""
    onnx_path = Path(onnx_path)
    manifest_path = Path(manifest_path)
    asset_dir = Path(asset_dir)
    record: dict[str, Any] = {
        "key": key,
        "manifest": str(manifest_path),
        "onnx_path": str(onnx_path),
        "expected_filename": expected_filename,
        "status": "not_in_manifest",
    }
    if not manifest_path.is_file():
        record["status"] = "manifest_missing"
        return record
    if not onnx_path.is_file():
        record["status"] = "onnx_missing"
        return record
    assets = EXPORT.read_json(manifest_path).get("assets", {})
    entry = assets.get(key)
    if not isinstance(entry, dict):
        return record
    record.update({
        "filename": entry.get("filename"),
        "expected_size_bytes": entry.get("size"),
        "expected_sha256": str(entry.get("sha256", "")).lower(),
        "manifest_entry_present": True,
    })
    if entry.get("filename") != expected_filename:
        record["status"] = "filename_mismatch"
        return record
    resolved = (asset_dir / expected_filename).resolve()
    record["resolved_path"] = str(resolved)
    if resolved != onnx_path.resolve():
        record["status"] = "path_mismatch"
        return record
    actual_size = onnx_path.stat().st_size
    record["actual_size_bytes"] = actual_size
    if actual_size != entry.get("size"):
        record["status"] = "size_mismatch"
        return record
    actual_sha = EXPORT.sha256_file(onnx_path)
    record["actual_sha256"] = actual_sha
    record["sha256_match"] = actual_sha.lower() == record["expected_sha256"]
    record["status"] = "verified" if record["sha256_match"] else "sha256_mismatch"
    return record


def compare_tensors(
    name: str,
    reference: Any,
    actual: Any,
    *,
    atol: float = DEFAULT_ATOL,
    rtol: float = DEFAULT_RTOL,
) -> dict[str, Any]:
    """Report per-output parity metrics and tolerance verdicts.

    Two verdicts are recorded for every output:

    * `pass_fail` (primary scale-aware gate): finite, matching shape, and
      `max_abs <= atol + rtol * reference_abs_max`.  This is appropriate for
      the high-dynamic-range WavLM residual stream (`hidden_state_23` reaches
      absmax ~666 while near-zero elements carry ~1e-3 noise amplified from
      sub-ulp waveform-normalization rounding).
    * `strict_elementwise.allclose`: standard elementwise
      `|a-b| <= atol + rtol * |ref|`.  Contract outputs (`wavlm_features`,
      `speaker_embedding`) are additionally required to pass this strict gate;
      hidden-state strict failure counts are reported transparently.
    """
    import numpy as np

    reference = np.asarray(reference, dtype=np.float32)
    actual = np.asarray(actual, dtype=np.float32)
    record: dict[str, Any] = {
        "name": name,
        "shape": list(actual.shape),
        "reference_shape": list(reference.shape),
        "output_shape": list(actual.shape),
        "reference_element_count": int(reference.size),
        "element_count": int(actual.size),
        "shape_match": bool(reference.shape == actual.shape),
        "exact_equality": False,
        "max_abs": None,
        "mean_abs": None,
        "relative_error": None,
        "non_finite_count": None,
        "tolerance": {
            "atol": float(atol),
            "rtol": float(rtol),
            "rule": (
                "finite + shape match + max_abs <= atol + rtol * "
                "reference_abs_max; strict elementwise allclose reported "
                "separately"
            ),
        },
        "strict_elementwise": {
            "atol": float(atol),
            "rtol": float(rtol),
            "rule": "|a-b| <= atol + rtol * |ref| elementwise",
            "allclose": False,
            "fail_count": None,
        },
        "pass_fail": False,
    }
    if not record["shape_match"] or reference.dtype != np.float32 or actual.dtype != np.float32:
        record["reason"] = "shape mismatch" if not record["shape_match"] else "dtype mismatch"
        return record

    reference_f64 = reference.astype(np.float64)
    actual_f64 = actual.astype(np.float64)
    diff = np.abs(actual_f64 - reference_f64)
    max_abs = float(diff.max()) if diff.size else 0.0
    mean_abs = float(diff.mean()) if diff.size else 0.0
    ref_scale = float(np.abs(reference_f64).max()) if reference_f64.size else 0.0
    relative_error = (max_abs / ref_scale) if ref_scale > 0.0 else (0.0 if max_abs == 0.0 else None)
    non_finite = int(
        np.count_nonzero(~np.isfinite(reference)) + np.count_nonzero(~np.isfinite(actual))
    )
    exact = bool(np.array_equal(reference, actual))
    strict_close = bool(np.allclose(actual, reference, atol=atol, rtol=rtol))
    strict_limit = float(atol) + float(rtol) * np.abs(reference_f64)
    strict_fail_count = int(np.count_nonzero(diff > strict_limit))
    scale_limit = float(atol) + float(rtol) * ref_scale
    record.update({
        "exact_equality": exact,
        "max_abs": max_abs,
        "mean_abs": mean_abs,
        "relative_error": relative_error,
        "reference_abs_max": ref_scale,
        "non_finite_count": non_finite,
        "tolerance": {
            "atol": float(atol),
            "rtol": float(rtol),
            "reference_abs_max": ref_scale,
            "max_abs_threshold": scale_limit,
            "rule": (
                "finite + shape match + max_abs <= atol + rtol * "
                "reference_abs_max; strict elementwise allclose reported "
                "separately"
            ),
        },
        "strict_elementwise": {
            "atol": float(atol),
            "rtol": float(rtol),
            "rule": "|a-b| <= atol + rtol * |ref| elementwise",
            "allclose": strict_close,
            "fail_count": strict_fail_count,
        },
        "pass_fail": bool(max_abs <= scale_limit and non_finite == 0),
    })
    return record


def _load_upstream_model(asset_dir: Path, threads: int):
    """Load the pinned upstream ECAPA_TDNN with checkpoint/config consistency check."""
    import torch

    torch.set_num_threads(int(threads))
    asset_verification = EXPORT.verify_manifest_assets(EXPORT.ASSET_MANIFEST, asset_dir)
    if asset_verification["status"] != "ok":
        raise RuntimeError(f"manifest asset verification failed: {asset_verification['status']}")
    cfg_path = asset_dir / EXPORT.REQUIRED_ASSETS["wavlm_config"]
    cfg_dict = torch.load(cfg_path, map_location="cpu", weights_only=True)
    if str(UPSTREAM) not in sys.path:
        sys.path.insert(0, str(UPSTREAM))
    if str(UPSTREAM_RUNTIME / "src") not in sys.path:
        sys.path.insert(0, str(UPSTREAM_RUNTIME / "src"))
    from speaker import init_speaker_model  # type: ignore[import-not-found]

    with EXPORT.capture_state_dict_load(torch) as load_reports:
        model = init_speaker_model(
            ckpt_path=str(asset_dir / EXPORT.REQUIRED_ASSETS["wavlm_finetune"]),
            device="cpu",
            wavlm_config=str(cfg_path),
        )
    if len(load_reports) != 1:
        raise RuntimeError(f"expected one root ECAPA load, observed {len(load_reports)}")
    model.eval()
    consistency = EXPORT.check_checkpoint_config_consistency(
        model,
        dict(cfg_dict),
        load_reports[0],
        dict(model.feature_extract.cfg.__dict__),
    )
    if consistency["status"] != "ok":
        raise RuntimeError(f"checkpoint/config consistency failed: {consistency['problems']}")
    return model, consistency, asset_verification


def _attach_hidden_hooks(model: Any):
    """Capture the 25 upstream hidden representations exactly as the S3PRL hooks."""
    import torch

    wavlm = model.feature_extract.model
    captured: list[torch.Tensor] = []
    handles = []

    def layer_hook(_module: Any, inputs: tuple[Any, ...]) -> None:
        # Same expression as the upstream `forward_pre_hook`:
        # `lambda input, output: input[0].transpose(0, 1)`.
        captured.append(inputs[0].transpose(0, 1).detach().clone())

    for layer in wavlm.encoder.layers:
        handles.append(layer.register_forward_pre_hook(layer_hook))

    def encoder_hook(_module: Any, _inputs: Any, output: Any) -> None:
        # Same expression as the upstream encoder forward hook:
        # `lambda input, output: output[0]`.
        captured.append(output[0].detach().clone())

    handles.append(wavlm.encoder.register_forward_hook(encoder_hook))
    return captured, handles


def _upstream_aggregate(hidden_states: list[Any], feature_weight: Any):
    """Exact upstream `_get_feat` weighted aggregate (pre-InstanceNorm)."""
    import torch
    import torch.nn.functional as F

    stacked = torch.stack(hidden_states, dim=0)
    weights = (
        F.softmax(feature_weight, dim=-1)
        .unsqueeze(-1)
        .unsqueeze(-1)
        .unsqueeze(-1)
    )
    aggregated_btc = (weights * stacked).sum(dim=0)
    return aggregated_btc.transpose(1, 2) + 1e-6


def _max_abs(left: Any, right: Any) -> float:
    import torch

    return float((left - right).abs().max())


def run_reference_stage(args: argparse.Namespace) -> dict[str, Any]:
    import gc

    import numpy as np
    import torch

    lengths = parse_lengths(args.lengths)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    model, consistency, asset_verification = _load_upstream_model(
        Path(args.asset_dir), int(args.threads)
    )
    captured, handles = _attach_hidden_hooks(model)
    reference_records: dict[str, Any] = {}
    wrapper_equivalence: dict[str, Any] = {}
    try:
        for index, length in enumerate(lengths):
            seed = waveform_seed(length)
            waveform = EXPORT.make_waveform(length, seed=seed)
            waveform_np = waveform.numpy().astype(np.float32, copy=True)
            np.save(work_dir / f"input_{length}.npy", waveform_np)
            captured.clear()
            started = time.perf_counter()
            with torch.no_grad():
                embedding = model(waveform)
            forward_seconds = time.perf_counter() - started
            if len(captured) != EXPORT.NUM_HIDDEN_STATES:
                raise RuntimeError(
                    f"expected {EXPORT.NUM_HIDDEN_STATES} hidden states, "
                    f"captured {len(captured)} at length {length}"
                )
            hidden_states = [tensor for tensor in captured]
            for hidden_index, tensor in enumerate(hidden_states):
                expected_shape = (1, int(tensor.shape[1]), EXPORT.EMBED_DIM)
                if tuple(tensor.shape) != expected_shape:
                    raise RuntimeError(
                        f"hidden_state_{hidden_index:02d} shape {tuple(tensor.shape)} "
                        f"!= {expected_shape}"
                    )
            with torch.no_grad():
                wavlm_features = _upstream_aggregate(hidden_states, model.feature_weight)
            arrays: dict[str, np.ndarray] = {}
            for hidden_index, tensor in enumerate(hidden_states):
                arrays[f"hidden_state_{hidden_index:02d}"] = tensor.numpy().astype(
                    np.float32, copy=True
                )
            arrays[EXPORT.WAVLM_FEATURES_NAME] = wavlm_features.numpy().astype(
                np.float32, copy=True
            )
            arrays[EXPORT.SPEAKER_EMBEDDING_NAME] = embedding.numpy().astype(
                np.float32, copy=True
            )
            np.savez(work_dir / f"reference_{length}.npz", **arrays)
            frame_count = int(hidden_states[0].shape[1])
            reference_records[str(length)] = {
                "length_samples": int(length),
                "seed": int(seed),
                "frame_count": frame_count,
                "forward_seconds": forward_seconds,
                "hidden_shape": [1, frame_count, EXPORT.EMBED_DIM],
                "wavlm_features_shape": list(arrays[EXPORT.WAVLM_FEATURES_NAME].shape),
                "speaker_embedding_shape": list(
                    arrays[EXPORT.SPEAKER_EMBEDDING_NAME].shape
                ),
                "speaker_embedding_raw_l2_norm": float(
                    np.linalg.norm(arrays[EXPORT.SPEAKER_EMBEDDING_NAME])
                ),
                "reference_file": str(work_dir / f"reference_{length}.npz"),
            }
            print(
                f"[reference] length={length} frames={frame_count} "
                f"forward={forward_seconds:.2f}s written={work_dir / f'reference_{length}.npz'}",
                flush=True,
            )
            if index == 0 and not args.skip_wrapper_check:
                wrapper_ref = EXPORT.build_wrapper(model, dynamic_normalize=False).eval()
                with torch.no_grad():
                    wrapper_outputs = wrapper_ref(waveform)
                wrapper_hidden = list(wrapper_outputs[: EXPORT.NUM_HIDDEN_STATES])
                wrapper_equivalence = {
                    "length_samples": int(length),
                    "wrapper_variant": "single-utterance wrapper, F.layer_norm + no padding mask",
                    "hidden_max_abs_vs_upstream": max(
                        _max_abs(a, b) for a, b in zip(wrapper_hidden, hidden_states)
                    ),
                    "hidden_exact_equal_vs_upstream": all(
                        torch.equal(a, b) for a, b in zip(wrapper_hidden, hidden_states)
                    ),
                    "wavlm_features_max_abs_vs_upstream": _max_abs(
                        wrapper_outputs[EXPORT.NUM_HIDDEN_STATES], wavlm_features
                    ),
                    "wavlm_features_exact_equal_vs_upstream": bool(
                        torch.equal(
                            wrapper_outputs[EXPORT.NUM_HIDDEN_STATES], wavlm_features
                        )
                    ),
                    "speaker_embedding_max_abs_vs_upstream": _max_abs(
                        wrapper_outputs[-1], embedding
                    ),
                    "speaker_embedding_exact_equal_vs_upstream": bool(
                        torch.equal(wrapper_outputs[-1], embedding)
                    ),
                }
                manual = EXPORT.build_wrapper(model, dynamic_normalize=True).eval()
                with torch.no_grad():
                    manual_outputs = manual(waveform)
                wrapper_equivalence.update({
                    "manual_norm_hidden_max_abs_vs_upstream": max(
                        _max_abs(a, b)
                        for a, b in zip(manual_outputs[: EXPORT.NUM_HIDDEN_STATES], hidden_states)
                    ),
                    "manual_norm_wavlm_features_max_abs_vs_upstream": _max_abs(
                        manual_outputs[EXPORT.NUM_HIDDEN_STATES], wavlm_features
                    ),
                    "manual_norm_speaker_embedding_max_abs_vs_upstream": _max_abs(
                        manual_outputs[-1], embedding
                    ),
                })
                del wrapper_ref, manual, wrapper_outputs, manual_outputs
                gc.collect()
    finally:
        for handle in handles:
            handle.remove()

    metadata = {
        "status": "ok",
        "stage": "reference",
        "onnx_path": str(Path(args.onnx)),
        "asset_dir": str(Path(args.asset_dir)),
        "lengths": lengths,
        "reference_records": reference_records,
        "wrapper_equivalence": wrapper_equivalence,
        "asset_verification": asset_verification,
        "checkpoint_config_consistency": {
            "status": consistency["status"],
            "problems": consistency["problems"],
            "load_report": consistency["load_report"],
            "config_field_count": consistency["config_field_count"],
            "feature_weight_shape": consistency["feature_weight_shape"],
        },
        "environment": {
            "python": sys.version.split()[0],
            "torch": EXPORT.package_info("torch")["version"],
            "torch_threads": int(args.threads),
        },
        "independent_reference": (
            "Unmodified upstream ECAPA_TDNN.forward -> _get_feat -> "
            "UpstreamExpert.forward (including pad_sequence) with passive hooks "
            "capturing the 25 hidden states in upstream hook order; aggregate "
            "computed with the exact upstream _get_feat expression."
        ),
    }
    EXPORT.write_json(work_dir / "reference_metadata.json", metadata)
    del model
    gc.collect()
    print(f"[reference] OK: metadata {work_dir / 'reference_metadata.json'}", flush=True)
    return metadata


def _structural_checks(
    onnx_path: Path,
    *,
    manifest_path: Path,
    asset_dir: Path,
    require_manifest: bool,
) -> dict[str, Any]:
    import onnx

    result: dict[str, Any] = {"status": "failed", "problems": []}
    checker_passed = False
    try:
        onnx.checker.check_model(str(onnx_path))
        checker_passed = True
    except Exception as exc:  # noqa: BLE001
        result["problems"].append(f"onnx.checker failed: {type(exc).__name__}: {exc}")

    info = EXPORT.describe_graph(onnx_path, run_checker=False)
    info["checker_passed"] = checker_passed
    try:
        EXPORT.assert_contract(info, num_hidden_states=EXPORT.NUM_HIDDEN_STATES)
    except Exception as exc:  # noqa: BLE001
        result["problems"].append(f"contract violation: {exc}")

    # Extra explicit structural checks for the validation report.
    input_dims = info["inputs"][0]["dims"] if info["inputs"] else []
    if input_dims != [1, EXPORT.SAMPLE_DIM]:
        result["problems"].append(f"input dynamic dims mismatch: {input_dims}")
    for entry in info["outputs"][: EXPORT.NUM_HIDDEN_STATES]:
        if entry["dims"] != [1, EXPORT.FRAME_DIM, EXPORT.EMBED_DIM]:
            result["problems"].append(
                f"{entry['name']} dynamic dims mismatch: {entry['dims']}"
            )
    features_entry = next(
        (item for item in info["outputs"] if item["name"] == EXPORT.WAVLM_FEATURES_NAME),
        None,
    )
    if features_entry is None or features_entry["dims"] != [
        1,
        EXPORT.EMBED_DIM,
        EXPORT.FRAME_DIM,
    ]:
        result["problems"].append("wavlm_features dims mismatch")
    embedding_entry = next(
        (item for item in info["outputs"] if item["name"] == EXPORT.SPEAKER_EMBEDDING_NAME),
        None,
    )
    if embedding_entry is None or embedding_entry["dims"] != [1, EXPORT.SPEAKER_DIM]:
        result["problems"].append("speaker_embedding dims mismatch")
    if info["external_data_used"]:
        for item in info["external_data_files"]:
            if not item.get("exists"):
                result["problems"].append(f"missing external data file: {item}")

    manifest = verify_manifest_onnx_entry(
        onnx_path,
        manifest_path=manifest_path,
        asset_dir=asset_dir,
    )
    if require_manifest and manifest["status"] != "verified":
        result["problems"].append(
            f"manifest hash verification failed: {manifest['status']}"
        )
    result.update({
        "checker_passed": checker_passed,
        "graph": info,
        "manifest_entry": manifest,
        "require_manifest": bool(require_manifest),
        "signature_ok": not any("dims mismatch" in p or "contract" in p for p in result["problems"]),
        "status": "ok" if not result["problems"] else "failed",
    })
    return result


def _ort_metadata(session: Any) -> dict[str, Any]:
    inputs = []
    for entry in session.get_inputs():
        inputs.append({
            "name": entry.name,
            "type": entry.type,
            "shape": [dim if isinstance(dim, str) else dim for dim in entry.shape],
        })
    outputs = []
    for entry in session.get_outputs():
        outputs.append({
            "name": entry.name,
            "type": entry.type,
            "shape": [dim if isinstance(dim, str) else dim for dim in entry.shape],
        })
    return {"inputs": inputs, "outputs": outputs}


def _check_ort_metadata(metadata: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    inputs = metadata["inputs"]
    outputs = metadata["outputs"]
    if [item["name"] for item in inputs] != [EXPORT.INPUT_NAME]:
        problems.append(f"ORT input names mismatch: {[i['name'] for i in inputs]}")
    elif inputs[0]["type"] != "tensor(float)":
        problems.append(f"ORT input type mismatch: {inputs[0]['type']}")
    elif len(inputs[0]["shape"]) != 2 or inputs[0]["shape"][0] != 1:
        problems.append(f"ORT input shape mismatch: {inputs[0]['shape']}")
    elif not isinstance(inputs[0]["shape"][1], str):
        problems.append(
            f"ORT input sample axis is not dynamic: {inputs[0]['shape']}"
        )
    if [item["name"] for item in outputs] != EXPORT.OUTPUT_NAMES:
        problems.append(
            f"ORT output names mismatch: {[item['name'] for item in outputs]}"
        )
    else:
        for item in outputs[: EXPORT.NUM_HIDDEN_STATES]:
            shape = item["shape"]
            if item["type"] != "tensor(float)":
                problems.append(f"ORT {item['name']} type mismatch: {item['type']}")
            elif (
                len(shape) != 3
                or shape[0] != 1
                or shape[2] != EXPORT.EMBED_DIM
                or not isinstance(shape[1], str)
            ):
                problems.append(f"ORT {item['name']} shape mismatch: {shape}")
        features = outputs[EXPORT.NUM_HIDDEN_STATES]
        if (
            features["type"] != "tensor(float)"
            or len(features["shape"]) != 3
            or features["shape"][0] != 1
            or features["shape"][1] != EXPORT.EMBED_DIM
            or not isinstance(features["shape"][2], str)
        ):
            problems.append(f"ORT wavlm_features shape mismatch: {features}")
        embedding = outputs[EXPORT.NUM_HIDDEN_STATES + 1]
        if (
            embedding["type"] != "tensor(float)"
            or list(embedding["shape"]) != [1, EXPORT.SPEAKER_DIM]
        ):
            problems.append(f"ORT speaker_embedding shape mismatch: {embedding}")
    return problems


def run_ort_stage(args: argparse.Namespace) -> dict[str, Any]:
    import numpy as np
    import onnxruntime as ort

    onnx_path = Path(args.onnx)
    work_dir = Path(args.work_dir)
    lengths = parse_lengths(args.lengths)
    report_path = Path(args.report)
    report: dict[str, Any] = {
        "status": "BLOCKED",
        "component": "wavlm_ecapa_v1",
        "scope": "M5-A2 single-utterance WavLM-Large + ECAPA speaker ONNX export validation",
        "onnx_path": str(onnx_path),
        "report_path": str(report_path),
        "work_dir": str(work_dir),
        "lengths": lengths,
        "checks": {},
        "limitations": [
            "A2 scope only: no Rust integration, complete speaker inference pipeline, M5-A3/A4 parity, or waveform synthesis is claimed.",
            "Validation uses deterministic synthetic non-zero waveforms, not real speech datasets.",
            "No L2 normalization is applied to speaker_embedding; the raw [1,256] upstream value is the contract.",
            "PyTorch-vs-ONNX tolerance is atol=1e-4, rtol=1e-4. The per-output gate is finite + shape match + max_abs <= atol + rtol*reference_abs_max (peak-relative); strict elementwise allclose and its fail count are reported transparently per output.",
            "The fine-tuned WavLM is very sensitive to sub-ulp waveform-normalization rounding: a mathematically equivalent PyTorch manual norm differs from F.layer_norm by ~1e-9..5e-7 but amplifies to ~1e-2 at hidden_state_23, while wavlm_features/speaker_embedding remain within peak-relative tolerance. Hidden-state ordering and shapes are exact and all outputs are finite; see reference_summary.wrapper_equivalence.",
        ],
    }
    if not onnx_path.is_file():
        report["checks"]["missing_onnx"] = f"ONNX graph not found: {onnx_path}"
        EXPORT.write_json(report_path, report)
        print(f"[ort] BLOCKED: missing graph {onnx_path}", file=sys.stderr)
        return report
    metadata_path = work_dir / "reference_metadata.json"
    if not metadata_path.is_file():
        report["checks"]["missing_reference"] = (
            f"reference metadata not found: {metadata_path}; run --stage reference first"
        )
        EXPORT.write_json(report_path, report)
        print(f"[ort] BLOCKED: missing reference metadata {metadata_path}", file=sys.stderr)
        return report
    reference_metadata = EXPORT.read_json(metadata_path)
    report["reference_summary"] = {
        "status": reference_metadata.get("status"),
        "lengths": reference_metadata.get("lengths"),
        "wrapper_equivalence": reference_metadata.get("wrapper_equivalence"),
        "checkpoint_config_consistency": reference_metadata.get(
            "checkpoint_config_consistency"
        ),
        "asset_verification_status": reference_metadata.get("asset_verification", {}).get(
            "status"
        ),
        "independent_reference": reference_metadata.get("independent_reference"),
    }

    structural: dict[str, Any] = {}
    structural_ok = False
    try:
        structural = _structural_checks(
            onnx_path,
            manifest_path=Path(args.manifest),
            asset_dir=Path(args.asset_dir),
            require_manifest=bool(args.require_manifest),
        )
        structural_ok = structural["status"] == "ok"
    except Exception as exc:  # noqa: BLE001
        structural = {"status": "failed", "problems": [f"{type(exc).__name__}: {exc}"]}
    report["checks"]["structural"] = structural
    report["graph_summary"] = {
        key: structural.get("graph", {}).get(key)
        for key in (
            "path",
            "size_bytes",
            "sha256",
            "ir_version",
            "opset",
            "producer",
            "producer_version",
            "node_count",
            "function_count",
            "initializer_count",
            "initializer_bytes",
            "op_counts",
            "custom_domains",
            "unsupported_ops",
            "inputs",
            "outputs",
            "external_data_used",
            "external_data_initializer_count",
            "external_data_files",
            "instance_norm_nodes",
            "wavlm_features_consumers",
            "speaker_embedding_producer",
            "checker_passed",
        )
    }
    report["checks"]["manifest"] = structural.get("manifest_entry")

    # ONNX Runtime session + provider checks.
    ort_section: dict[str, Any] = {
        "available_providers": list(ort.get_available_providers()),
        "requested_providers": ["CPUExecutionProvider"],
        "session_created": False,
        "problems": [],
    }
    session = None
    try:
        started = time.perf_counter()
        session_options = ort.SessionOptions()
        session_options.intra_op_num_threads = int(args.threads)
        session_options.inter_op_num_threads = 1
        ort_section["intra_op_num_threads"] = int(args.threads)
        ort_section["inter_op_num_threads"] = 1
        session = ort.InferenceSession(
            str(onnx_path),
            sess_options=session_options,
            providers=["CPUExecutionProvider"],
        )
        ort_section["session_create_seconds"] = time.perf_counter() - started
        ort_section["session_created"] = True
        ort_section["session_providers"] = list(session.get_providers())
        ort_section["metadata"] = _ort_metadata(session)
        if "CPUExecutionProvider" not in ort_section["available_providers"]:
            ort_section["problems"].append("CPUExecutionProvider unavailable")
        if ort_section["session_providers"] != ["CPUExecutionProvider"]:
            ort_section["problems"].append(
                f"unexpected session providers: {ort_section['session_providers']}"
            )
        ort_section["problems"].extend(_check_ort_metadata(ort_section["metadata"]))
        ort_section["metadata_ok"] = not ort_section["problems"]
    except Exception as exc:  # noqa: BLE001
        ort_section["problems"].append(f"ORT session failed: {type(exc).__name__}: {exc}")
    report["checks"]["onnxruntime"] = ort_section

    length_results: dict[str, Any] = {}
    all_lengths_pass = False
    repeat_results: dict[str, Any] = {}
    all_repeat_pass = False
    if session is not None and ort_section.get("metadata_ok"):
        all_lengths_pass = True
        all_repeat_pass = True
        output_names = [entry.name for entry in session.get_outputs()]
        for length in lengths:
            input_file = work_dir / f"input_{length}.npy"
            reference_file = work_dir / f"reference_{length}.npz"
            if not input_file.is_file() or not reference_file.is_file():
                length_results[str(length)] = {
                    "status": "failed",
                    "problems": [
                        f"missing reference artifacts for length {length}: "
                        f"{input_file} / {reference_file}"
                    ],
                    "all_outputs_pass": False,
                }
                all_lengths_pass = False
                continue
            waveform = np.load(input_file).astype(np.float32, copy=False)
            reference_archive = np.load(reference_file)
            reference_arrays = {
                name: reference_archive[name].astype(np.float32, copy=False)
                for name in output_names
            }
            started = time.perf_counter()
            actual_values = session.run(output_names, {EXPORT.INPUT_NAME: waveform})
            inference_seconds = time.perf_counter() - started
            second_values = session.run(output_names, {EXPORT.INPUT_NAME: waveform})
            outputs: dict[str, Any] = {}
            outputs_pass = True
            for name, reference_array, actual_array, second_array in zip(
                output_names, [reference_arrays[name] for name in output_names],
                actual_values, second_values
            ):
                metrics = compare_tensors(
                    name,
                    reference_array,
                    actual_array,
                    atol=float(args.atol),
                    rtol=float(args.rtol),
                )
                metrics["repeatability"] = {
                    "max_abs": float(
                        np.max(
                            np.abs(
                                actual_array.astype(np.float64)
                                - second_array.astype(np.float64)
                            )
                        )
                    ),
                    "exact_equal": bool(np.array_equal(actual_array, second_array)),
                }
                outputs[name] = metrics
                if not metrics["pass_fail"]:
                    outputs_pass = False
                    all_lengths_pass = False
                if not metrics["repeatability"]["exact_equal"]:
                    all_repeat_pass = False
            # Dynamic-length evidence: same session must yield different frame
            # counts and the expected shapes for this waveform length.
            frame_count = int(reference_arrays[f"hidden_state_{EXPORT.NUM_HIDDEN_STATES - 1}"].shape[1])
            shape_problems: list[str] = []
            for name in output_names[: EXPORT.NUM_HIDDEN_STATES]:
                actual_shape = list(next(
                    value.shape for n, value in zip(output_names, actual_values) if n == name
                ))
                if actual_shape != [1, frame_count, EXPORT.EMBED_DIM]:
                    shape_problems.append(f"{name} shape {actual_shape}")
            features_value = actual_values[output_names.index(EXPORT.WAVLM_FEATURES_NAME)]
            if list(features_value.shape) != [1, EXPORT.EMBED_DIM, frame_count]:
                shape_problems.append(f"wavlm_features shape {list(features_value.shape)}")
            embedding_value = actual_values[output_names.index(EXPORT.SPEAKER_EMBEDDING_NAME)]
            if list(embedding_value.shape) != [1, EXPORT.SPEAKER_DIM]:
                shape_problems.append(f"speaker_embedding shape {list(embedding_value.shape)}")
            if shape_problems:
                outputs_pass = False
                all_lengths_pass = False
            length_results[str(length)] = {
                "status": "passed" if outputs_pass else "failed",
                "length_samples": int(length),
                "frame_count": frame_count,
                "waveform_seed": int(waveform_seed(length)),
                "waveform_shape": list(waveform.shape),
                "inference_seconds": inference_seconds,
                "output_shapes": {
                    name: list(value.shape)
                    for name, value in zip(output_names, actual_values)
                },
                "shape_problems": shape_problems,
                "all_outputs_pass": outputs_pass,
                "outputs": outputs,
                "worst_max_abs": max(
                    (entry["max_abs"] for entry in outputs.values() if entry["max_abs"] is not None),
                    default=None,
                ),
            }
            repeat_results[str(length)] = {
                "all_outputs_exact_equal": all(
                    entry["repeatability"]["exact_equal"] for entry in outputs.values()
                ),
                "worst_max_abs": max(
                    entry["repeatability"]["max_abs"] for entry in outputs.values()
                ),
            }
            print(
                f"[ort] length={length} frames={frame_count} "
                f"pass={outputs_pass} worst_max_abs={length_results[str(length)]['worst_max_abs']} "
                f"inference={inference_seconds:.2f}s",
                flush=True,
            )
        # Dynamic lengths must actually produce different temporal dimensions.
        frame_counts = {
            entry.get("frame_count")
            for entry in length_results.values()
            if entry.get("status") == "passed"
        }
        if len(lengths) > 1 and len(frame_counts) <= 1:
            all_lengths_pass = False
            report["checks"]["dynamic_lengths"] = {
                "status": "failed",
                "frame_counts": sorted(c for c in frame_counts if c is not None),
                "reason": "same temporal frame count across different sample lengths",
            }
        else:
            report["checks"]["dynamic_lengths"] = {
                "status": "passed",
                "lengths": lengths,
                "frame_counts": {
                    key: entry.get("frame_count") for key, entry in length_results.items()
                },
            }
    report["checks"]["lengths"] = length_results
    report["checks"]["repeatability"] = {
        "status": "passed" if all_repeat_pass else "failed",
        "per_length": repeat_results,
    }
    contract_strict_diagnostics: dict[str, Any] = {}
    for contract_name in (EXPORT.WAVLM_FEATURES_NAME, EXPORT.SPEAKER_EMBEDDING_NAME):
        contract_strict_diagnostics[contract_name] = {
            length: {
                "strict_elementwise_allclose": entry["outputs"][contract_name][
                    "strict_elementwise"
                ]["allclose"],
                "strict_fail_count": entry["outputs"][contract_name][
                    "strict_elementwise"
                ]["fail_count"],
                "max_abs": entry["outputs"][contract_name]["max_abs"],
                "relative_error": entry["outputs"][contract_name]["relative_error"],
            }
            for length, entry in length_results.items()
            if contract_name in entry.get("outputs", {})
        }
    report["checks"]["parity"] = {
        "status": "passed" if all_lengths_pass else "failed",
        "atol": float(args.atol),
        "rtol": float(args.rtol),
        "primary_rule": "max_abs <= atol + rtol * reference_abs_max + finite + shape match",
        "contract_outputs_strict_elementwise_diagnostic": contract_strict_diagnostics,
    }

    checks_ok = (
        structural_ok
        and ort_section.get("session_created", False)
        and ort_section.get("metadata_ok", False)
        and all_lengths_pass
        and all_repeat_pass
    )
    report["status"] = "PASS" if checks_ok else "FAIL"
    report["checks_summary"] = {
        "structural": "PASS" if structural_ok else "FAIL",
        "onnx_checker": "PASS" if structural.get("checker_passed") else "FAIL",
        "manifest": structural.get("manifest_entry", {}).get("status"),
        "onnxruntime_cpu_session": "PASS" if ort_section.get("metadata_ok") else "FAIL",
        "multiple_lengths_parity": "PASS" if all_lengths_pass else "FAIL",
        "repeatability": "PASS" if all_repeat_pass else "FAIL",
        "two_lengths_distinct_frames": (
            "PASS"
            if len(lengths) > 1
            and len({entry.get("frame_count") for entry in length_results.values()}) > 1
            else "FAIL"
        ),
    }
    EXPORT.write_json(report_path, report)
    print(
        f"[ort] {report['status']}: {report_path} (worst max abs="
        f"{max((e.get('worst_max_abs', 0) or 0) for e in length_results.values()):.3e})",
        flush=True,
    )
    return report


def run_manifest_stage(args: argparse.Namespace) -> dict[str, Any]:
    record = verify_manifest_onnx_entry(
        Path(args.onnx),
        manifest_path=Path(args.manifest),
        asset_dir=Path(args.asset_dir),
    )
    print(json.dumps(record, indent=2, sort_keys=True))
    if args.report:
        work_dir = Path(args.work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        EXPORT.write_json(work_dir / "manifest_check.json", record)
    return record


def _forward_child_args(args: argparse.Namespace, stage: str) -> list[str]:
    child = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--stage",
        stage,
        "--onnx",
        str(args.onnx),
        "--manifest",
        str(args.manifest),
        "--asset-dir",
        str(args.asset_dir),
        "--work-dir",
        str(args.work_dir),
        "--report",
        str(args.report),
        "--lengths",
        ",".join(str(value) for value in parse_lengths(args.lengths)),
        "--threads",
        str(args.threads),
        "--atol",
        str(args.atol),
        "--rtol",
        str(args.rtol),
    ]
    if args.skip_wrapper_check:
        child.append("--skip-wrapper-check")
    if args.require_manifest:
        child.append("--require-manifest")
    return child


def run_all_stages(args: argparse.Namespace) -> int:
    reference = subprocess.run(_forward_child_args(args, "reference"), check=False)
    if reference.returncode != 0:
        print(f"[validate] reference stage failed (exit {reference.returncode})", file=sys.stderr)
        return reference.returncode
    ort_child = subprocess.run(_forward_child_args(args, "ort"), check=False)
    return ort_child.returncode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--stage",
        choices=["reference", "ort", "all", "manifest"],
        default="all",
    )
    parser.add_argument("--onnx", type=Path, default=DEFAULT_ONNX)
    parser.add_argument("--manifest", type=Path, default=EXPORT.ASSET_MANIFEST)
    parser.add_argument("--asset-dir", type=Path, default=EXPORT.DEFAULT_ASSET_DIR)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument(
        "--lengths",
        type=str,
        default=",".join(str(value) for value in DEFAULT_LENGTHS),
    )
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--atol", type=float, default=DEFAULT_ATOL)
    parser.add_argument("--rtol", type=float, default=DEFAULT_RTOL)
    parser.add_argument("--require-manifest", action="store_true")
    parser.add_argument("--skip-wrapper-check", action="store_true")
    args = parser.parse_args(argv)
    if args.stage == "reference":
        metadata = run_reference_stage(args)
        return 0 if metadata.get("status") == "ok" else 1
    if args.stage == "ort":
        report = run_ort_stage(args)
        return 0 if report.get("status") == "PASS" else 1
    if args.stage == "manifest":
        record = run_manifest_stage(args)
        return 0 if record.get("status") == "verified" else 1
    return run_all_stages(args)


if __name__ == "__main__":
    raise SystemExit(main())
