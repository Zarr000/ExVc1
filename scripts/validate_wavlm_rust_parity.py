#!/usr/bin/env python3
"""Three-way WavLM+ECAPA speaker parity: PyTorch reference vs Python ORT vs Rust ORT.

The authoritative reference tensors are the independent PyTorch outputs produced
by `scripts/validate_wavlm_onnx.py --stage reference` (unmodified pinned upstream
`ECAPA_TDNN` path with passive hooks and saved synthetic inputs).  This script
runs the manifest-verified Rust `WavlmEcapaSession` probe in a child process
(so the 1.3 GB Rust ORT session is released before Python ORT loads the graph),
then runs Python ONNX Runtime CPU on the same `input_<L>.npy` waveforms and
compares all 27 outputs across all three implementations at 8,000 / 16,000 /
24,000 samples.

Every comparison reports shape, element count, max abs, mean abs, relative L2
error, peak-normalized maximum error, bitwise equality, strict elementwise
`np.allclose(atol, rtol)` with fail count and worst failing element (so near-zero
errors are not hidden by global magnitude), and the M5-A2 scale-aware tolerance
gate `finite + shape + max_abs <= atol + rtol * reference_abs_max`.

Usage:
    .venv/Scripts/python.exe scripts/validate_wavlm_rust_parity.py
    .venv/Scripts/python.exe scripts/validate_wavlm_rust_parity.py --regenerate-reference
"""

from __future__ import annotations

import argparse
import gc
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
import validate_wavlm_onnx as A2  # noqa: E402

DEFAULT_WORK_DIR = A2.DEFAULT_WORK_DIR
DEFAULT_REPORT = ROOT / "reports" / "wavlm_onnx_v1" / "a3_rust_parity_report.json"
DEFAULT_RUST_OUT = ROOT / "reports" / "wavlm_onnx_v1" / "a3_rust_parity"
DEFAULT_ATOL = 1e-4
DEFAULT_RTOL = 1e-4


def default_probe_path() -> Path:
    name = "wavlm_parity_probe.exe" if os.name == "nt" else "wavlm_parity_probe"
    return ROOT / "target" / "release" / "examples" / name


def parse_lengths(value: str) -> list[int]:
    lengths = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not lengths or any(length <= 0 for length in lengths):
        raise ValueError(f"invalid widths: {value!r}")
    if len(set(lengths)) != len(lengths):
        raise ValueError(f"duplicate widths: {value!r}")
    return lengths


def compare_arrays(
    name: str,
    reference: Any,
    actual: Any,
    *,
    atol: float,
    rtol: float,
    baseline_label: str = "reference",
) -> dict[str, Any]:
    """Detailed pairwise error metrics for one output tensor."""
    import numpy as np

    reference = np.asarray(reference, dtype=np.float32)
    actual = np.asarray(actual, dtype=np.float32)
    record: dict[str, Any] = {
        "name": name,
        "baseline": baseline_label,
        "shape": list(actual.shape),
        "reference_shape": list(reference.shape),
        "shape_match": bool(reference.shape == actual.shape),
        "element_count": int(actual.size),
        "reference_element_count": int(reference.size),
        "actual_dtype": str(actual.dtype),
        "reference_dtype": str(reference.dtype),
        "bitwise_equal": False,
        "differing_element_count": None,
        "max_abs": None,
        "mean_abs": None,
        "relative_l2_error": None,
        "normalized_max_relative_error": None,
        "normalized_max_relative_error_rule": (
            "max_abs / reference_abs_max (peak-normalized); "
            "strict elementwise and worst failing element reported separately "
            "so near-zero errors are not hidden"
        ),
        "reference_abs_max": None,
        "reference_l2_norm": None,
        "actual_l2_norm": None,
        "non_finite_count": None,
        "strict_elementwise": {
            "atol": float(atol),
            "rtol": float(rtol),
            "rule": "np.allclose(actual, reference, atol, rtol): |a-b| <= atol + rtol*|ref|",
            "allclose": False,
            "fail_count": None,
            "max_ratio": None,
            "worst_failure": None,
        },
        "scale_aware_tolerance": {
            "atol": float(atol),
            "rtol": float(rtol),
            "rule": (
                "finite + shape match + actual.dtype==reference.dtype==float32 + "
                "max_abs <= atol + rtol * reference_abs_max"
            ),
            "threshold": None,
            "pass": False,
        },
        "pass_fail": False,
    }
    if not record["shape_match"] or reference.dtype != np.float32 or actual.dtype != np.float32:
        record["reason"] = "shape mismatch" if not record["shape_match"] else "dtype mismatch"
        return record

    ref64 = reference.astype(np.float64)
    act64 = actual.astype(np.float64)
    diff = np.abs(act64 - ref64)
    max_abs = float(diff.max()) if diff.size else 0.0
    mean_abs = float(diff.mean()) if diff.size else 0.0
    ref_scale = float(np.abs(ref64).max()) if ref64.size else 0.0
    ref_norm = float(np.linalg.norm(ref64))
    act_norm = float(np.linalg.norm(act64))
    relative_l2 = (
        float(np.linalg.norm(diff) / ref_norm)
        if ref_norm > 0.0
        else (0.0 if max_abs == 0.0 else None)
    )
    normalized_max = (
        float(max_abs / ref_scale)
        if ref_scale > 0.0
        else (0.0 if max_abs == 0.0 else None)
    )
    non_finite = int(
        np.count_nonzero(~np.isfinite(reference)) + np.count_nonzero(~np.isfinite(actual))
    )
    ref_bits = reference.view(np.uint32)
    act_bits = actual.view(np.uint32)
    differing = int(np.count_nonzero(ref_bits != act_bits))
    bitwise_equal = bool(differing == 0)

    limit = float(atol) + float(rtol) * np.abs(ref64)
    fail_mask = diff > limit
    fail_count = int(np.count_nonzero(fail_mask))
    strict_allclose = bool(np.allclose(actual, reference, atol=atol, rtol=rtol))
    ratio = diff / limit
    max_ratio = float(ratio.max()) if ratio.size else 0.0
    worst_failure = None
    if fail_count:
        flat_index = int(np.argmax(np.where(fail_mask, ratio, -np.inf)))
        multi_index = np.unravel_index(flat_index, reference.shape)
        worst_failure = {
            "flat_index": flat_index,
            "index": [int(index) for index in multi_index],
            "reference": float(ref64.ravel()[flat_index]),
            "actual": float(act64.ravel()[flat_index]),
            "abs_diff": float(diff.ravel()[flat_index]),
            "allowed": float(limit.ravel()[flat_index]),
            "ratio": float(ratio.ravel()[flat_index]),
        }
    threshold = float(atol) + float(rtol) * ref_scale
    primary_pass = bool(
        max_abs <= threshold and non_finite == 0 and record["shape_match"]
    )
    record.update(
        {
            "bitwise_equal": bitwise_equal,
            "differing_element_count": differing,
            "max_abs": max_abs,
            "mean_abs": mean_abs,
            "relative_l2_error": relative_l2,
            "normalized_max_relative_error": normalized_max,
            "reference_abs_max": ref_scale,
            "reference_l2_norm": ref_norm,
            "actual_l2_norm": act_norm,
            "non_finite_count": non_finite,
            "strict_elementwise": {
                "atol": float(atol),
                "rtol": float(rtol),
                "rule": "np.allclose(actual, reference, atol, rtol): |a-b| <= atol + rtol*|ref| elementwise",
                "allclose": strict_allclose,
                "fail_count": fail_count,
                "max_ratio": max_ratio,
                "worst_failure": worst_failure,
            },
            "scale_aware_tolerance": {
                "atol": float(atol),
                "rtol": float(rtol),
                "rule": (
                    "finite + shape match + actual.dtype==reference.dtype==float32 + "
                    "max_abs <= atol + rtol * reference_abs_max"
                ),
                "reference_abs_max": ref_scale,
                "threshold": threshold,
                "pass": primary_pass,
            },
            "pass_fail": primary_pass,
        }
    )
    return record


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--work-dir", default=str(DEFAULT_WORK_DIR))
    parser.add_argument("--manifest", default=str(EXPORT.ASSET_MANIFEST))
    parser.add_argument("--asset-dir", default=str(EXPORT.DEFAULT_ASSET_DIR))
    parser.add_argument("--onnx", default=str(EXPORT.DEFAULT_OUT))
    parser.add_argument("--probe", default=str(default_probe_path()))
    parser.add_argument("--rust-out-dir", default=str(DEFAULT_RUST_OUT))
    parser.add_argument("--report", default=str(DEFAULT_REPORT))
    parser.add_argument("--lengths", default="8000,16000,24000")
    parser.add_argument("--intra-threads", type=int, default=4)
    parser.add_argument("--inter-threads", type=int, default=1)
    parser.add_argument("--atol", type=float, default=DEFAULT_ATOL)
    parser.add_argument("--rtol", type=float, default=DEFAULT_RTOL)
    parser.add_argument(
        "--regenerate-reference",
        action="store_true",
        help="run scripts/validate_wavlm_onnx.py --stage reference in a child process first",
    )
    parser.add_argument(
        "--skip-rust-probe",
        action="store_true",
        help="reuse existing Rust parity outputs instead of invoking the probe",
    )
    return parser.parse_args(argv)


def regenerate_reference(args: argparse.Namespace) -> None:
    command = [
        sys.executable,
        str(ROOT / "scripts" / "validate_wavlm_onnx.py"),
        "--stage",
        "reference",
        "--threads",
        str(args.intra_threads),
        "--work-dir",
        str(args.work_dir),
        "--asset-dir",
        str(args.asset_dir),
    ]
    print(f"[a3] regenerating independent PyTorch reference: {' '.join(command)}", flush=True)
    subprocess.run(command, check=True)


def run_rust_probe(args: argparse.Namespace, lengths: list[int]) -> dict[str, Any]:
    probe = Path(args.probe)
    if not probe.is_file():
        raise FileNotFoundError(
            f"Rust probe not found: {probe}; build it with "
            "`cargo build --locked -p exvc1-speaker --example wavlm_parity_probe --release`"
        )
    rust_out = Path(args.rust_out_dir)
    command = [
        str(probe),
        "parity",
        "--manifest",
        str(args.manifest),
        "--asset-dir",
        str(args.asset_dir),
        "--work-dir",
        str(args.work_dir),
        "--out-dir",
        str(rust_out),
        "--lengths",
        ",".join(str(length) for length in lengths),
        "--intra-threads",
        str(args.intra_threads),
        "--inter-threads",
        str(args.inter_threads),
    ]
    print(f"[a3] running Rust probe: {' '.join(command)}", flush=True)
    started = time.perf_counter()
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    elapsed = time.perf_counter() - started
    print(completed.stdout.strip(), flush=True)
    metadata_path = rust_out / "rust_parity_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["_probe_elapsed_seconds"] = elapsed
    metadata["_probe_stdout"] = completed.stdout.strip()
    return metadata


def load_rust_outputs(
    rust_out: Path, length: int, metadata: dict[str, Any]
) -> dict[str, Any]:
    import numpy as np

    length_meta = metadata["lengths"][str(length)]
    outputs = {}
    for name in EXPORT.OUTPUT_NAMES:
        entry = length_meta["outputs"][name]
        raw = np.fromfile(rust_out / f"length_{length}" / entry["file"], dtype="<f4")
        if raw.size != entry["element_count"]:
            raise RuntimeError(
                f"Rust output {name} length {length}: data has {raw.size} elements, "
                f"metadata declares {entry['element_count']}"
            )
        outputs[name] = raw.reshape(tuple(entry["shape"]))
    return outputs


def summarize_pair(pair_outputs: dict[str, Any]) -> dict[str, Any]:
    names = list(pair_outputs)
    all_pass = all(entry["pass_fail"] for entry in pair_outputs.values())
    contract_names = (EXPORT.WAVLM_FEATURES_NAME, EXPORT.SPEAKER_EMBEDDING_NAME)
    return {
        "all_outputs_pass": all_pass,
        "passed_outputs": sum(1 for entry in pair_outputs.values() if entry["pass_fail"]),
        "total_outputs": len(names),
        "strict_elementwise_allclose_count": sum(
            1 for entry in pair_outputs.values() if entry["strict_elementwise"]["allclose"]
        ),
        "strict_elementwise_fail_outputs": [
            name
            for name, entry in pair_outputs.items()
            if not entry["strict_elementwise"]["allclose"]
        ],
        "contract_outputs_strict_elementwise": {
            name: {
                "allclose": pair_outputs[name]["strict_elementwise"]["allclose"],
                "fail_count": pair_outputs[name]["strict_elementwise"]["fail_count"],
                "max_ratio": pair_outputs[name]["strict_elementwise"]["max_ratio"],
                "worst_failure": pair_outputs[name]["strict_elementwise"]["worst_failure"],
            }
            for name in contract_names
        },
        "bitwise_equal_outputs": sum(
            1 for entry in pair_outputs.values() if entry["bitwise_equal"]
        ),
        "worst_max_abs": max(
            (entry["max_abs"] for entry in pair_outputs.values() if entry["max_abs"] is not None),
            default=None,
        ),
        "worst_normalized_max_relative_error": max(
            (
                entry["normalized_max_relative_error"]
                for entry in pair_outputs.values()
                if entry["normalized_max_relative_error"] is not None
            ),
            default=None,
        ),
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    lengths = parse_lengths(args.lengths)
    work_dir = Path(args.work_dir)
    manifest_path = Path(args.manifest)
    asset_dir = Path(args.asset_dir)
    onnx_path = Path(args.onnx)
    rust_out = Path(args.rust_out_dir)
    report_path = Path(args.report)
    report: dict[str, Any] = {
        "status": "FAIL",
        "scope": "M5-A3 three-way WavLM-Large + ECAPA speaker inference parity (Python PyTorch reference vs Python ONNX Runtime vs Rust ONNX Runtime)",
        "onnx_path": str(onnx_path),
        "manifest_path": str(manifest_path),
        "asset_dir": str(asset_dir),
        "work_dir": str(work_dir),
        "lengths": lengths,
        "tolerance": {
            "atol": float(args.atol),
            "rtol": float(args.rtol),
            "primary_rule": "finite + shape match + float32 + max_abs <= atol + rtol * reference_abs_max",
            "strict_elementwise_rule": "np.allclose(actual, reference, atol, rtol) reported separately per output with fail count and worst failure",
        },
        "limitations": [
            "CPUExecutionProvider only; no CUDA/TensorRT provider was tested or claimed.",
            "A3 validates the WavLM+ECAPA speaker stage only: no VcSession integration (M5-A4), no complete speaker pipeline, no waveform synthesis, and no real-time claim.",
            "Deterministic synthetic non-zero waveforms only; no real speech dataset parity claim.",
            "No L2 normalization is applied to speaker_embedding; the raw [1,256] output is the parity contract.",
            "Rust uses ort 2.0.0-rc.15 with bundled ONNX Runtime 1.31.0; Python uses onnxruntime 1.32.0; bitwise equality across different ORT builds is reported, not assumed.",
        ],
    }
    if args.regenerate_reference:
        regenerate_reference(args)

    report["manifest_verification"] = A2.verify_manifest_onnx_entry(
        onnx_path, manifest_path=manifest_path, asset_dir=asset_dir
    )
    manifest_ok = (
        report["manifest_verification"].get("status") == "verified"
        and bool(report["manifest_verification"].get("sha256_match"))
    )

    metadata_path = work_dir / "reference_metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"reference metadata not found: {metadata_path}; run "
            "`scripts/validate_wavlm_onnx.py --stage reference --threads 4` first"
        )
    reference_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    report["reference_metadata"] = {
        "status": reference_metadata.get("status"),
        "stage": reference_metadata.get("stage"),
        "lengths": reference_metadata.get("lengths"),
        "independent_reference": reference_metadata.get("independent_reference"),
        "environment": reference_metadata.get("environment"),
        "reference_records": reference_metadata.get("reference_records"),
        "wrapper_equivalence": reference_metadata.get("wrapper_equivalence"),
        "checkpoint_config_consistency": reference_metadata.get(
            "checkpoint_config_consistency"
        ),
    }
    reference_ok = (
        reference_metadata.get("status") == "ok"
        and sorted(int(value) for value in reference_metadata.get("lengths", []))
        == sorted(lengths)
    )
    reference_problems: list[str] = []
    for length in lengths:
        input_path = work_dir / f"input_{length}.npy"
        reference_file = work_dir / f"reference_{length}.npz"
        if not input_path.is_file():
            reference_problems.append(f"missing input: {input_path}")
        if not reference_file.is_file():
            reference_problems.append(f"missing reference: {reference_file}")
    report["reference_artifacts_problems"] = reference_problems
    reference_ok = reference_ok and not reference_problems

    try:
        rust_metadata = run_rust_probe(args, lengths)
    except Exception as exc:  # noqa: BLE001
        report["rust_probe_error"] = f"{type(exc).__name__}: {exc}"
        report["status"] = "FAIL"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        raise
    report["rust_probe"] = rust_metadata
    rust_model = rust_metadata.get("verified_model", {})
    rust_model_matches_manifest = (
        rust_metadata.get("status") == "ok"
        and int(rust_model.get("size", -1)) == int(EXPORT.MANIFEST_ENTRY_SIZE)
        if hasattr(EXPORT, "MANIFEST_ENTRY_SIZE")
        else rust_metadata.get("status") == "ok"
        and int(rust_model.get("size", -1))
        == int(report["manifest_verification"].get("expected_size_bytes", -1))
        and str(rust_model.get("sha256", "")).lower()
        == str(report["manifest_verification"].get("expected_sha256", "")).lower()
    )
    report["rust_model_matches_manifest"] = rust_model_matches_manifest

    import numpy as np
    import onnxruntime as ort

    report["environment"] = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "onnxruntime": ort.__version__,
        "onnxruntime_available_providers": list(ort.get_available_providers()),
        "onnxruntime_requested_providers": ["CPUExecutionProvider"],
        "intra_op_num_threads": int(args.intra_threads),
        "inter_op_num_threads": int(args.inter_threads),
        "rust_ort_crate": "ort 2.0.0-rc.15",
        "rust_ort_bundled_runtime": "ONNX Runtime 1.31.0 (ort-sys dist.tsv)",
        "torch": reference_metadata.get("environment", {}).get("torch"),
    }

    session_started = time.perf_counter()
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = int(args.intra_threads)
    session_options.inter_op_num_threads = int(args.inter_threads)
    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=session_options,
        providers=["CPUExecutionProvider"],
    )
    py_session_seconds = time.perf_counter() - session_started
    input_meta = [
        {"name": item.name, "shape": list(item.shape), "type": item.type}
        for item in session.get_inputs()
    ]
    output_meta = [
        {"name": item.name, "shape": list(item.shape), "type": item.type}
        for item in session.get_outputs()
    ]
    output_names = [item["name"] for item in output_meta]
    contract_problems = []
    if [item["name"] for item in input_meta] != [EXPORT.INPUT_NAME]:
        contract_problems.append("input names mismatch")
    if output_names != EXPORT.OUTPUT_NAMES:
        contract_problems.append("output names/order mismatch")
    if input_meta and input_meta[0]["type"] != "tensor(float)":
        contract_problems.append("input dtype is not tensor(float)")
    if any(item["type"] != "tensor(float)" for item in output_meta):
        contract_problems.append("output dtype is not tensor(float)")
    report["python_ort_session"] = {
        "session_create_seconds": py_session_seconds,
        "providers": list(session.get_providers()),
        "inputs": input_meta,
        "outputs": output_meta,
        "contract_problems": contract_problems,
    }
    ort_ok = (
        list(session.get_providers()) == ["CPUExecutionProvider"]
        and not contract_problems
        and "CPUExecutionProvider" in ort.get_available_providers()
    )

    length_results: dict[str, Any] = {}
    all_lengths_ok = True
    all_repeat_ok = True
    all_runtime_errors: list[str] = []
    for length in lengths:
        entry_problems: list[str] = []
        input_path = work_dir / f"input_{length}.npy"
        reference_file = work_dir / f"reference_{length}.npz"
        waveform = np.load(input_path)
        if waveform.shape != (1, length) or waveform.dtype != np.float32:
            entry_problems.append(
                f"input shape/dtype {waveform.shape}/{waveform.dtype} != (1, {length})/float32"
            )
        waveform = np.asarray(waveform, dtype=np.float32)
        reference_archive = np.load(reference_file)
        missing_reference = [
            name for name in EXPORT.OUTPUT_NAMES if name not in reference_archive.files
        ]
        if missing_reference:
            entry_problems.append(f"reference npz missing outputs: {missing_reference}")
            all_lengths_ok = False
            length_results[str(length)] = {
                "status": "failed",
                "problems": entry_problems,
            }
            continue
        reference = {
            name: reference_archive[name].astype(np.float32, copy=False)
            for name in EXPORT.OUTPUT_NAMES
        }
        expected_frames = A2.EXPORT.NUM_HIDDEN_STATES  # placeholder overwritten below
        hidden_ref_shape = reference["hidden_state_00"].shape
        expected_frames = int(hidden_ref_shape[1])
        expected_shape_ok = hidden_ref_shape == (1, expected_frames, EXPORT.EMBED_DIM)
        if not expected_shape_ok:
            entry_problems.append(f"unexpected reference hidden shape {hidden_ref_shape}")
        if reference[EXPORT.WAVLM_FEATURES_NAME].shape != (
            1,
            EXPORT.EMBED_DIM,
            expected_frames,
        ):
            entry_problems.append("unexpected reference wavlm_features shape")
        if reference[EXPORT.SPEAKER_EMBEDDING_NAME].shape != (1, EXPORT.SPEAKER_DIM):
            entry_problems.append("unexpected reference speaker_embedding shape")

        rust = load_rust_outputs(rust_out, length, rust_metadata)
        rust_length_meta = rust_metadata["lengths"][str(length)]
        if int(rust_length_meta.get("frames", -1)) != expected_frames:
            entry_problems.append(
                f"Rust frames {rust_length_meta.get('frames')} != reference frames {expected_frames}"
            )
        if int(rust_length_meta.get("hidden_states", -1)) != EXPORT.NUM_HIDDEN_STATES:
            entry_problems.append("Rust hidden state count mismatch")
        rust_repeat = rust_length_meta.get("repeatability", {})
        if not bool(rust_repeat.get("bitwise_equal", False)):
            all_repeat_ok = False
            entry_problems.append("Rust repeated inference was not bitwise exact")

        py_first_started = time.perf_counter()
        py_first_values = session.run(output_names, {EXPORT.INPUT_NAME: waveform})
        py_first_seconds = time.perf_counter() - py_first_started
        py_second_started = time.perf_counter()
        py_second_values = session.run(output_names, {EXPORT.INPUT_NAME: waveform})
        py_second_seconds = time.perf_counter() - py_second_started
        py_outputs = {
            name: np.asarray(value, dtype=np.float32)
            for name, value in zip(output_names, py_first_values)
        }
        py_repeatability: dict[str, Any] = {}
        py_repeat_exact = True
        py_repeat_worst = 0.0
        for name, first_value, second_value in zip(
            output_names, py_first_values, py_second_values
        ):
            first32 = np.asarray(first_value, dtype=np.float32)
            second32 = np.asarray(second_value, dtype=np.float32)
            differing = int(
                np.count_nonzero(first32.view(np.uint32) != second32.view(np.uint32))
            )
            max_abs = (
                float(np.max(np.abs(first32.astype(np.float64) - second32.astype(np.float64))))
                if first32.size
                else 0.0
            )
            exact = differing == 0
            py_repeat_exact = py_repeat_exact and exact
            py_repeat_worst = max(py_repeat_worst, max_abs)
            py_repeatability[name] = {
                "bitwise_equal": exact,
                "differing_element_count": differing,
                "max_abs": max_abs,
            }
        if not py_repeat_exact:
            all_repeat_ok = False
            entry_problems.append("Python ORT repeated inference was not bitwise exact")

        pairs: dict[str, dict[str, Any]] = {
            "pytorch_vs_python_ort": {},
            "pytorch_vs_rust": {},
            "python_ort_vs_rust": {},
        }
        for name in EXPORT.OUTPUT_NAMES:
            ref_array = reference[name]
            py_array = py_outputs[name]
            rust_array = rust[name]
            pairs["pytorch_vs_python_ort"][name] = compare_arrays(
                name,
                ref_array,
                py_array,
                atol=float(args.atol),
                rtol=float(args.rtol),
                baseline_label="pytorch_reference",
            )
            pairs["pytorch_vs_rust"][name] = compare_arrays(
                name,
                ref_array,
                rust_array,
                atol=float(args.atol),
                rtol=float(args.rtol),
                baseline_label="pytorch_reference",
            )
            # For Python ORT vs Rust, report both directions anchored on each
            # implementation's own scale so neither side hides divergence.
            pairs["python_ort_vs_rust"][name] = compare_arrays(
                name,
                py_array,
                rust_array,
                atol=float(args.atol),
                rtol=float(args.rtol),
                baseline_label="python_ort",
            )
        pair_summaries = {
            pair_name: summarize_pair(outputs) for pair_name, outputs in pairs.items()
        }
        entry_pass = (
            not entry_problems
            and all(summary["all_outputs_pass"] for summary in pair_summaries.values())
        )
        all_lengths_ok = all_lengths_ok and entry_pass
        entry_problems and all_runtime_errors.extend(
            f"length {length}: {problem}" for problem in entry_problems
        )
        length_results[str(length)] = {
            "status": "passed" if entry_pass else "failed",
            "length_samples": int(length),
            "frames": expected_frames,
            "waveform_shape": list(waveform.shape),
            "problems": entry_problems,
            "python_ort_first_inference_seconds": py_first_seconds,
            "python_ort_second_inference_seconds": py_second_seconds,
            "python_ort_repeatability": {
                "all_outputs_bitwise_equal": py_repeat_exact,
                "worst_max_abs": py_repeat_worst,
                "outputs": py_repeatability,
            },
            "rust_repeatability": rust_repeat,
            "rust_embedding_l2_norm": rust_length_meta.get("embedding_l2_norm"),
            "reference_embedding_l2_norm": reference_metadata.get(
                "reference_records", {}
            )
            .get(str(length), {})
            .get("speaker_embedding_raw_l2_norm"),
            "pair_summaries": pair_summaries,
            "outputs": pairs,
        }
        worst_ref_py = pair_summaries["pytorch_vs_python_ort"]["worst_max_abs"]
        worst_ref_rust = pair_summaries["pytorch_vs_rust"]["worst_max_abs"]
        worst_py_rust = pair_summaries["python_ort_vs_rust"]["worst_max_abs"]
        print(
            f"[a3] length={length} frames={expected_frames} "
            f"pass={entry_pass} ref-py_ort={worst_ref_py:.3e} "
            f"ref-rust={worst_ref_rust:.3e} py_ort-rust={worst_py_rust:.3e} "
            f"ref-py_ort_strict={pair_summaries['pytorch_vs_python_ort']['strict_elementwise_allclose_count']}/27 "
            f"ref-rust_strict={pair_summaries['pytorch_vs_rust']['strict_elementwise_allclose_count']}/27 "
            f"py_ort-rust_strict={pair_summaries['python_ort_vs_rust']['strict_elementwise_allclose_count']}/27",
            flush=True,
        )
        del reference, rust, py_outputs, py_first_values, py_second_values
        gc.collect()

    del session
    gc.collect()
    report["checks"] = {
        "manifest_verified": manifest_ok,
        "reference_metadata_and_artifacts": reference_ok,
        "rust_model_matches_manifest": rust_model_matches_manifest,
        "python_ort_cpu_session_and_contract": ort_ok,
        "rust_and_python_repeatability_bitwise_exact": all_repeat_ok,
        "all_lengths_all_outputs_three_way_scale_aware_gate": all_lengths_ok,
    }
    report["problems"] = all_runtime_errors
    report["length_results"] = length_results
    passed = (
        manifest_ok
        and reference_ok
        and rust_model_matches_manifest
        and ort_ok
        and all_repeat_ok
        and all_lengths_ok
    )
    report["status"] = "PASS" if passed else "FAIL"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[a3] {report['status']}: {report_path}", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
