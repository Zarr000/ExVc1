"""Unquantized float32 comparison of two tensors.

Purpose: numerical-parity claims must be made on float32 data. Comparing two
16-bit WAV files cannot resolve errors below one quantization step (1/32768 =
3.0517578125e-05) and must not be used for float-parity claims.

Accepted inputs (per side): a raw little-endian float32 ``.bin`` file or a
``.npy`` file (converted to float32). Both sides are flattened in C order; the
caller is responsible for agreeing on layout (e.g. [80, frames] vs [frames, 80]).

Reports max abs error, RMSE, signal RMS, SNR, where the worst error occurs and
non-finite counts. A length mismatch or non-finite values is exit status 2.
Thresholds are optional (``--max-abs``, ``--rmse``); exceeding one is exit
status 1. No threshold is applied by default: choosing tolerances is a
decision for the reviewer, not the tool.

Usage:
    python scripts/reference/compare_float32.py REFERENCE CANDIDATE [--json out.json]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import write_json_lf  # noqa: E402


def load_f32(path: Path) -> np.ndarray:
    path = Path(path)
    if path.suffix.lower() == ".npy":
        return np.load(path).astype(np.float32, copy=False).ravel()
    data = path.read_bytes()
    if len(data) % 4:
        raise ValueError(f"{path}: size {len(data)} is not a multiple of 4 bytes")
    return np.frombuffer(data, dtype="<f4").astype(np.float32, copy=False)


def compare(reference: np.ndarray, candidate: np.ndarray) -> dict[str, Any]:
    report: dict[str, Any] = {"n_reference": int(reference.size), "n_candidate": int(candidate.size)}
    if reference.size != candidate.size:
        report["status"] = "length_mismatch"
        return report
    finite = bool(np.isfinite(reference).all() and np.isfinite(candidate).all())
    report["nonfinite_reference"] = int((~np.isfinite(reference)).sum())
    report["nonfinite_candidate"] = int((~np.isfinite(candidate)).sum())
    if not finite:
        report["status"] = "nonfinite"
        return report
    # Differences are formed in float64 from the float32 values; no rounding is
    # introduced by the comparison itself.
    error = candidate.astype(np.float64) - reference.astype(np.float64)
    abs_error = np.abs(error)
    ref64 = reference.astype(np.float64)
    rmse = float(np.sqrt(np.mean(error ** 2))) if error.size else 0.0
    signal_rms = float(np.sqrt(np.mean(ref64 ** 2))) if error.size else 0.0
    worst = int(np.argmax(abs_error)) if error.size else 0
    report.update({
        "status": "compared",
        "max_abs_error": float(abs_error.max()) if error.size else 0.0,
        "index_of_max_abs_error": worst,
        "rmse": rmse,
        "signal_rms": signal_rms,
        "reference_peak": float(np.abs(ref64).max()) if error.size else 0.0,
        "snr_db": (float(20 * np.log10(signal_rms / rmse)) if rmse > 0 and signal_rms > 0 else None),
        "identical_bits": bool(np.array_equal(reference.view(np.uint32), candidate.view(np.uint32))),
        "one_16bit_lsb": 1.0 / 32768.0,
    })
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--max-abs", type=float, default=None, help="fail (exit 1) if max abs error exceeds this")
    parser.add_argument("--rmse", type=float, default=None, help="fail (exit 1) if RMSE exceeds this")
    parser.add_argument("--json", type=Path, help="also write the report here (LF JSON)")
    args = parser.parse_args()

    report = compare(load_f32(args.reference), load_f32(args.candidate))
    report["reference"] = str(args.reference)
    report["candidate"] = str(args.candidate)
    for key in ("status", "n_reference", "n_candidate", "max_abs_error", "rmse", "signal_rms", "snr_db", "identical_bits"):
        if key in report:
            print(f"{key}: {report[key]!r}")
    if args.json:
        write_json_lf(args.json, report)
    if report["status"] != "compared":
        return 2
    failed = False
    if args.max_abs is not None and report["max_abs_error"] > args.max_abs:
        print(f"FAIL: max_abs_error {report['max_abs_error']:.6e} > {args.max_abs:.6e}")
        failed = True
    if args.rmse is not None and report["rmse"] > args.rmse:
        print(f"FAIL: rmse {report['rmse']:.6e} > {args.rmse:.6e}")
        failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
