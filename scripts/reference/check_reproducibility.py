"""Compare two streaming-reference output directories file by file.

Two runs of ``run_streaming_reference.py`` with identical inputs, seeds and noise
must produce byte-identical fixtures. This tool compares the ``files`` tables of
the two ``fixture_manifest.json`` files (SHA-256 per file) AND re-hashes the files
on disk, so a stale or hand-edited manifest cannot pass.

Reports: files only in one run, files whose hash differs, and for ``.npy`` pairs
that differ the float max-abs difference (to distinguish bitwise-different from
numerically-different). Environment differences between the runs are listed.

Exit status: 0 = byte-identical, 1 = differences, 2 = usage/IO problem.

Usage:
    python scripts/reference/check_reproducibility.py RUN_A RUN_B [--json out.json]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import read_json, sha256_file, write_json_lf  # noqa: E402

COMPARE_SETTINGS = ("seed_passed_to_process_file", "noise", "ode_steps_from_upstream_source", "device", "torch_threads")


def compare_runs(run_a: Path, run_b: Path) -> dict[str, Any]:
    man_a, man_b = read_json(run_a / "fixture_manifest.json"), read_json(run_b / "fixture_manifest.json")
    files_a, files_b = man_a["files"], man_b["files"]
    only_a = sorted(set(files_a) - set(files_b))
    only_b = sorted(set(files_b) - set(files_a))
    differing, stale = [], []
    for rel in sorted(set(files_a) & set(files_b)):
        disk_a, disk_b = sha256_file(run_a / rel), sha256_file(run_b / rel)
        if disk_a != files_a[rel]["sha256"]:
            stale.append({"run": "A", "file": rel})
        if disk_b != files_b[rel]["sha256"]:
            stale.append({"run": "B", "file": rel})
        if disk_a != disk_b:
            entry: dict[str, Any] = {"file": rel}
            if rel.endswith(".npy"):
                a, b = np.load(run_a / rel), np.load(run_b / rel)
                if a.shape == b.shape and np.issubdtype(a.dtype, np.floating):
                    entry["max_abs_diff"] = float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max())
                else:
                    entry["shape_or_dtype_differs"] = [list(a.shape), str(a.dtype), list(b.shape), str(b.dtype)]
            differing.append(entry)
    settings_diff = {k: [man_a["settings"].get(k), man_b["settings"].get(k)] for k in COMPARE_SETTINGS
                     if man_a["settings"].get(k) != man_b["settings"].get(k)}
    env_diff = {k: [man_a["environment"].get(k), man_b["environment"].get(k)]
                for k in ("python", "platform", "cpu", "packages") if man_a["environment"].get(k) != man_b["environment"].get(k)}
    identical = not (only_a or only_b or differing or stale)
    return {"profile": [man_a["profile"], man_b["profile"]], "preset": [man_a["preset"], man_b["preset"]],
            "files_compared": len(set(files_a) & set(files_b)), "byte_identical": identical,
            "only_in_a": only_a, "only_in_b": only_b, "differing_files": differing,
            "manifest_hash_does_not_match_disk": stale,
            "settings_differences": settings_diff, "environment_differences": env_diff}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_a", type=Path)
    parser.add_argument("run_b", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    for run in (args.run_a, args.run_b):
        if not (run / "fixture_manifest.json").is_file():
            print(f"{run}: no fixture_manifest.json", file=sys.stderr)
            return 2
    report = compare_runs(args.run_a, args.run_b)
    print(f"files compared: {report['files_compared']}  byte_identical: {report['byte_identical']}")
    for key in ("only_in_a", "only_in_b", "differing_files", "manifest_hash_does_not_match_disk",
                "settings_differences", "environment_differences"):
        if report[key]:
            print(f"{key}: {report[key]}")
    if args.json:
        write_json_lf(args.json, report)
    return 0 if report["byte_identical"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
