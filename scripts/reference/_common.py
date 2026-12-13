"""Shared helpers for the ExVc1 R0 reference tooling.

Standard library + numpy only. Nothing here imports torch, so the integrity,
hashing, comparison and ONNX-inspection tools run anywhere.

Policy notes
------------
* Generated JSON is always written with LF newlines and sorted keys so that
  fixture hashes are identical on Windows and Linux.
* Nothing in this package writes inside ``upstream/MeanVC2/``.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from importlib import metadata
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "upstream" / "MeanVC2"
ASSETS = ROOT / "assets"
MODEL_DIR = ASSETS / "upstream-models"

# Commit recorded in docs/DEVELOPMENT_LOG.md. The handoff archive has no .git,
# so this is documentation-reported, not independently verifiable here.
DOCUMENTED_UPSTREAM_COMMIT = "13acf84c1bf135ea5edad9c245b345289b06b33e"


def sha256_file(path: Path | str, chunk: int = 1 << 20) -> str:
    """Lower-case hex SHA-256 of a file, streamed."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def tree_digest(root: Path, skip_dirs: Iterable[str] = ("__pycache__", ".git")) -> dict[str, Any]:
    """Order-independent digest of every file under ``root``.

    The digest covers relative POSIX paths and file content, so it detects any
    added, removed or modified file (including stray ``__pycache__`` if they are
    *not* skipped). ``__pycache__`` is skipped by default because it is derived
    data; the runners additionally disable bytecode writing.

    Names in ``skip_dirs`` are skipped whether they are directories or regular
    files: a submodule's ``.git`` is a gitdir-pointer file, not a directory, and
    must not enter the digest.
    """
    skip = set(skip_dirs)
    entries: list[tuple[str, str]] = []
    for current, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in skip)
        for name in sorted(f for f in files if f not in skip):
            full = Path(current) / name
            rel = full.relative_to(root).as_posix()
            entries.append((rel, sha256_file(full)))
    entries.sort()
    outer = hashlib.sha256()
    for rel, digest in entries:
        outer.update(rel.encode("utf-8"))
        outer.update(b"\0")
        outer.update(digest.encode("ascii"))
        outer.update(b"\n")
    return {"file_count": len(entries), "digest": outer.hexdigest()}


def write_json_lf(path: Path | str, obj: Any) -> None:
    """Write deterministic JSON: sorted keys, 2-space indent, LF, trailing newline."""
    text = json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def read_json(path: Path | str) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def environment_info(packages: Iterable[str] = ("torch", "torchaudio", "numpy", "soundfile",
                                                 "onnx", "onnxruntime", "s3prl", "x-transformers",
                                                 "einops", "safetensors")) -> dict[str, Any]:
    """Interpreter, OS, CPU and package versions for reproducibility records."""
    versions: dict[str, str | None] = {}
    for name in packages:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    cpu = platform.processor() or None
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(errors="replace").splitlines():
            if line.lower().startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "packages": versions,
    }


def verify_manifest_entries(manifest_path: Path, base_dir: Path,
                            filenames: Iterable[str], check_hash: bool = True) -> list[dict[str, Any]]:
    """Check selected ``assets/manifest.json`` entries (size, and SHA-256 if asked).

    ``filenames`` are matched against each entry's ``filename`` field. Mirrors the
    semantics of ``exvc1-core`` verification but reports per-asset results instead
    of aborting at the first mismatch.
    """
    manifest = read_json(manifest_path)["assets"]
    wanted = set(filenames)
    results = []
    for key, entry in sorted(manifest.items()):
        if entry["filename"] not in wanted:
            continue
        path = (base_dir / entry["filename"]).resolve()
        record: dict[str, Any] = {"key": key, "path": str(path), "expected_size": entry["size"],
                                  "expected_sha256": entry["sha256"].lower()}
        if not path.is_file():
            record["status"] = "missing"
        else:
            record["actual_size"] = path.stat().st_size
            if record["actual_size"] != entry["size"]:
                record["status"] = "size_mismatch"
            elif check_hash:
                record["actual_sha256"] = sha256_file(path)
                record["status"] = "ok" if record["actual_sha256"] == record["expected_sha256"] else "hash_mismatch"
            else:
                record["status"] = "size_ok_hash_not_checked"
        results.append(record)
    missing = wanted - {e["filename"] for e in manifest.values()}
    for filename in sorted(missing):
        results.append({"key": None, "path": filename, "status": "not_in_manifest"})
    return results
