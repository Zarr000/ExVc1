"""Static contract check for ``upstream/MeanVC2/runtime/run_rt.py``.

The streaming reference harness (``run_streaming_reference.py``) wraps upstream's
``VCRunner`` without editing it. That is only sound if upstream still has the
names, constants and call patterns the harness relies on. This script verifies
them by parsing the source (``ast``); it never imports or executes upstream code,
so it needs neither torch nor any model weights.

Exit status: 0 = every contract item holds, 1 = at least one item failed.
Also prints the constants it extracted (ODE step count, reset thresholds, ...),
which the harness records in every fixture manifest.

Usage:
    python scripts/reference/check_upstream_contract.py [--json out.json]
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import UPSTREAM  # noqa: E402

RUN_RT = UPSTREAM / "runtime" / "run_rt.py"

REQUIRED_MODULE_ASSIGNS = ["VOCODER_PATH", "SPEAKER_MODEL_PATH", "WAVLM_CONFIG_PATH", "MODEL_PATHS"]
REQUIRED_PRESET_KEYS = ["ckpt", "config", "asr_ckpt", "bn_window", "bn_stride",
                        "required_cache_size", "asr_offset_init", "asr_offset_step"]
REQUIRED_METHODS = ["__init__", "_init_cache", "_encode_chunk", "_vc_step", "_decode_mel",
                    "process_chunk", "process_file"]
REQUIRED_INIT_ATTRS = ["asr", "vc", "vocoder", "spk_model", "vc_spk_emb", "vc_gtm_kv",
                       "chunk_size", "block_size", "CHUNK"]
REQUIRED_IMPORTED_NAMES = ["kaldi", "init_speaker_model", "extract_embedding", "DiT"]


def _self_attr_assigns(func: ast.FunctionDef) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(func):
        targets: list[ast.expr] = []
        if isinstance(node, ast.Assign):
            targets = list(node.targets)
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            targets = [node.target]
        for target in targets:
            if (isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)
                    and target.value.id == "self"):
                names.add(target.attr)
    return names


def _find_class(tree: ast.Module, name: str) -> ast.ClassDef | None:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    return None


def _method(cls: ast.ClassDef, name: str) -> ast.FunctionDef | None:
    for node in cls.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    return None


def _int_assign(func: ast.FunctionDef, var: str) -> int | None:
    for node in ast.walk(func):
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id == var
                and isinstance(node.value, ast.Constant) and isinstance(node.value.value, int)):
            return node.value.value
    return None


def _reset_thresholds(func: ast.FunctionDef) -> list[int]:
    """Integer literals compared with ``>=`` against an attribute (e.g. ``self.vc_offset >= 4000``)."""
    found = []
    for node in ast.walk(func):
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.GtE):
            right = node.comparators[0]
            if isinstance(right, ast.Constant) and isinstance(right.value, int):
                found.append(right.value)
    return sorted(set(found))


def _calls(func: ast.FunctionDef, dotted: str) -> list[ast.Call]:
    out = []
    for node in ast.walk(func):
        if isinstance(node, ast.Call):
            parts = []
            cur: ast.expr = node.func
            while isinstance(cur, ast.Attribute):
                parts.append(cur.attr)
                cur = cur.value
            if isinstance(cur, ast.Name):
                parts.append(cur.id)
            if ".".join(reversed(parts)) == dotted:
                out.append(node)
    return out


def _literal_dict(node: ast.AST) -> Any:
    try:
        return ast.literal_eval(node)
    except Exception:  # noqa: BLE001 - values built with os.path.join are not literals
        return None


def check(run_rt_path: Path | None = None) -> dict[str, Any]:
    run_rt = run_rt_path or RUN_RT
    results: list[dict[str, Any]] = []

    def record(name: str, ok: bool, detail: str = "") -> None:
        results.append({"check": name, "ok": bool(ok), "detail": detail})

    constants: dict[str, Any] = {}
    if not run_rt.is_file():
        record("run_rt.py exists", False, str(run_rt))
        return {"ok": False, "results": results, "constants": constants}
    source = run_rt.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(run_rt))
    record("run_rt.py parses", True, f"{len(source.splitlines())} lines")

    assigned = {t.id for n in tree.body if isinstance(n, ast.Assign)
                for t in n.targets if isinstance(t, ast.Name)}
    for name in REQUIRED_MODULE_ASSIGNS:
        record(f"module global {name}", name in assigned)

    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            imported.update(a.asname or a.name for a in node.names)
        elif isinstance(node, ast.Import):
            imported.update((a.asname or a.name).split(".")[0] for a in node.names)
    # `import torchaudio.compliance.kaldi as kaldi` binds the alias "kaldi".
    for name in REQUIRED_IMPORTED_NAMES:
        record(f"module-level name {name} is imported", name in imported)

    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "MODEL_PATHS"
                                                for t in node.targets) and isinstance(node.value, ast.Dict):
            presets = {}
            for key, value in zip(node.value.keys, node.value.values):
                if isinstance(key, ast.Constant) and isinstance(value, ast.Dict):
                    presets[key.value] = {k.value: _literal_dict(v) for k, v in zip(value.keys, value.values)
                                          if isinstance(k, ast.Constant)}
            record("MODEL_PATHS has presets 40ms and 120ms", set(presets) >= {"40ms", "120ms"}, str(sorted(presets)))
            for preset, entry in presets.items():
                missing = [k for k in REQUIRED_PRESET_KEYS if k not in entry]
                record(f"MODEL_PATHS[{preset}] has required keys", not missing, f"missing={missing}")
                constants[f"preset_{preset}"] = {k: v for k, v in entry.items() if v is not None}

    cls = _find_class(tree, "VCRunner")
    record("class VCRunner", cls is not None)
    if cls is None:
        return {"ok": all(r["ok"] for r in results), "results": results, "constants": constants}

    for name in REQUIRED_METHODS:
        record(f"VCRunner.{name}", _method(cls, name) is not None)

    init = _method(cls, "__init__")
    if init is not None:
        attrs = _self_attr_assigns(init)
        for name in REQUIRED_INIT_ATTRS:
            record(f"VCRunner.__init__ assigns self.{name}", name in attrs)
        record("__init__ calls init_speaker_model", bool(_calls(init, "init_speaker_model")))
        record("__init__ calls extract_embedding", bool(_calls(init, "extract_embedding")))
        record("__init__ precomputes GTM KV via self.vc.gtm", bool(_calls(init, "self.vc.gtm")))

    vc_step = _method(cls, "_vc_step")
    if vc_step is not None:
        steps = _int_assign(vc_step, "N")
        record("_vc_step defines ODE step count N", steps is not None, f"N={steps}")
        constants["ode_steps"] = steps
        constants["vc_offset_reset_threshold"] = _reset_thresholds(vc_step)
        record("_vc_step has a >= reset threshold", bool(constants["vc_offset_reset_threshold"]),
               str(constants["vc_offset_reset_threshold"]))
        randn = _calls(vc_step, "torch.randn")
        record("_vc_step draws noise with exactly one torch.randn call", len(randn) == 1, f"calls={len(randn)}")
        if len(randn) == 1:
            args = randn[0].args
            shape_ok = (len(args) == 3 and isinstance(args[0], ast.Constant) and args[0].value == 1
                        and isinstance(args[2], ast.Constant) and args[2].value == 80)
            record("torch.randn call is randn(1, <frames>, 80, ...)", shape_ok,
                   "the harness's noise injection matches on this signature")

    encode = _method(cls, "_encode_chunk")
    if encode is not None:
        constants["asr_offset_reset_threshold"] = _reset_thresholds(encode)
        record("_encode_chunk calls kaldi.fbank", bool(_calls(encode, "kaldi.fbank")))
        record("_encode_chunk calls self.asr", bool(_calls(encode, "self.asr")))

    decode = _method(cls, "_decode_mel")
    if decode is not None:
        record("_decode_mel calls self.vocoder.decode", bool(_calls(decode, "self.vocoder.decode")))

    pf = _method(cls, "process_file")
    if pf is not None:
        record("process_file seeds with torch.manual_seed", bool(_calls(pf, "torch.manual_seed")))
        record("process_file reads input with sf.read", bool(_calls(pf, "sf.read")))

    return {"ok": all(r["ok"] for r in results), "results": results, "constants": constants}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", type=Path, help="also write the report to this path (LF JSON)")
    args = parser.parse_args()
    report = check()
    for item in report["results"]:
        print(f"[{'PASS' if item['ok'] else 'FAIL'}] {item['check']}" + (f"  ({item['detail']})" if item["detail"] else ""))
    print("\nExtracted upstream constants:")
    print(json.dumps(report["constants"], indent=2, sort_keys=True))
    print("\nCONTRACT:", "OK" if report["ok"] else "BROKEN")
    if args.json:
        from _common import write_json_lf
        write_json_lf(args.json, report)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
