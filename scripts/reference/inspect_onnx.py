"""Inspect the real ONNX graphs under ``assets/onnx`` and compare them with what the
Rust crates expect.

This is a *verification* tool: graph input/output names must be read from the
actual files (and from an actual ONNX Runtime session), never assumed from the
export scripts. It reports, per graph:

* file size and SHA-256 (and whether they match ``assets/manifest.json``),
* IR version, opsets, node count and operator histogram,
* graph inputs/outputs: name, element type, shape (symbolic dims preserved),
* initializer count, parameter count, and ``weights_digest`` (SHA-256 over all
  initializer names + raw tensor bytes) so two graphs can be proven to carry
  identical or different weights independent of file metadata,
* ``structure_digest`` (SHA-256 over the ordered operator types),
* the ONNX Runtime view (``InferenceSession.get_inputs/get_outputs``) if
  ``onnxruntime`` is installed.

It then (a) compares known pairs (ASR 80 vs 160 ms, DiT 40 vs 120 ms) and
(b) parses the Rust sources (text only, nothing is compiled or modified) for the
``ort::inputs!`` names and ``outputs["..."]`` names each crate uses and reports
any mismatch with the graph it loads.

Requires: ``pip install onnx`` (``onnxruntime`` optional). No torch.

Usage:
    python scripts/reference/inspect_onnx.py [--onnx-dir assets/onnx] [--out report.json]
Exit status: 0 = no Rust/ONNX name mismatch, 1 = at least one mismatch, 2 = no graphs found.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import ASSETS, ROOT, read_json, sha256_file, write_json_lf  # noqa: E402

# Which Rust crate consumes which graphs (taken from crates/*/src/lib.rs and main.rs).
RUST_CONSUMERS = {
    "exvc1-asr": {"source": "crates/exvc1-asr/src/lib.rs", "graphs": ["fastu2pp_80ms.onnx", "fastu2pp_160ms.onnx"]},
    "exvc1-decoder": {"source": "crates/exvc1-decoder/src/lib.rs",
                      "graphs": ["dit_40ms_no_cache.onnx", "dit_120ms_no_cache.onnx"]},
    "exvc1-speaker": {"source": "crates/exvc1-speaker/src/lib.rs", "graphs": ["ecapa_only.onnx"]},
}
COMPARE_PAIRS = [("fastu2pp_80ms.onnx", "fastu2pp_160ms.onnx"),
                 ("dit_40ms_no_cache.onnx", "dit_120ms_no_cache.onnx")]
# Graphs with no Rust consumer in the current source tree.
NO_RUST_CONSUMER_EXPECTED = ["dit_40ms_cache.onnx"]


def parse_rust_io(source_text: str) -> dict[str, list[str]]:
    """Extract input names from ``ort::inputs! { "a" => ..., }`` and output names
    from ``outputs["x"]`` in a Rust source file. Pure text processing."""
    inputs: list[str] = []
    for block in re.findall(r"ort::inputs!\s*\{(.*?)\}\s*\)", source_text, flags=re.DOTALL):
        inputs.extend(re.findall(r'"([^"]+)"\s*=>', block))
    outputs = re.findall(r'outputs\[\s*"([^"]+)"\s*\]', source_text)
    seen: set[str] = set()
    uniq_in = [n for n in inputs if not (n in seen or seen.add(n))]
    seen = set()
    uniq_out = [n for n in outputs if not (n in seen or seen.add(n))]
    return {"inputs": uniq_in, "outputs": uniq_out}


def _dim(dim: Any) -> Any:
    if dim.HasField("dim_value"):
        return int(dim.dim_value)
    if dim.HasField("dim_param"):
        return dim.dim_param
    return None


def _value_info(vi: Any) -> dict[str, Any]:
    import onnx
    tt = vi.type.tensor_type
    return {"name": vi.name, "elem_type": onnx.TensorProto.DataType.Name(tt.elem_type),
            "shape": [_dim(d) for d in tt.shape.dim] if tt.HasField("shape") else None}


def analyse_graph(path: Path) -> dict[str, Any]:
    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(path), load_external_data=False)
    graph = model.graph
    initializer_names = {i.name for i in graph.initializer}
    external = [i.name for i in graph.initializer if i.data_location == onnx.TensorProto.EXTERNAL]
    real_inputs = [i for i in graph.input if i.name not in initializer_names]

    weights = hashlib.sha256()
    params = 0
    for init in sorted(graph.initializer, key=lambda t: t.name):
        weights.update(init.name.encode("utf-8"))
        weights.update(b"\0")
        if init.data_location == onnx.TensorProto.EXTERNAL:
            weights.update(b"<external>")
            continue
        array = numpy_helper.to_array(init)
        params += int(array.size)
        weights.update(str(array.dtype).encode())
        weights.update(str(array.shape).encode())
        weights.update(array.tobytes())

    structure = hashlib.sha256("\n".join(n.op_type for n in graph.node).encode()).hexdigest()
    result: dict[str, Any] = {
        "file": path.name,
        "size": path.stat().st_size,
        "sha256": sha256_file(path),
        "ir_version": int(model.ir_version),
        "opsets": {(o.domain or "ai.onnx"): int(o.version) for o in model.opset_import},
        "node_count": len(graph.node),
        "op_histogram": dict(sorted(Counter(n.op_type for n in graph.node).items())),
        "inputs": [_value_info(i) for i in real_inputs],
        "outputs": [_value_info(o) for o in graph.output],
        "initializer_count": len(graph.initializer),
        "parameter_count": params,
        "external_data_initializers": external,
        "weights_digest": weights.hexdigest(),
        "structure_digest": structure,
    }
    try:
        import onnxruntime as ort
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        result["onnxruntime"] = {
            "version": ort.__version__,
            "inputs": [{"name": i.name, "type": i.type, "shape": list(i.shape)} for i in session.get_inputs()],
            "outputs": [{"name": o.name, "type": o.type, "shape": list(o.shape)} for o in session.get_outputs()],
        }
    except ImportError:
        result["onnxruntime"] = None
    except Exception as exc:  # noqa: BLE001 - report, do not hide, a session-load failure
        result["onnxruntime"] = {"error": f"{type(exc).__name__}: {exc}"}
    return result


def compare_pair(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    sig = lambda g: [(i["name"], i["elem_type"], tuple(map(str, i["shape"] or []))) for i in g["inputs"]]  # noqa: E731
    return {
        "a": a["file"], "b": b["file"],
        "identical_file_bytes": a["sha256"] == b["sha256"],
        "identical_weights": a["weights_digest"] == b["weights_digest"],
        "identical_structure": a["structure_digest"] == b["structure_digest"],
        "identical_input_signature": sig(a) == sig(b),
        "note": ("Identical file bytes mean the two presets use one graph; the preset difference "
                 "then lives only in runtime arguments. Different bytes with identical weights means "
                 "only graph structure/constants differ."),
    }


def rust_contract(graphs: dict[str, dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    for crate, spec in RUST_CONSUMERS.items():
        source = root / spec["source"]
        if not source.is_file():
            findings.append({"crate": crate, "status": "rust_source_missing", "path": str(source)})
            continue
        rust = parse_rust_io(source.read_text(encoding="utf-8"))
        for graph_name in spec["graphs"]:
            graph = graphs.get(graph_name)
            if graph is None:
                findings.append({"crate": crate, "graph": graph_name, "status": "graph_missing",
                                 "rust_inputs": rust["inputs"], "rust_outputs": rust["outputs"]})
                continue
            graph_in = [i["name"] for i in graph["inputs"]]
            graph_out = [o["name"] for o in graph["outputs"]]
            missing_in = [n for n in rust["inputs"] if n not in graph_in]
            missing_out = [n for n in rust["outputs"] if n not in graph_out]
            unused_in = [n for n in graph_in if n not in rust["inputs"]]
            unused_out = [n for n in graph_out if n not in rust["outputs"]]
            findings.append({
                "crate": crate, "graph": graph_name,
                "status": "ok" if not (missing_in or missing_out) else "MISMATCH",
                "rust_inputs": rust["inputs"], "rust_outputs": rust["outputs"],
                "graph_inputs": graph_in, "graph_outputs": graph_out,
                "inputs_rust_expects_but_graph_lacks": missing_in,
                "outputs_rust_reads_but_graph_lacks": missing_out,
                "graph_inputs_rust_never_feeds": unused_in,
                "graph_outputs_rust_never_reads": unused_out,
            })
    for name in NO_RUST_CONSUMER_EXPECTED:
        if name in graphs:
            findings.append({"graph": name, "status": "no_rust_consumer",
                             "note": "No code in crates/ loads this graph (verified by absence in the sources named in RUST_CONSUMERS)."})
    return findings


def manifest_crosscheck(graphs: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    manifest = read_json(ASSETS / "manifest.json")["assets"]
    out = []
    for key, entry in sorted(manifest.items()):
        name = Path(entry["filename"]).name
        if not entry["filename"].startswith("../onnx/"):
            continue
        graph = graphs.get(name)
        if graph is None:
            out.append({"manifest_key": key, "file": name, "status": "graph_not_found"})
            continue
        out.append({"manifest_key": key, "file": name,
                    "size_matches": graph["size"] == entry["size"],
                    "sha256_matches": graph["sha256"].lower() == entry["sha256"].lower()})
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--onnx-dir", type=Path, default=ASSETS / "onnx")
    parser.add_argument("--root", type=Path, default=ROOT, help="project root (for the Rust sources)")
    parser.add_argument("--out", type=Path, help="write the full report here (LF JSON)")
    args = parser.parse_args()

    files = sorted(args.onnx_dir.glob("*.onnx"))
    if not files:
        print(f"No .onnx files in {args.onnx_dir}. This archive is source-only; run this on the machine that holds the graphs.")
        return 2
    graphs = {p.name: analyse_graph(p) for p in files}
    for g in graphs.values():
        print(f"\n== {g['file']}  size={g['size']}  sha256={g['sha256']}")
        print(f"   opsets={g['opsets']} nodes={g['node_count']} params={g['parameter_count']} weights_digest={g['weights_digest'][:16]}…")
        print("   inputs :", [(i['name'], i['elem_type'], i['shape']) for i in g['inputs']])
        print("   outputs:", [(o['name'], o['elem_type'], o['shape']) for o in g['outputs']])
        if g["onnxruntime"] and "error" in g["onnxruntime"]:
            print("   ORT session FAILED:", g["onnxruntime"]["error"])

    pairs = [compare_pair(graphs[a], graphs[b]) for a, b in COMPARE_PAIRS if a in graphs and b in graphs]
    contract = rust_contract(graphs, args.root)
    manifest = manifest_crosscheck(graphs)

    print("\n== Pair comparisons")
    for p in pairs:
        print(f"   {p['a']} vs {p['b']}: bytes={p['identical_file_bytes']} weights={p['identical_weights']} "
              f"structure={p['identical_structure']} input_signature={p['identical_input_signature']}")
    print("\n== Rust contract (names only)")
    bad = 0
    for f in contract:
        print(f"   [{f['status']}] {f.get('crate', '-')} :: {f.get('graph', '-')}")
        if f["status"] == "MISMATCH":
            bad += 1
            print("        rust expects inputs missing from graph:", f["inputs_rust_expects_but_graph_lacks"])
            print("        rust reads outputs missing from graph :", f["outputs_rust_reads_but_graph_lacks"])
            print("        graph inputs :", f["graph_inputs"])
            print("        graph outputs:", f["graph_outputs"])
    print("\n== assets/manifest.json cross-check")
    for m in manifest:
        print("  ", m)

    if args.out:
        write_json_lf(args.out, {"graphs": graphs, "pair_comparisons": pairs,
                                 "rust_contract": contract, "manifest_crosscheck": manifest})
        print(f"\nReport written to {args.out}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
