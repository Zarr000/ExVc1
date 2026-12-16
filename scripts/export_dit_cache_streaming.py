#!/usr/bin/env python3
"""Export streaming DiT ONNX graphs with complete post-step K/V caches (M5-B B2-B).

The exported graph is the **runtime** streaming path, not the offline path:

  upstream/MeanVC2/runtime/src/dit.py       DiT.forward(is_inference=True)
  upstream/MeanVC2/runtime/src/modules.py   BlockAttnProcessor.__call__
  upstream/MeanVC2/runtime/run_rt.py        _vc_step call shape

Graph contract (Option B):

  inputs   x, t, r, cond, spks, gtm_k, gtm_v, offset, k1..v4
  outputs  velocity, k1_out..v4_out

`k*_out`/`v*_out` are the complete post-step caches: the graph owns K/V
projection, cache concatenation, future-block trimming, the per-layer sliding
window cap, the chunk mask and RoPE.  The persisted tensors are **unrotated**,
exactly as upstream returns them from `BlockAttnProcessor.__call__` before RoPE.

Cap handling.  Upstream trims the future block and then applies

    if new_kv_cache[0].shape[2] > max_cache_frames:   # modules.py:300
        new_kv_cache = new_kv_cache[..., -max_cache_frames:, :]

That Python `if` is evaluated once during tracing and baked in, so a graph
traced below saturation would never cap.  The wrapper therefore applies
`x[:, :, -cap:, :]` unconditionally to every returned cache tensor.  This is
equivalent for every length because a negative slice start clamps:

    len <= cap : keeps len frames   (upstream `if` is False)
    len >  cap : keeps cap frames   (upstream `if` is True)

It is also idempotent, so tracing at/above saturation (where upstream's own cap
is present) yields the same result.  The exporter asserts that each cap slice is
present in the final graph.

Usage:
    python scripts/export_dit_cache_streaming.py --preset both
    python scripts/export_dit_cache_streaming.py --preset 40ms --out-dir assets/onnx
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import onnx
import torch

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream" / "MeanVC2"
RUNTIME = UPSTREAM / "runtime"
ASSETS = ROOT / "assets" / "upstream-models"
DEFAULT_OUT = ROOT / "assets" / "onnx"

#: Streaming geometry.  Caps are `(t_p[l] + 1) * chunk_size` with
#: `t_p = [2, 2, 1, 1]` (runtime/src/dit.py:206, :241).
PRESETS: dict[str, dict] = {
    "40ms": {
        "config": "config_40ms_40ms.json",
        "checkpoint": "meanvc2_40ms_40ms.safetensors",
        "chunk_size": 4,
        "block_size": 4,
        "cond_frames": 8,
        "caps": (12, 12, 8, 8),
    },
    "120ms": {
        "config": "config_120ms_40ms.json",
        "checkpoint": "meanvc2_120ms_40ms.safetensors",
        "chunk_size": 12,
        "block_size": 4,
        "cond_frames": 16,
        "caps": (36, 36, 24, 24),
    },
}

#: The checkpoint has no `cache_embed.*` weights.  That branch is dead in
#: streaming (`cache=None` at runtime/src/dit.py:319), so the missing keys are
#: expected and must be exactly these.
EXPECTED_MISSING = ["cache_embed.bias", "cache_embed.weight"]

KV_DEPTH = 4

CACHE_INPUTS = [f"{kind}{layer}" for layer in range(1, 5) for kind in ("k", "v")]
CACHE_OUTPUTS = [f"{kind}{layer}_out" for layer in range(1, 5) for kind in ("k", "v")]
BASE_INPUTS = ["x", "t", "r", "cond", "spks", "gtm_k", "gtm_v", "offset"]
BASE_OUTPUTS = ["velocity"]


def _import_runtime():
    """Import the streaming runtime modules (never the offline `src.infer` tree)."""
    if str(RUNTIME) not in sys.path:
        sys.path.insert(0, str(RUNTIME))
    from src.dit import DiT  # noqa: PLC0415  (path must be set first)

    return DiT


def load_streaming_dit(preset: str) -> torch.nn.Module:
    """Build the runtime DiT exactly as `run_rt._load_vc_model` does."""
    spec = PRESETS[preset]
    DiT = _import_runtime()
    config_path = UPSTREAM / "src" / "config" / spec["config"]
    with config_path.open("r", encoding="utf-8") as handle:
        model_config = json.load(handle)
    model = DiT(**model_config["model"])

    from safetensors.torch import load_file  # noqa: PLC0415

    weights = load_file(str(ASSETS / spec["checkpoint"]))
    missing, unexpected = model.load_state_dict(weights, strict=False)
    if unexpected:
        raise RuntimeError(f"{preset}: unexpected checkpoint keys {sorted(unexpected)}")
    if sorted(missing) != EXPECTED_MISSING:
        raise RuntimeError(
            f"{preset}: unexpected missing keys {sorted(missing)}; "
            f"only {EXPECTED_MISSING} (dead mel-cache branch) may be absent"
        )
    return model.float().eval()


def set_native_rms_norm(model: torch.nn.Module, native: bool) -> None:
    """Select `F.rms_norm` (runtime default) or the decomposed equivalent.

    The decomposed form is exported because `F.rms_norm` has no opset-17
    lowering.  It is the same formula, so the difference is float noise; the
    numerical reference is still taken with the runtime default (`native=True`)
    so that difference is measured rather than hidden.
    """
    for module in model.modules():
        if hasattr(module, "native_rms_norm"):
            module.native_rms_norm = bool(native)


class StreamingDitCache(torch.nn.Module):
    """DiT velocity + complete post-step K/V cache for all four layers."""

    def __init__(self, model: torch.nn.Module, caps: tuple[int, ...]) -> None:
        super().__init__()
        self.model = model
        self.caps = tuple(int(cap) for cap in caps)

    def forward(
        self,
        x,
        t,
        r,
        cond,
        spks,
        gtm_k,
        gtm_v,
        offset,
        k1,
        v1,
        k2,
        v2,
        k3,
        v3,
        k4,
        v4,
    ):
        kv_cache = [(k1, v1), (k2, v2), (k3, v3), (k4, v4)]
        velocity, new_cache = self.model(
            x,
            t,
            r,
            cache=None,
            cond=cond,
            spks=spks,
            offset=offset,
            is_inference=True,
            kv_cache=kv_cache,
            gtm_kv=(gtm_k, gtm_v),
        )
        outputs = []
        for (key, value), cap in zip(new_cache, self.caps):
            # Unconditional cap: equivalent to upstream's `if len > cap` for
            # every length because a negative slice start clamps, and idempotent
            # when upstream's own cap was baked into the trace.
            outputs.append(key[:, :, -cap:, :])
            outputs.append(value[:, :, -cap:, :])
        return (velocity, *outputs)


def caps_from_model(model: torch.nn.Module) -> tuple[int, ...]:
    """Derive the per-layer caps from the loaded processors."""
    return tuple(
        (block.attn.processor.t_p + 1) * block.attn.processor.chunk_size
        for block in model.transformer_blocks
    )


def make_example_inputs(preset: str, seed: int = 20261216) -> tuple[tuple, dict]:
    """Build a saturated example plus the named feed dict.

    The cache length equals each layer's cap so the trace is taken at (and above)
    the saturation boundary, and the offset is at least the largest cache length
    so RoPE positions are all non-negative.
    """
    spec = PRESETS[preset]
    cond_frames = spec["cond_frames"]
    caps = spec["caps"]
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(1, cond_frames, 80, generator=generator)
    t = torch.tensor([1.0])
    r = torch.tensor([0.5])
    cond = torch.randn(1, cond_frames, 256, generator=generator)
    spks = torch.randn(1, 256, generator=generator)
    gtm_k = torch.randn(1, 32, 256, generator=generator)
    gtm_v = torch.randn(1, 32, 256, generator=generator)
    offset = torch.tensor(max(caps), dtype=torch.int64)
    caches = [
        torch.randn(1, 2, cap, 64, generator=generator) for cap in caps for _ in range(2)
    ]
    args = (x, t, r, cond, spks, gtm_k, gtm_v, offset, *caches)
    feed = dict(zip(BASE_INPUTS, (x, t, r, cond, spks, gtm_k, gtm_v, offset)))
    for name, tensor in zip(CACHE_INPUTS, caches):
        feed[name] = tensor
    return args, feed


def dynamic_axes() -> dict[str, dict[int, str]]:
    axes: dict[str, dict[int, str]] = {}
    for index, name in enumerate(CACHE_INPUTS):
        axes[name] = {2: f"cache_len_{index}"}
    for index, name in enumerate(CACHE_OUTPUTS):
        axes[name] = {2: f"out_len_{index}"}
    return axes


def _producer_map(graph: onnx.GraphProto) -> dict[str, onnx.NodeProto]:
    return {output: node for node in graph.node for output in node.output}


def _chain(
    graph: onnx.GraphProto, name: str, depth: int = 0, max_depth: int = 6, seen: set | None = None
) -> list[dict]:
    """Describe the producer chain of `name` (bounded, cycle-safe)."""
    seen = set() if seen is None else seen
    if depth > max_depth or name in seen:
        return []
    seen.add(name)
    producer = _producer_map(graph).get(name)
    if producer is None:
        return [{"op": "graph_input", "name": name}]
    entry: dict = {"op": producer.op_type}
    for attribute in producer.attribute:
        if attribute.name == "value":
            entry["value"] = onnx.numpy_helper.to_array(attribute.t).reshape(-1).tolist()
    result = [entry]
    for child in producer.input:
        if child:
            result.extend(_chain(graph, child, depth + 1, max_depth, seen))
    return result


def _dim(value_info) -> list:
    tensor_type = value_info.type.tensor_type
    if not tensor_type.HasField("shape"):
        return []
    dims = []
    for dim in tensor_type.shape.dim:
        dims.append(dim.dim_param or dim.dim_value)
    return dims


def _constants(graph: onnx.GraphProto) -> dict[str, onnx.TensorProto]:
    values = {tensor.name: tensor for tensor in graph.initializer}
    for node in graph.node:
        if node.op_type == "Constant":
            for attribute in node.attribute:
                if attribute.name == "value":
                    values[node.output[0]] = attribute.t
    return values


def _int_values(constants: dict, name: str) -> list[int] | None:
    tensor = constants.get(name)
    if tensor is None:
        return None
    return [int(value) for value in onnx.numpy_helper.to_array(tensor).reshape(-1)]


def describe_graph(path: Path) -> dict:
    """Structural inspection of an exported graph."""
    graph = onnx.load(str(path))
    onnx.checker.check_model(graph)
    nodes = graph.graph.node
    initializers = list(graph.graph.initializer)
    constants = _constants(graph.graph)
    consumers: dict[str, list[str]] = {}
    for node in nodes:
        for name in node.input:
            consumers.setdefault(name, []).append(node.op_type)

    op_counts: dict[str, int] = {}
    for node in nodes:
        op_counts[node.op_type] = op_counts.get(node.op_type, 0) + 1

    trim_slices = []
    cap_slices = []
    other_negative_slices = []
    dynamic_slices = []
    for node in nodes:
        if node.op_type != "Slice":
            continue
        starts = _int_values(constants, node.input[1]) if len(node.input) > 1 else None
        ends = _int_values(constants, node.input[2]) if len(node.input) > 2 else None
        axes = _int_values(constants, node.input[3]) if len(node.input) > 3 else None
        entry = {"node": node.name, "starts": starts, "ends": ends, "axes": axes}
        if ends is not None and ends == [-4] and axes == [2]:
            trim_slices.append(entry)
        elif (
            starts is not None
            and starts[0] < 0
            and ends == [9223372036854775807]
            and axes == [2]
        ):
            # Cache history cap on the frame axis (axis 2).  Axis-1 negative
            # slices are the fixed-length query RoPE tail and are reported
            # separately.
            cap_slices.append(entry)
        elif starts is not None and starts[0] < 0 and ends == [9223372036854775807]:
            other_negative_slices.append(entry)
        elif starts is None or ends is None:
            dynamic_slices.append(entry)

    ranges = []
    for node in nodes:
        if node.op_type != "Range":
            continue
        ranges.append(
            {
                "node": node.name,
                "limit_chain": _chain(graph.graph, node.input[1], max_depth=5),
            }
        )

    mask_ranges = [
        entry
        for entry in ranges
        if any(step["op"] == "Shape" for step in entry["limit_chain"])
    ]
    rope_ranges = [
        entry
        for entry in ranges
        if any(
            step["op"] == "graph_input" and step.get("name") == "offset"
            for step in entry["limit_chain"]
        )
    ]

    cache_consumers = {
        name: sorted(set(consumers.get(name, []))) for name in CACHE_INPUTS
    }

    inputs = [
        {
            "name": value.name,
            "dtype": onnx.TensorProto.DataType.Name(value.type.tensor_type.elem_type),
            "dims": _dim(value),
        }
        for value in graph.graph.input
    ]
    outputs = [
        {
            "name": value.name,
            "dtype": onnx.TensorProto.DataType.Name(value.type.tensor_type.elem_type),
            "dims": _dim(value),
        }
        for value in graph.graph.output
    ]
    frozen = []
    for entry in inputs + outputs:
        if entry["name"] in CACHE_INPUTS or entry["name"] in CACHE_OUTPUTS:
            if not isinstance(entry["dims"][2], str):
                frozen.append({"name": entry["name"], "dim2": entry["dims"][2]})

    return {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "size_bytes": path.stat().st_size,
        "ir_version": graph.ir_version,
        "opset": [
            {"domain": entry.domain or "ai.onnx", "version": entry.version}
            for entry in graph.opset_import
        ],
        "producer": graph.producer_name,
        "node_count": len(nodes),
        "initializer_count": len(initializers),
        "initializer_bytes": sum(
            int(onnx.numpy_helper.to_array(tensor).nbytes) for tensor in initializers
        ),
        "op_counts": dict(sorted(op_counts.items())),
        "inputs": inputs,
        "outputs": outputs,
        "cache_input_consumers": cache_consumers,
        "trim_slices": trim_slices,
        "cap_slices": cap_slices,
        "other_negative_slices": other_negative_slices,
        "dynamic_slices": dynamic_slices,
        "range_nodes": ranges,
        "mask_ranges": [entry["node"] for entry in mask_ranges],
        "rope_ranges": [entry["node"] for entry in rope_ranges],
        "frozen_cache_dims": frozen,
    }


def assert_contract(info: dict, preset: str) -> None:
    """Fail the export unless the graph satisfies the Option B contract."""
    spec = PRESETS[preset]
    caps = spec["caps"]
    expected_inputs = BASE_INPUTS + CACHE_INPUTS
    expected_outputs = BASE_OUTPUTS + CACHE_OUTPUTS

    got_inputs = [entry["name"] for entry in info["inputs"]]
    got_outputs = [entry["name"] for entry in info["outputs"]]
    if got_inputs != expected_inputs:
        raise RuntimeError(f"{preset}: inputs {got_inputs} != {expected_inputs}")
    if got_outputs != expected_outputs:
        raise RuntimeError(f"{preset}: outputs {got_outputs} != {expected_outputs}")
    for entry in info["inputs"]:
        expected_dtype = "INT64" if entry["name"] == "offset" else "FLOAT"
        if entry["dtype"] != expected_dtype:
            raise RuntimeError(
                f"{preset}: input {entry['name']} dtype {entry['dtype']} != {expected_dtype}"
            )
    for entry in info["outputs"]:
        if entry["dtype"] != "FLOAT":
            raise RuntimeError(
                f"{preset}: output {entry['name']} dtype {entry['dtype']} != FLOAT"
            )
    if info["frozen_cache_dims"]:
        raise RuntimeError(f"{preset}: frozen cache dims {info['frozen_cache_dims']}")
    for entry in info["inputs"] + info["outputs"]:
        if entry["name"] in CACHE_INPUTS or entry["name"] in CACHE_OUTPUTS:
            dims = entry["dims"]
            if dims[:2] != [1, 2] or dims[3] != 64 or not isinstance(dims[2], str):
                raise RuntimeError(
                    f"{preset}: cache tensor {entry['name']} has dims {dims}"
                )
    for name, consumers in info["cache_input_consumers"].items():
        if consumers != ["Concat"]:
            raise RuntimeError(f"{preset}: cache input {name} feeds {consumers}")
    if len(info["trim_slices"]) != 8:
        raise RuntimeError(
            f"{preset}: expected 8 future-block trim slices, got {len(info['trim_slices'])}"
        )
    cap_starts = sorted(entry["starts"][0] for entry in info["cap_slices"])
    expected_caps = sorted(-cap for cap in caps for _ in range(4))
    if cap_starts != expected_caps:
        raise RuntimeError(
            f"{preset}: cap slice starts {cap_starts} != expected {expected_caps} "
            "(each layer's K and V capped once by the wrapper and once by the traced "
            "upstream branch at the saturated example)"
        )
    if len(info["mask_ranges"]) != KV_DEPTH:
        raise RuntimeError(
            f"{preset}: expected {KV_DEPTH} mask ranges, got {info['mask_ranges']}"
        )
    if len(info["rope_ranges"]) != 1:
        raise RuntimeError(f"{preset}: expected 1 rope range, got {info['rope_ranges']}")


def export_preset(preset: str, out_dir: Path, tag: str = "v2") -> dict:
    spec = PRESETS[preset]
    model = load_streaming_dit(preset)
    caps = caps_from_model(model)
    if caps != spec["caps"]:
        raise RuntimeError(f"{preset}: derived caps {caps} != expected {spec['caps']}")

    wrapper = StreamingDitCache(model, caps).eval()
    args, _ = make_example_inputs(preset)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"dit_{preset}_cache_{tag}.onnx"

    set_native_rms_norm(model, False)
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            args,
            str(out_path),
            input_names=BASE_INPUTS + CACHE_INPUTS,
            output_names=BASE_OUTPUTS + CACHE_OUTPUTS,
            dynamic_axes=dynamic_axes(),
            opset_version=17,
            do_constant_folding=True,
            training=torch.onnx.TrainingMode.EVAL,
        )
    set_native_rms_norm(model, True)

    info = describe_graph(out_path)
    assert_contract(info, preset)
    return info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=["40ms", "120ms", "both"], default="both")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--tag", default="v2")
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args(argv)

    presets = ["40ms", "120ms"] if args.preset == "both" else [args.preset]
    report = {}
    for preset in presets:
        info = export_preset(preset, args.out_dir, args.tag)
        report[preset] = info
        print(
            f"[export] {preset}: {info['path']} "
            f"({info['size_bytes']:,} bytes, sha256 {info['sha256']}) "
            f"nodes={info['node_count']} opset={info['opset'][0]['version']}"
        )
        print(
            f"[export] {preset}: trim slices {len(info['trim_slices'])}, "
            f"cap slices {[s['starts'] for s in info['cap_slices']]}, "
            f"dynamic slices {len(info['dynamic_slices'])}"
        )
        print(
            f"[export] {preset}: mask ranges {info['mask_ranges']}, "
            f"rope ranges {info['rope_ranges']}, frozen cache dims {info['frozen_cache_dims']}"
        )
        for entry in info["cache_input_consumers"].items():
            print(f"[export] {preset}: consumers of {entry[0]} = {entry[1]}")

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[export] report written to {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
