#!/usr/bin/env python3
"""Validate the streaming DiT cache ONNX graphs against the upstream runtime.

The reference is the **actual streaming runtime**:

    upstream/MeanVC2/runtime/src/dit.py  DiT.forward(is_inference=True, cache=None)
    upstream/MeanVC2/runtime/run_rt.py   VCRunner._vc_step (N=2, dt=0.5)

Reference outputs are computed with the runtime's own `F.rms_norm` path
(`native_rms_norm=True`), so the graph's decomposed RMSNorm difference is
measured rather than hidden.

What is checked:

  * length sweep      every legal cache length from 0 to the per-layer cap
  * both ODE stages   (t=1.0, r=0.5) and (t=0.5, r=0.0)
  * every tensor      velocity + all four K and all four V post-step caches
  * cold start        zero-length cache vs upstream's `kv_cache=None`
  * saturation        per-layer caps enforced, longer inputs shrink correctly
  * reset boundary    offset 3996 pre-reset and offset 0 post-reset
  * sequential replay N windows driven only by graph outputs (transport proof)
  * controls          offset sensitivity, and a wrong-RoPE reference that must
                      fail loudly, so a silent RoPE regression cannot pass

Usage:
    python scripts/validate_dit_cache_streaming.py --preset both
    python scripts/validate_dit_cache_streaming.py --preset 40ms --report-dir reports/dit_kv_v1/b2b
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[1]
EXPORTER = ROOT / "scripts" / "export_dit_cache_streaming.py"


def _load_exporter():
    spec = importlib.util.spec_from_file_location("export_dit_cache_streaming", EXPORTER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


EXPORT = _load_exporter()
PRESETS = EXPORT.PRESETS
CACHE_INPUTS = EXPORT.CACHE_INPUTS
CACHE_OUTPUTS = EXPORT.CACHE_OUTPUTS
BASE_INPUTS = EXPORT.BASE_INPUTS

#: Legal cache lengths are multiples of `chunk_size`, because the chunk mask
#: derives its grid from `seq_len` (`runtime/src/modules.py:226-245`).  The sweep
#: therefore covers every reachable length from cold start to saturation.
STAGES = ((1.0, 0.5), (0.5, 0.0))

#: A deliberately wrong RoPE alignment (slicing the head instead of the tail of
#: the frequency table) and a deliberately disabled attention mask must each
#: produce an error far above this floor; the parity check itself must stay at or
#: below `PARITY_MAX_ABS_TOL`.
PARITY_MAX_ABS_TOL = 1e-4
CONTROL_MIN_MAX_ABS = 1e-2


def case_inputs(preset: str, cache_len: int, offset: int, stage: int, seed: int) -> dict:
    """Deterministic feed for one (preset, cache length, offset, ODE stage)."""
    spec = PRESETS[preset]
    cond_frames = spec["cond_frames"]
    generator = torch.Generator().manual_seed(seed + 1_000_003 * stage + 7919 * offset)
    t_val, r_val = STAGES[stage]
    feed = {
        "x": torch.randn(1, cond_frames, 80, generator=generator),
        "t": torch.tensor([t_val]),
        "r": torch.tensor([r_val]),
        "cond": torch.randn(1, cond_frames, 256, generator=generator),
        "spks": torch.randn(1, 256, generator=generator),
        "gtm_k": torch.randn(1, 32, 256, generator=generator),
        "gtm_v": torch.randn(1, 32, 256, generator=generator),
        "offset": torch.tensor(offset, dtype=torch.int64),
    }
    for index, name in enumerate(CACHE_INPUTS):
        feed[name] = torch.randn(1, 2, cache_len, 64, generator=generator)
    return feed


def torch_reference(model, feed: dict) -> list[torch.Tensor]:
    """Run the upstream streaming DiT exactly as `_vc_step` does."""
    kv_cache = [
        (feed[f"k{layer}"], feed[f"v{layer}"]) for layer in range(1, 5)
    ]
    with torch.no_grad():
        velocity, new_cache = model(
            feed["x"],
            feed["t"],
            feed["r"],
            cache=None,
            cond=feed["cond"],
            spks=feed["spks"],
            offset=feed["offset"],
            is_inference=True,
            kv_cache=kv_cache,
            gtm_kv=(feed["gtm_k"], feed["gtm_v"]),
        )
    flat = [velocity]
    for key, value in new_cache:
        flat.extend([key, value])
    return flat


def torch_reference_none(model, feed: dict) -> list[torch.Tensor]:
    """Cold-start reference with `kv_cache=None` (upstream's cold representation)."""
    with torch.no_grad():
        velocity, new_cache = model(
            feed["x"],
            feed["t"],
            feed["r"],
            cache=None,
            cond=feed["cond"],
            spks=feed["spks"],
            offset=feed["offset"],
            is_inference=True,
            kv_cache=None,
            gtm_kv=(feed["gtm_k"], feed["gtm_v"]),
        )
    flat = [velocity]
    for key, value in new_cache:
        flat.extend([key, value])
    return flat


def run_graph(session, feed: dict) -> list[np.ndarray]:
    return session.run(None, {name: tensor.numpy() for name, tensor in feed.items()})


def stats(reference, actual) -> dict:
    ref = np.asarray(reference, dtype=np.float64)
    got = np.asarray(actual, dtype=np.float64)
    if ref.shape != got.shape:
        return {"shape_mismatch": [list(ref.shape), list(got.shape)]}
    diff = np.abs(ref - got)
    denom = np.abs(ref).max()
    return {
        "max_abs": float(diff.max()) if diff.size else 0.0,
        "mean_abs": float(diff.mean()) if diff.size else 0.0,
        "max_rel": float((diff / (np.abs(ref) + 1e-12)).max()) if diff.size else 0.0,
        "ref_abs_max": float(denom) if ref.size else 0.0,
        "max_abs_over_ref_max": float(diff.max() / denom) if diff.size and denom else 0.0,
    }


def compare_all(reference: list, actual: list, label: str) -> dict:
    names = ["velocity"] + CACHE_OUTPUTS
    if len(actual) != len(reference):
        raise RuntimeError(f"{label}: output count {len(actual)} != {len(reference)}")
    per_tensor = {}
    worst = {
        "max_abs": 0.0,
        "mean_abs": 0.0,
        "max_rel": 0.0,
        "max_abs_over_ref_max": 0.0,
        "where": "",
    }
    for name, ref, got in zip(names, reference, actual):
        entry = stats(ref, got)
        per_tensor[name] = entry
        if "shape_mismatch" in entry:
            raise RuntimeError(f"{label}: {name} shape mismatch {entry['shape_mismatch']}")
        if entry["max_abs"] > worst["max_abs"]:
            worst = {
                "max_abs": entry["max_abs"],
                "mean_abs": entry["mean_abs"],
                "max_rel": entry["max_rel"],
                "max_abs_over_ref_max": entry["max_abs_over_ref_max"],
                "where": name,
            }
    return {"label": label, "per_tensor": per_tensor, "worst": worst}


def legal_lengths(preset: str) -> list[int]:
    spec = PRESETS[preset]
    chunk = spec["chunk_size"]
    top = max(spec["caps"])
    return list(range(0, top + 1, chunk))


def case_matrix(preset: str) -> list[tuple[int, int, str]]:
    """(cache_len, offset, note) triples.

    Every cache length is a chunk multiple.  Two offset families are covered:
    `offset == cache_len` (the minimal table, so tail slicing equals the whole
    table) and `offset == 204` (a long table where tail and head slices differ,
    which is what a frozen or misaligned RoPE slice would get wrong).
    """
    spec = PRESETS[preset]
    chunk = spec["chunk_size"]
    cap = max(spec["caps"])
    pre_reset = 4000 - chunk
    cases = []
    for length in legal_lengths(preset):
        cases.append((length, length, "sweep-min-offset"))
    for length in legal_lengths(preset):
        cases.append((length, 204, "sweep-large-offset"))
    cases.append((cap, pre_reset, "pre-reset-3996"))
    cases.append((0, 0, "post-reset-cold"))
    return cases


@contextlib.contextmanager
def patched(target, attribute: str, replacement):
    original = getattr(target, attribute)
    setattr(target, attribute, replacement)
    try:
        yield
    finally:
        setattr(target, attribute, original)


def _head_slice_rope():
    """`apply_rotary_pos_emb` variant that takes the table head, not the tail.

    Upstream (`x_transformers.apply_rotary_pos_emb`) uses `freqs[:, -seq_len:]`,
    which puts the last `key_len` absolute positions on the concatenated key.
    A graph that froze the wrong slice, or aligned positions from zero, would
    behave like this.  Used only as a falsification control.
    """
    from x_transformers.x_transformers import rotate_half

    def apply(t, freqs, scale=1, inverse=False):
        rot_dim, seq_len, orig_dtype = freqs.shape[-1], t.shape[-2], t.dtype
        freqs = freqs[:, :seq_len, :]
        if torch.is_tensor(scale):
            scale = scale[:, :seq_len, :]
        if t.ndim == 4 and freqs.ndim == 3:
            freqs = freqs.unsqueeze(1)
            if torch.is_tensor(scale):
                scale = scale.unsqueeze(1)
        t_rot, t_unrot = t[..., :rot_dim], t[..., rot_dim:]
        cos, sin = freqs.cos() * scale, freqs.sin() * scale
        sin = -sin if inverse else sin
        t_rot = (t_rot * cos) + (rotate_half(t_rot) * sin)
        return torch.cat((t_rot, t_unrot), dim=-1).type(orig_dtype)

    return apply


def _all_visible_mask(self, seq_len, device):
    return torch.ones(seq_len, seq_len, dtype=torch.bool, device=device)


def validate_preset(preset: str, graph_path: Path, seed: int = 20261216) -> dict:
    model = EXPORT.load_streaming_dit(preset)
    EXPORT.set_native_rms_norm(model, True)
    session = ort.InferenceSession(
        str(graph_path), providers=["CPUExecutionProvider"]
    )
    if session.get_providers() != ["CPUExecutionProvider"]:
        raise RuntimeError(f"{preset}: unexpected ORT providers {session.get_providers()}")
    session_inputs = {value.name for value in session.get_inputs()}
    missing = sorted(set(BASE_INPUTS + CACHE_INPUTS) - session_inputs)
    if missing:
        raise RuntimeError(f"{preset}: graph is missing inputs {missing}")

    records = []
    for cache_len, offset, note in case_matrix(preset):
        for stage in range(len(STAGES)):
            feed = case_inputs(preset, cache_len, offset, stage, seed)
            reference = torch_reference(model, feed)
            actual = run_graph(session, feed)
            record = compare_all(
                reference, actual, f"{preset} len={cache_len} offset={offset} {note} stage={stage}"
            )
            record["cache_len"] = cache_len
            record["offset"] = offset
            record["stage"] = stage
            record["note"] = note
            record["output_lengths"] = [list(np.shape(tensor))[2] for tensor in actual[1::2]]
            records.append(record)

    # Cold start: zero-length cache must reproduce upstream's `kv_cache=None`.
    cold_feed = case_inputs(preset, 0, 0, 0, seed)
    none_reference = torch_reference_none(model, cold_feed)
    empty_reference = torch_reference(model, cold_feed)
    cold_graph = run_graph(session, cold_feed)
    cold_none = compare_all(none_reference, empty_reference, f"{preset} none-vs-empty torch")
    cold_graph_vs_none = compare_all(none_reference, cold_graph, f"{preset} none-vs-empty graph")

    # Controls.
    # (a) Offset gauge invariance.  RoPE rotates both queries and keys with the
    # same table and takes the table tail, so a uniform offset shift leaves every
    # query-key relative distance unchanged and the model output is invariant
    # (up to numerical noise).  This is a property of the upstream model, NOT
    # evidence about the graph; RoPE alignment is checked by (b) and structurally
    # by the graph inspection.
    base = case_inputs(preset, max(PRESETS[preset]["caps"]), 204, 0, seed)
    shifted = dict(base)
    shifted["offset"] = torch.tensor(208, dtype=torch.int64)
    base_ref = torch_reference(model, base)
    shift_ref = torch_reference(model, shifted)
    base_graph = run_graph(session, base)
    shift_graph = run_graph(session, shifted)
    gauge = {
        "torch_velocity_max_abs_delta": float(
            np.abs(np.asarray(base_ref[0]) - np.asarray(shift_ref[0])).max()
        ),
        "graph_velocity_max_abs_delta": float(
            np.abs(np.asarray(base_graph[0]) - np.asarray(shift_graph[0])).max()
        ),
    }

    # (b) Wrong RoPE alignment: slice the frequency-table head instead of the
    # tail.  On this long-table case (`offset=204`) the two differ, so a graph
    # that aligned positions from zero would disagree loudly.
    runtime_modules = sys.modules["src.modules"]
    with patched(runtime_modules, "apply_rotary_pos_emb", _head_slice_rope()):
        rope_wrong_ref = torch_reference(model, base)
    rope_control = compare_all(rope_wrong_ref, base_graph, f"{preset} head-rope control")

    # (c) Disabled attention mask: makes the future block and older chunks
    # visible.  Must disagree with the graph far beyond the noise floor.
    with patched(runtime_modules.BlockAttnProcessor, "try_cached_mask", _all_visible_mask):
        mask_wrong_ref = torch_reference(model, base)
    mask_control = compare_all(mask_wrong_ref, base_graph, f"{preset} no-mask control")

    return {
        "preset": preset,
        "graph": str(graph_path),
        "inspection": EXPORT.describe_graph(graph_path),
        "records": records,
        "cold_start": {
            "torch_none_vs_empty": cold_none["worst"],
            "graph_vs_none": cold_graph_vs_none["worst"],
            "graph_output_lengths": [list(np.shape(tensor))[2] for tensor in cold_graph[1::2]],
        },
        "controls": {
            "offset_gauge_invariance": gauge,
            "head_rope_control": rope_control["worst"],
            "no_mask_control": mask_control["worst"],
        },
    }


def sequential_replay(preset: str, graph_path: Path, windows: int, seed: int = 7717) -> dict:
    """Drive N windows using only graph outputs, mirroring `_vc_step`."""
    spec = PRESETS[preset]
    chunk = spec["chunk_size"]
    cond_frames = spec["cond_frames"]
    model = EXPORT.load_streaming_dit(preset)
    EXPORT.set_native_rms_norm(model, True)
    session = ort.InferenceSession(str(graph_path), providers=["CPUExecutionProvider"])

    generator = torch.Generator().manual_seed(seed)
    spks = torch.randn(1, 256, generator=generator)
    with torch.no_grad():
        gtm_k, gtm_v = model.gtm(spks)
    cond_all = torch.randn(1, cond_frames, 256, generator=generator)

    # Two parallel streams: upstream torch and the ONNX graph.
    torch_cache = None
    graph_cache = [torch.zeros(1, 2, 0, 64) for _ in range(8)]
    noise_cache = None
    torch_offset = 0
    graph_offset = 0
    worst = {"max_abs": 0.0, "mean_abs": 0.0, "max_rel": 0.0, "where": ""}
    per_window = []

    for window in range(windows):
        x = torch.randn(1, cond_frames, 80, generator=generator)
        if noise_cache is not None:
            x[:, : spec["block_size"], :] = noise_cache
        noise_cache = x[:, -spec["block_size"] :, :].clone()

        # --- upstream torch -------------------------------------------------
        torch_velocity = []
        torch_cache_now = torch_cache
        x_torch = x.clone()
        with torch.no_grad():
            for stage in range(len(STAGES)):
                t_val, r_val = STAGES[stage]
                velocity, produced = model(
                    x_torch,
                    torch.tensor([t_val]),
                    torch.tensor([r_val]),
                    cache=None,
                    cond=cond_all,
                    spks=spks,
                    offset=torch.tensor(torch_offset, dtype=torch.int64),
                    is_inference=True,
                    kv_cache=torch_cache_now,
                    gtm_kv=(gtm_k, gtm_v),
                )
                torch_velocity.append(velocity)
                x_torch = x_torch - (1.0 / len(STAGES)) * velocity
        torch_cache = produced
        torch_offset += chunk

        # --- ONNX graph -----------------------------------------------------
        graph_velocity = []
        graph_cache_now = [
            graph_cache[index].clone() for index in range(len(CACHE_INPUTS))
        ]
        x_graph = x.clone()
        for stage in range(len(STAGES)):
            t_val, r_val = STAGES[stage]
            feed = {
                "x": x_graph,
                "t": torch.tensor([t_val]),
                "r": torch.tensor([r_val]),
                "cond": cond_all,
                "spks": spks,
                "gtm_k": gtm_k,
                "gtm_v": gtm_v,
                "offset": torch.tensor(graph_offset, dtype=torch.int64),
            }
            for index, name in enumerate(CACHE_INPUTS):
                feed[name] = graph_cache_now[index]
            outputs = run_graph(session, feed)
            graph_velocity.append(torch.from_numpy(outputs[0]))
            x_graph = x_graph - (1.0 / len(STAGES)) * graph_velocity[-1]
            if stage == len(STAGES) - 1:
                graph_cache = [torch.from_numpy(outputs[1 + index]) for index in range(len(CACHE_OUTPUTS))]
        graph_offset += chunk

        for stage in range(len(STAGES)):
            entry = stats(torch_velocity[stage], graph_velocity[stage])
            if entry["max_abs"] > worst["max_abs"]:
                worst = {
                    "max_abs": entry["max_abs"],
                    "mean_abs": entry["mean_abs"],
                    "max_rel": entry["max_rel"],
                    "where": f"window {window} stage {stage} velocity",
                }
        # Cache transport: the graph's persisted cache must equal upstream's.
        torch_flat = []
        for key, value in torch_cache:
            torch_flat.extend([key, value])
        cache_entry = compare_all(
            torch_flat, [tensor.numpy() for tensor in graph_cache],
            f"{preset} window {window} cache",
        )
        if cache_entry["worst"]["max_abs"] > worst["max_abs"]:
            worst = cache_entry["worst"]
        per_window.append(
            {
                "window": window,
                "offset": torch_offset - chunk,
                "velocity_max_abs": max(
                    stats(torch_velocity[stage], graph_velocity[stage])["max_abs"]
                    for stage in range(len(STAGES))
                ),
                "cache_max_abs": cache_entry["worst"]["max_abs"],
                "cache_lengths": [
                    int(tensor.shape[2]) for tensor in graph_cache[::2]
                ],
            }
        )

    return {
        "preset": preset,
        "windows": windows,
        "worst": worst,
        "per_window": per_window,
        "final_cache_lengths": [int(tensor.shape[2]) for tensor in graph_cache[::2]],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=["40ms", "120ms", "both"], default="both")
    parser.add_argument("--graph-dir", type=Path, default=ROOT / "assets" / "onnx")
    parser.add_argument("--tag", default="v2")
    parser.add_argument("--windows", type=int, default=8)
    parser.add_argument("--report-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    import onnx  # noqa: PLC0415

    presets = ["40ms", "120ms"] if args.preset == "both" else [args.preset]
    report = {}
    exit_code = 0
    for preset in presets:
        graph_path = args.graph_dir / f"dit_{preset}_cache_{args.tag}.onnx"
        if not graph_path.exists():
            raise SystemExit(f"missing graph {graph_path}; run the exporter first")
        started = time.time()

        # Structural inspection + ONNX checker + unsupported-op scan.
        graph_model = onnx.load(str(graph_path))
        ops = {node.op_type for node in graph_model.graph.node}
        unsupported = []
        for op in sorted(ops):
            try:
                onnx.defs.get_schema(op, max_inclusive_version=17)
            except onnx.defs.SchemaError:
                unsupported.append(op)
        if unsupported:
            raise RuntimeError(f"{preset}: unsupported ops {unsupported}")

        result = validate_preset(preset, graph_path)
        EXPORT.assert_contract(result["inspection"], preset)
        result["unsupported_ops"] = unsupported
        result["sequential"] = sequential_replay(
            preset, graph_path, windows=args.windows
        )
        result["elapsed_seconds"] = round(time.time() - started, 2)
        report[preset] = result

        worst_matrix = max(record["worst"]["max_abs"] for record in result["records"])
        worst_seq = result["sequential"]["worst"]["max_abs"]
        controls = result["controls"]
        cold = result["cold_start"]
        parity_ok = (
            worst_matrix <= PARITY_MAX_ABS_TOL
            and worst_seq <= PARITY_MAX_ABS_TOL
            and cold["torch_none_vs_empty"]["max_abs"] <= PARITY_MAX_ABS_TOL
            and cold["graph_vs_none"]["max_abs"] <= PARITY_MAX_ABS_TOL
        )
        controls_ok = (
            controls["head_rope_control"]["max_abs"] >= CONTROL_MIN_MAX_ABS
            and controls["no_mask_control"]["max_abs"] >= CONTROL_MIN_MAX_ABS
        )
        result["verdict"] = {
            "parity_ok": parity_ok,
            "controls_ok": controls_ok,
            "parity_max_abs_tol": PARITY_MAX_ABS_TOL,
            "control_min_max_abs": CONTROL_MIN_MAX_ABS,
        }
        if not (parity_ok and controls_ok):
            exit_code = 1
        info = result["inspection"]
        print(f"\n[{preset}] {graph_path.name}")
        print(
            f"  graph                 : opset={info['opset'][0]['version']} "
            f"nodes={info['node_count']} initializers={info['initializer_count']} "
            f"({info['initializer_bytes']:,} B) unsupported={unsupported}"
        )
        print(
            f"  structural            : trim={len(info['trim_slices'])} "
            f"cap={len(info['cap_slices'])} mask_ranges={len(info['mask_ranges'])} "
            f"rope_ranges={len(info['rope_ranges'])} "
            f"frozen_cache_dims={info['frozen_cache_dims']}"
        )
        print(f"  matrix cases          : {len(result['records'])}")
        worst_norm = max(
            record["worst"]["max_abs_over_ref_max"] for record in result["records"]
        )
        print(f"  worst max_abs (matrix): {worst_matrix:.3e} (normalized {worst_norm:.3e})")
        print(f"  sequential windows    : {result['sequential']['windows']}")
        print(f"  sequential worst      : {worst_seq:.3e} ({result['sequential']['worst']['where']})")
        print(
            "  cold none-vs-empty torch max_abs : "
            f"{cold['torch_none_vs_empty']['max_abs']:.3e}"
        )
        print(
            "  cold graph-vs-none max_abs       : "
            f"{cold['graph_vs_none']['max_abs']:.3e}"
        )
        print(
            "  offset gauge invariance (torch/graph): "
            f"{controls['offset_gauge_invariance']['torch_velocity_max_abs_delta']:.3e} / "
            f"{controls['offset_gauge_invariance']['graph_velocity_max_abs_delta']:.3e}"
        )
        print(
            "  control head-RoPE max_abs   : "
            f"{controls['head_rope_control']['max_abs']:.3e}"
        )
        print(
            "  control no-mask max_abs     : "
            f"{controls['no_mask_control']['max_abs']:.3e}"
        )
        print(f"  parity_ok={parity_ok} controls_ok={controls_ok}")

    if args.report_dir is not None:
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        out_dir = args.report_dir / stamp
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "parity.json"
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\n[validate] report written to {path}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
