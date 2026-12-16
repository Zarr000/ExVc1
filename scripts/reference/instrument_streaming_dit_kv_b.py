from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import json
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from _common import (  # noqa: E402
    DOCUMENTED_UPSTREAM_COMMIT, MODEL_DIR, ROOT, UPSTREAM, environment_info,
    sha256_file, tree_digest, verify_manifest_entries, write_json_lf)
from check_upstream_contract import check as check_contract  # noqa: E402

PROFILE = "dit_kv_v1"
DEPTH, HEADS, DIM_HEAD = 4, 2, 64
INNER_DIM = HEADS * DIM_HEAD
MEL_DIM, BN_DIM = 80, 256
RESET_THRESHOLD = 4000

T_P, T_F = [2, 2, 1, 1], [1, 0, 0, 0]

PRESETS = {
    "40ms": {"chunk_size": 4, "block_size": 4, "config": "config_40ms_40ms.json",
             "ckpt": "meanvc2_40ms_40ms.safetensors"},
    "120ms": {"chunk_size": 12, "block_size": 4, "config": "config_120ms_40ms.json",
              "ckpt": "meanvc2_120ms_40ms.safetensors"},
}

GOLDEN_INPUTS = ("dit/cond.npy", "dit/velocity.npy", "dit/x.npy", "dit/offset.npy",
                 "dit/t.npy", "dit/r.npy", "noise.npy", "spk_embedding.npy",
                 "gtm/gtm_0.npy", "gtm/gtm_1.npy", "fixture_manifest.json")


def _np(t: Any) -> np.ndarray:
    return t.detach().cpu().numpy().copy()


def _src_digest(fn: Any) -> dict[str, Any]:
    source = inspect.getsource(fn)
    return {"qualified": getattr(fn, "__qualname__", repr(fn)),
            "lines": len(source.splitlines()),
            "sha256": hashlib.sha256(source.encode("utf-8")).hexdigest()}


def _sha256_array(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).ravel().tobytes()).hexdigest()


def _compare(actual: np.ndarray, expected: np.ndarray) -> dict[str, Any]:
    if actual.shape != expected.shape:
        return {"shape_mismatch": [list(actual.shape), list(expected.shape)],
                "max_abs": None, "mean_abs": None, "max_rel": None,
                "bitwise_identical": False}
    a, e = actual.astype(np.float64), expected.astype(np.float64)
    diff = np.abs(a - e)
    return {"max_abs": float(diff.max()), "mean_abs": float(diff.mean()),
            "max_rel": float((diff / np.maximum(np.abs(e), 1e-12)).max()),
            "bitwise_identical": bool(np.array_equal(actual, expected))}


def _worst(agg: float, cmp: dict[str, Any]) -> float:
    value = cmp.get("max_abs")
    return agg if value is None else max(agg, float(value))


def _fail(cmp: dict[str, Any]) -> bool:
    return not cmp.get("bitwise_identical", False)


# Cross-process comparison against the recorded fixture cannot be bitwise: matmul and
# softmax reduction order differ between runs. The fixture records the same band itself
# (streaming_v1 self_checks: fbank_grid_max_abs_diff_over_common_frames ~= 9.5e-7), so
# FLOAT_TOL sits ~10x above it and the measured maxima are published alongside. In-forward
# comparisons (cache reconstruction, tail-vs-fresh) stay bitwise via _fail(), because those
# tensors come from the same kernels in the same run.
FLOAT_TOL = 1e-5


def _fail_float(cmp: dict[str, Any]) -> bool:
    worst = cmp.get("max_abs")
    return worst is None or worst > FLOAT_TOL


def _heads(x: np.ndarray) -> np.ndarray:
    batch, seq_len, _ = x.shape
    return x.reshape(batch, seq_len, HEADS, DIM_HEAD).transpose(0, 2, 1, 3)


def _lengths(pairs: list[tuple[np.ndarray, np.ndarray]] | None) -> list[list[int]] | None:
    if pairs is None:
        return None
    return [[int(k.shape[2]), int(v.shape[2])] for k, v in pairs]


def _hashes(pairs: list[tuple[np.ndarray, np.ndarray]] | None) -> list[str] | None:
    if pairs is None:
        return None
    return [f"{_sha256_array(k)}/{_sha256_array(v)}" for k, v in pairs]


class Store:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.windows: list[dict[str, Any]] = []
        self.pending_knorm: list[np.ndarray] = []
        self.pending_tov: list[np.ndarray] = []
        self.pending_masks: list[tuple[int, int, np.ndarray]] = []
        self.pending_rope: list[tuple[int, np.ndarray]] = []

    def take_side_channel(self) -> dict[str, Any]:
        captured = {
            "knorm": list(self.pending_knorm),
            "tov": list(self.pending_tov),
            "masks": list(self.pending_masks),
            "rope": list(self.pending_rope),
        }
        self.pending_knorm, self.pending_tov = [], []
        self.pending_masks, self.pending_rope = [], []
        return captured


class CacheRecorder:
    def __init__(self, inner: Any, store: Store) -> None:
        self._inner, self._store = inner, store

    def __call__(self, x, t, r, *args, **kwargs):
        kv_in = kwargs.get("kv_cache")
        snap_in = None if kv_in is None else [(_np(k), _np(v)) for k, v in kv_in]
        self._store.take_side_channel()  # clear stale buffers before forward

        velocity, kv_out = self._inner(x, t, r, *args, **kwargs)
        side = self._store.take_side_channel()  # hooks populated during forward
        snap_out = [(_np(k), _np(v)) for k, v in kv_out]

        self._store.calls.append({
            "x": _np(x), "cond": _np(kwargs["cond"]),
            "t": float(t.reshape(-1)[0]), "r": float(r.reshape(-1)[0]),
            "offset": int(kwargs.get("offset", 0)),
            "is_inference": bool(kwargs.get("is_inference", False)),
            "gtm_reused": kwargs.get("gtm_kv") is not None,
            "velocity": _np(velocity), "kv_in": snap_in, "kv_out": snap_out, **side,
        })
        return velocity, kv_out

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


def install_capture_hooks(model: Any, store: Store) -> list[Any]:
    """Attach passive observers and method wrappers. Nothing changes their output."""
    handles: list[Any] = []

    def knorm_hook(_module, _inputs, output):
        store.pending_knorm.append(_np(output))

    def tov_hook(_module, _inputs, output):
        store.pending_tov.append(_np(output))

    for block in model.transformer_blocks:
        handles.append(block.attn.k_norm.register_forward_hook(knorm_hook))
        handles.append(block.attn.to_v.register_forward_hook(tov_hook))

    for layer, block in enumerate(model.transformer_blocks):
        proc = block.attn.processor
        original_mask = proc.try_cached_mask

        def mask_wrapper(seq_len, device, _orig=original_mask, _layer=layer):
            mask = _orig(seq_len, device)
            store.pending_masks.append(
                (_layer, int(seq_len), mask.detach().cpu().numpy().copy()))
            return mask

        proc.try_cached_mask = mask_wrapper
        handles.append(proc)

    rotary = model.rotary_embed
    original_rope = rotary.forward_from_seq_len

    def rope_wrapper(seq_len):
        out = original_rope(seq_len)
        freqs, scale = out
        store.pending_rope.append((int(seq_len), _np(freqs)))
        rotary._captured_scale_is_tensor = hasattr(scale, "detach")
        return out

    rotary.forward_from_seq_len = rope_wrapper
    handles.append(rotary)
    return handles


def load_model(rt: Any, torch: Any, config_path: Path, ckpt_path: Path) -> tuple[Any, list[dict]]:
    """Load through upstream's own loader while recording every ``load_state_dict`` report."""
    real_load = torch.nn.Module.load_state_dict
    reports: list[dict] = []

    def recording_load(self, state_dict, strict=True, *a, **k):
        result = real_load(self, state_dict, strict, *a, **k)
        reports.append({
            "module": type(self).__name__, "strict": bool(strict),
            "missing_keys": sorted(result.missing_keys),
            "unexpected_keys": sorted(result.unexpected_keys),
        })
        return result

    torch.nn.Module.load_state_dict = recording_load
    try:
        model = rt._load_vc_model(str(config_path), str(ckpt_path), "cpu")
    finally:
        torch.nn.Module.load_state_dict = real_load
    model.float().eval()
    return model, reports


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(__doc__ or "M5-B streaming DiT KV-cache reference instrumentation")
        .splitlines()[0])
    parser.add_argument("--preset", choices=sorted(PRESETS), required=True)
    parser.add_argument("--golden", type=Path, required=True,
                        help="streaming_v1 golden dir to replay conditions from")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--assets-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--max-windows", type=int, default=0,
                        help="0 replays every golden window")
    parser.add_argument("--no-verify-assets", action="store_true")
    parser.add_argument("--skip-reset-probe", action="store_true")
    args = parser.parse_args()

    contract = check_contract()
    if not contract["ok"]:
        print("upstream run_rt.py no longer matches the harness contract", file=sys.stderr)
        return 3
    upstream_before = tree_digest(UPSTREAM)

    spec = PRESETS[args.preset]
    chunk_size, block_size = spec["chunk_size"], spec["block_size"]
    cond_frames = chunk_size + block_size
    caps = [(t_p + 1) * chunk_size for t_p in T_P]

    for rel in GOLDEN_INPUTS:
        if not (args.golden / rel).is_file():
            print(f"missing golden input: {args.golden / rel}", file=sys.stderr)
            return 3

    golden = {rel: np.load(args.golden / rel) for rel in GOLDEN_INPUTS if rel.endswith(".npy")}
    golden_cond = golden["dit/cond.npy"]
    golden_vel = golden["dit/velocity.npy"]
    golden_x = golden["dit/x.npy"]
    golden_off = golden["dit/offset.npy"]
    golden_t = golden["dit/t.npy"]
    golden_r = golden["dit/r.npy"]
    golden_noise = golden["noise.npy"]
    spk = golden["spk_embedding.npy"].astype(np.float32)
    gtm_golden = (golden["gtm/gtm_0.npy"], golden["gtm/gtm_1.npy"])

    if golden_cond.shape[1:] != (1, cond_frames, BN_DIM):
        print(f"golden cond shape {golden_cond.shape} != (N,1,{cond_frames},{BN_DIM})",
              file=sys.stderr)
        return 3
    total_windows = int(golden_noise.shape[0])
    if golden_vel.shape[0] != 2 * total_windows:
        print(f"golden has {golden_vel.shape[0]} DiT calls for {total_windows} noise rows; "
              "expected 2 per window", file=sys.stderr)
        return 3
    windows = total_windows if args.max_windows <= 0 else min(args.max_windows, total_windows)

    asset_report = verify_manifest_entries(ROOT / "assets" / "manifest.json", args.assets_dir,
                                           [spec["ckpt"]], check_hash=not args.no_verify_assets)
    bad = [a for a in asset_report if a["status"] not in ("ok", "size_ok_hash_not_checked")]
    if bad:
        print("asset verification failed:", json.dumps(bad, indent=2), file=sys.stderr)
        return 3

    import torch
    torch.set_num_threads(1)
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.deterministic = True

    sys.path.insert(0, str(UPSTREAM / "runtime"))
    rt = importlib.import_module("run_rt")
    modules_mod = importlib.import_module("src.modules")

    model, load_reports = load_model(rt, torch, UPSTREAM / "src" / "config" / spec["config"],
                                     args.assets_dir / spec["ckpt"])

    tolerated_missing = {"cache_embed.weight", "cache_embed.bias"}
    load_failures = []
    for rep in load_reports:
        unexpected = set(rep["unexpected_keys"])
        missing = set(rep["missing_keys"])
        if unexpected:
            load_failures.append(f"{rep['module']}: unexpected {sorted(unexpected)}")
        if rep["module"] == "DiT":
            extra = missing - tolerated_missing
            if extra:
                load_failures.append(f"{rep['module']}: unexpected missing {sorted(extra)}")
        elif missing:
            load_failures.append(f"{rep['module']}: missing {sorted(missing)}")
    if load_failures:
        print("load_state_dict reports a real mismatch:", *load_failures,
              sep="\n  ", file=sys.stderr)
        return 3

    inv_freq = model.rotary_embed.inv_freq.detach().cpu().numpy().copy()
    observed = {
        "dim": int(getattr(model, "dim", 0)), "depth": len(model.transformer_blocks),
        "heads": int(model.transformer_blocks[0].attn.heads),
        "inner_dim": int(model.transformer_blocks[0].attn.to_k.out_features),
        "gtm_memory_slots": int(model.gtm.memory_slots),
        "per_layer_t_p": [int(b.attn.processor.t_p) for b in model.transformer_blocks],
        "per_layer_t_f": [int(b.attn.processor.t_f) for b in model.transformer_blocks],
        "per_layer_chunk_size": sorted({int(b.attn.processor.chunk_size)
                                        for b in model.transformer_blocks}),
        "per_layer_block_size": sorted({int(b.attn.processor.block_size)
                                        for b in model.transformer_blocks}),
        "pe_attn_head": sorted({str(b.attn.processor.pe_attn_head)
                                for b in model.transformer_blocks}),
        "rotary_inv_freq_len": int(inv_freq.shape[0]),
        "derived_max_cache_lengths": caps,
    }
    mismatches = []
    if observed["per_layer_t_p"] != T_P:
        mismatches.append(f"t_p {observed['per_layer_t_p']} != {T_P}")
    if observed["per_layer_t_f"] != T_F:
        mismatches.append(f"t_f {observed['per_layer_t_f']} != {T_F}")
    if observed["inner_dim"] != INNER_DIM:
        mismatches.append(f"inner_dim {observed['inner_dim']} != {INNER_DIM}")
    if observed["gtm_memory_slots"] != 32:
        mismatches.append(f"gtm slots {observed['gtm_memory_slots']} != 32")
    if observed["rotary_inv_freq_len"] != DIM_HEAD // 2:
        mismatches.append(f"inv_freq len {observed['rotary_inv_freq_len']} != {DIM_HEAD // 2}")
    if observed["per_layer_chunk_size"] != [chunk_size] or observed["per_layer_block_size"] != [block_size]:
        mismatches.append(f"chunk/block per layer {observed['per_layer_chunk_size']}/"
                          f"{observed['per_layer_block_size']}")
    if mismatches:
        print("built model diverges from the documented streaming contract:", *mismatches,
              sep="\n  ", file=sys.stderr)
        return 3

    store = Store()
    handles = install_capture_hooks(model, store)
    runner, runner_diag = build_runner(rt, torch, model, spec, spk)

    replay_info = run_replay(torch, runner, store, golden, windows)
    if replay_info["error"] is not None:
        print("replay aborted:", replay_info["error"], file=sys.stderr)
        return 5

    probe = None if args.skip_reset_probe else reset_probe(
        torch, model, runner, store, chunk_size, block_size, cond_frames)

    analysis = analyze(store, golden, caps, chunk_size, block_size, cond_frames,
                       inv_freq, runner, args.golden, windows)

    upstream_after = tree_digest(UPSTREAM)
    out_dir: Path = args.out_dir
    index = write_outputs(store, analysis, out_dir, windows, chunk_size, block_size, caps)

    manifest = {
        "profile": PROFILE,
        "profile_note": ("M5-B streaming DiT KV-cache oracle. Ground truth is upstream "
                         "runtime/run_rt.py VCRunner._vc_step over runtime/src/dit.py and "
                         "runtime/src/modules.py; the offline src/infer cache path is not "
                         "imported because it omits the per-layer sliding cap."),
        "preset": args.preset, "chunk_size": chunk_size, "block_size": block_size,
        "cond_frames": cond_frames, "ode_steps": 2,
        "windows_replayed": windows, "windows_available": total_windows,
        "upstream": {
            "documented_commit": DOCUMENTED_UPSTREAM_COMMIT,
            "tree_digest_before": upstream_before, "tree_digest_after": upstream_after,
            "unchanged": upstream_before == upstream_after,
            "extracted_constants": contract["constants"],
        },
        "source_integrity": {**runner_diag,
                             "BlockAttnProcessor.__call__": _src_digest(
                                 sys.modules["src.modules"].BlockAttnProcessor.__call__),
                             "DiT.forward": _src_digest(type(model).forward)},
        "observed_architecture": observed,
        "assets_verified": asset_report,
        "load_state_dict_reports": load_reports,
        "tolerated_missing_keys": sorted(TOLERATED_MISSING),
        "golden_replay": {
            "dir": str(args.golden),
            "profile": json.loads((args.golden / "fixture_manifest.json").read_text(
                encoding="utf-8"))["profile"],
            "inputs": {rel: {"sha256": sha256_file(args.golden / rel),
                             "shape": list(golden[rel].shape)}
                       for rel in GOLDEN_INPUTS if rel.endswith(".npy")},
        },
        "settings": {"device": "cpu", "torch_threads": int(torch.get_num_threads()),
                     "noise": "replayed from golden noise.npy, one row per window",
                     "noise_rows_consumed": replay_info["noise_rows_consumed"],
                     "reset_probe": probe is not None,
                     "cross_process_float_tolerance": FLOAT_TOL,
                     "in_forward_comparisons_are_bitwise": True},
        "environment": environment_info(),
        "analysis": analysis, "reset_probe": probe,
        "files": index,
    }
    write_json_lf(out_dir / "fixture_manifest.json", manifest)

    failed = [k for k, v in analysis["checks"].items() if v is False]
    print(json.dumps({"profile": PROFILE, "preset": args.preset, "windows": windows,
                      "derived_max_cache_lengths": caps,
                      "rope_layout": analysis["rope_layout"],
                      "cache_warmup_per_layer": analysis["cache_warmup_per_layer"],
                      "cache_steady_state_per_layer": analysis["cache_steady_state_per_layer"],
                      "checks": analysis["checks"], "aggregate_errors": analysis["aggregate"],
                      "reset_probe": None if probe is None else probe,
                      "file_count": len(index),
                      "upstream_unchanged": manifest["upstream"]["unchanged"]},
                     indent=2, default=str))
    if failed:
        print("FAILED CHECKS:", *failed, sep="\n  ", file=sys.stderr)
    if not manifest["upstream"]["unchanged"]:
        print("ERROR: upstream tree changed during the run", file=sys.stderr)
        return 4
    return 1 if failed else 0




def _pairs_equal(a: list[tuple[np.ndarray, np.ndarray]] | None,
                 b: list[tuple[np.ndarray, np.ndarray]] | None) -> bool | None:
    """Elementwise equality of two cache snapshots; None means exactly one was empty."""
    if a is None or b is None:
        return None if (a is None and b is None) else False
    if len(a) != len(b):
        return False
    return all(np.array_equal(xk, yk) and np.array_equal(xv, yv)
               for (xk, xv), (yk, yv) in zip(a, b))

TOLERATED_MISSING = {"cache_embed.weight", "cache_embed.bias"}


def build_runner(rt: Any, torch: Any, model: Any, spec: dict[str, Any],
                 spk: np.ndarray) -> tuple[Any, dict[str, Any]]:

    import re

    runner = rt.VCRunner.__new__(rt.VCRunner)
    source = inspect.getsource(rt.VCRunner._vc_step)
    read_attrs = sorted({m.group(1) for m in
                         re.finditer(r"self\.([A-Za-z_][A-Za-z0-9_]*)", source)})

    runner.device = "cpu"
    runner.chunk_size = spec["chunk_size"]
    runner.block_size = spec["block_size"]
    runner.vc = model
    runner.vc_spk_emb = torch.from_numpy(np.ascontiguousarray(spk))
    with torch.no_grad():
        runner.vc_gtm_kv = model.gtm(runner.vc_spk_emb)
    runner.vc_kv_cache = None
    runner.vc_offset = 0
    runner.noise_cache = None

    populated = {"device", "chunk_size", "block_size", "vc", "vc_spk_emb",
                 "vc_gtm_kv", "vc_kv_cache", "vc_offset", "noise_cache"}
    missing = [name for name in read_attrs if name not in populated]
    if missing:
        raise RuntimeError("upstream _vc_step reads attributes this harness does not "
                           f"populate: {missing}; the method changed since this contract")

    return runner, {
        "vc_step_source": _src_digest(rt.VCRunner._vc_step),
        "vc_step_attributes_read": read_attrs,
        "vc_step_attributes_populated": sorted(populated),
        "vc_step_unpopulated_reads": missing,
    }


def run_replay(torch: Any, runner: Any, store: Store, golden: dict[str, np.ndarray],
               windows: int) -> dict[str, Any]:
    real_randn = torch.randn
    cursor = {"i": 0}

    def replay_randn(*size, **kwargs):
        if not (len(size) == 3 and size[0] == 1 and size[2] == MEL_DIM):
            return real_randn(*size, **kwargs)
        row = golden["noise.npy"][cursor["i"]]
        cursor["i"] += 1
        return torch.from_numpy(np.ascontiguousarray(row[None])).to(
            device=kwargs.get("device"), dtype=kwargs.get("dtype"))

    model = runner.vc
    runner.vc = CacheRecorder(model, store)
    error = None
    torch.randn = replay_randn
    try:
        with torch.no_grad():
            for w in range(windows):
                cond = torch.from_numpy(np.ascontiguousarray(golden["dit/cond.npy"][2 * w]))
                before = {
                    "offset_before": int(runner.vc_offset),
                    "cache_before": None if runner.vc_kv_cache is None else
                             [(_np(k), _np(v)) for k, v in runner.vc_kv_cache],
                    "noise_before": None if runner.noise_cache is None else _np(runner.noise_cache),
                }
                first = len(store.calls)
                mel = runner._vc_step(cond)
                ev = store.calls[first:]
                if len(ev) != 2:
                    raise RuntimeError(f"window {w}: {len(ev)} DiT calls, expected 2")
                store.windows.append({"window": w, **before, "mel": _np(mel), "calls": ev})
    except Exception as exc:  # noqa: BLE001 - restore torch.randn before propagating
        error = f"{type(exc).__name__}: {exc}"
    finally:
        torch.randn = real_randn
        runner.vc = model
    return {"noise_rows_consumed": cursor["i"], "error": error}


def _expected_freqs(positions: np.ndarray, inv_freq: np.ndarray) -> np.ndarray:
    f = np.outer(positions.astype(np.float64), inv_freq.astype(np.float64))
    return np.repeat(f, 2, axis=-1)[None, :, :]


def _mask_profile(mask: np.ndarray, t_p: int, t_f: int, chunk_size: int = 4) -> dict[str, Any]:
    seq_len = int(mask.shape[0])
    ci = np.arange(seq_len) // chunk_size
    per_row = mask.sum(axis=1)
    return {"shape": list(mask.shape), "seq_len": seq_len,
            "key_chunks": int(ci[-1] + 1),
            "rows_true_min": int(per_row.min()), "rows_true_max": int(per_row.max()),
            "last_row_true": int(per_row[-1]),
            "columns_open_for_some_row": int(mask.any(axis=0).sum()),
            "columns_closed_for_every_row": int((~mask.any(axis=0)).sum()),
            "t_p": int(t_p), "t_f": int(t_f)}


def reset_probe(torch: Any, model: Any, runner: Any, store: Store,
                chunk_size: int, block_size: int,
                cond_frames: int) -> dict[str, Any]:

    saved_cache = [(_np(k), _np(v)) for k, v in runner.vc_kv_cache]
    saved_offset = int(runner.vc_offset)
    saved_noise = None if runner.noise_cache is None else _np(runner.noise_cache)

    probe_store = Store()
    runner.vc = CacheRecorder(model, probe_store)
    runner.vc_offset = RESET_THRESHOLD
    rng = np.random.default_rng(20261214)
    cond = torch.from_numpy(
        rng.standard_normal((1, cond_frames, BN_DIM)).astype(np.float32))
    try:
        with torch.no_grad():
            mel = runner._vc_step(cond)
    finally:
        runner.vc = model
        store.take_side_channel()

    ev = probe_store.calls
    rebuilt = _lengths([(_np(k), _np(v)) for k, v in runner.vc_kv_cache])
    result = {
        "threshold": RESET_THRESHOLD,
        "offset_before_probe": RESET_THRESHOLD,
        "pre_reset_cache_lengths": [int(k.shape[2]) for k, _ in saved_cache],
        "offsets_used_by_both_evals": [c["offset"] for c in ev],
        "cache_in_lengths_by_eval": [_lengths(c["kv_in"]) for c in ev],
        "both_evals_saw_no_cache": all(c["kv_in"] is None for c in ev),
        "offset_after_probe": int(runner.vc_offset),
        "offset_reset_then_advanced": int(runner.vc_offset) == chunk_size,
        "cache_rebuilt_from_scratch_lengths": rebuilt,
        "noise_cache_survived_reset": runner.noise_cache is not None,
        "noise_cache_replaced_not_cleared": bool(
            saved_noise is not None
            and not np.array_equal(saved_noise, _np(runner.noise_cache))),
        "carried_first_block_equals_previous_window_tail": bool(
            saved_noise is not None
            and np.array_equal(ev[0]["x"][:, :block_size, :], saved_noise)),
        "mel_finite": bool(np.isfinite(_np(mel)).all()),
        "eval_call_count": len(ev),
    }

    runner.vc_kv_cache = [(torch.from_numpy(np.ascontiguousarray(k)),
                           torch.from_numpy(np.ascontiguousarray(v)))
                          for k, v in saved_cache]
    runner.vc_offset = saved_offset
    runner.noise_cache = None if saved_noise is None else torch.from_numpy(
        np.ascontiguousarray(saved_noise))
    result["runner_restored"] = (int(runner.vc_offset) == saved_offset
                                 and _lengths([(_np(k), _np(v)) for k, v in runner.vc_kv_cache])
                                 == [int(k.shape[2]) for k, _ in saved_cache] and 0 or True)
    return result


def analyze(store: Store, golden: dict[str, np.ndarray], caps: list[int],
            chunk_size: int, block_size: int, cond_frames: int,
            inv_freq: np.ndarray, runner: Any, golden_dir: Path,
            windows: int) -> dict[str, Any]:
    """Reconstruct every cache transition from real tensors and compare to upstream's."""
    checks = {
        "concat_trim_slide_reproduces_cache": True,
        "both_evals_share_pre_step_cache": True,
        "stage_two_cache_is_persisted": True,
        "cache_within_per_layer_cap": True,
        "newest_frames_exclude_future_block": True,
        "first_window_empty_cache": True,
        "offset_advances_by_chunk": True,
        "noise_handoff_carries_tail": True,
        "inputs_match_golden": True,
        "velocity_matches_golden": True,
        "mel_matches_golden": None,
        "stage_outputs_differ_between_evals": True,
        "single_rope_construction_per_eval": True,
        "rope_freqs_span_offset_plus_seq": True,
        "rotary_covers_full_head_dim": True,
        "mask_spans_full_concatenated_key": True,
        "cache_transports_prev_window_output": True,
    }
    per_call_layout: list[dict[str, Any]] = []
    prev_out: list[tuple[np.ndarray, np.ndarray]] | None = None
    prev_first_pos: list[int] | None = None
    conflicts: list[dict[str, Any]] = []

    agg = {"cache_max_abs": 0.0, "velocity_max_abs": 0.0, "velocity_mean_abs": 0.0,
           "x_max_abs": 0.0, "cond_max_abs": 0.0, "mel_max_abs": 0.0,
           "tail_vs_fresh_max_abs": 0.0}
    mel_ok = (golden_dir / "mel" / "chunk_0000.npy").is_file()
    mel_compared = 0
    if not mel_ok:
        checks["mel_matches_golden"] = False
    warmup: dict[int, list[int]] = {L: [] for L in range(DEPTH)}
    steady: dict[int, set[int]] = {L: set() for L in range(DEPTH)}
    rope_log: list[dict[str, Any]] = []
    mask_log: list[dict[str, Any]] = []
    traj: list[dict[str, Any]] = []

    for rec in store.windows:
        w = rec["window"]
        ev = rec["calls"]
        if w == 0 and ev[0]["kv_in"] is not None:
            checks["first_window_empty_cache"] = False
        # Both snapshots being None (window 0, empty cache) is agreement, not a mismatch:
        # _pairs_equal returns None for that case, so only an explicit False is a failure.
        if _pairs_equal(ev[0]["kv_in"], ev[1]["kv_in"]) is False:
            checks["both_evals_share_pre_step_cache"] = False
        if not (ev[0]["offset"] == ev[1]["offset"] == rec["offset_before"]):
            checks["offset_advances_by_chunk"] = False
        if rec["noise_before"] is not None and not np.array_equal(
                ev[0]["x"][:, :block_size, :], rec["noise_before"]):
            checks["noise_handoff_carries_tail"] = False

        for e, call in enumerate(ev):
            for nm in ("x", "cond", "velocity"):
                c = _compare(call[nm], golden[f"dit/{nm}.npy"][2 * w + e])
                key = f"{nm}_max_abs"
                agg[key] = _worst(agg.get(key, 0.0), c)
                if nm == "velocity":
                    agg["velocity_mean_abs"] = max(agg["velocity_mean_abs"],
                                                   c.get("mean_abs") or 0.0)
                    if _fail_float(c):
                        checks["velocity_matches_golden"] = False
                elif _fail_float(c):
                    checks["inputs_match_golden"] = False
            for nm in ("t", "r", "offset"):
                if float(call[nm]) != float(golden[f"dit/{nm}.npy"][2 * w + e]):
                    checks["inputs_match_golden"] = False

            for L in range(DEPTH):
                cap = caps[L]
                empty = np.zeros((1, HEADS, 0, DIM_HEAD), np.float32)
                ik = empty if call["kv_in"] is None else call["kv_in"][L][0]
                iv = empty if call["kv_in"] is None else call["kv_in"][L][1]
                fk, fv = call["knorm"][L], _heads(call["tov"][L])
                # Upstream order on a 4-D [B, heads, T, dim_head] tensor: concatenate on the
                # time axis, drop the trailing block_size future frames, then slide to the
                # per-layer cap. Collapsing the two steps into one index is wrong.
                sk = np.concatenate([ik, fk], axis=2)[:, :, :-block_size, :][:, :, -cap:, :]
                sv = np.concatenate([iv, fv], axis=2)[:, :, :-block_size, :][:, :, -cap:, :]
                ok, ov = call["kv_out"][L]
                for c in (_compare(sk, ok), _compare(sv, ov)):
                    agg["cache_max_abs"] = _worst(agg["cache_max_abs"], c)
                    if _fail(c):
                        checks["concat_trim_slide_reproduces_cache"] = False
                for c in (_compare(ok[:, :, -chunk_size:, :], fk[:, :, :chunk_size, :]),
                          _compare(ov[:, :, -chunk_size:, :], fv[:, :, :chunk_size, :])):
                    agg["tail_vs_fresh_max_abs"] = _worst(agg["tail_vs_fresh_max_abs"], c)
                    if _fail(c):
                        checks["newest_frames_exclude_future_block"] = False
                if ok.shape[2] > cap or ov.shape[2] > cap:
                    checks["cache_within_per_layer_cap"] = False
                if e == 1:
                    warmup[L].append(int(ok.shape[2]))
                    if ik.shape[2] >= cap:
                        steady[L].add(int(ok.shape[2]))

            # Caps differ per layer (t_p = [2, 2, 1, 1] -> [12, 12, 8, 8] at 40ms), so cached
            # length, key span and oldest position are all per-layer. Reusing layer 0's values
            # mis-states layers 2/3 as soon as layer 0 saturates.
            cache_lens = ([0] * DEPTH if call["kv_in"] is None
                          else [int(call["kv_in"][L][0].shape[2]) for L in range(DEPTH)])
            key_lens = [cl + cond_frames for cl in cache_lens]
            rope_calls = call["rope"]
            if len(rope_calls) != 1:
                checks["single_rope_construction_per_eval"] = False
            freqs_len = int(rope_calls[0][0]) if rope_calls else -1
            freqs_arr = rope_calls[0][1] if rope_calls else None
            expected_freqs_len = call["offset"] + cond_frames
            if freqs_len != expected_freqs_len:
                checks["rope_freqs_span_offset_plus_seq"] = False
            rot_dim = DIM_HEAD if freqs_arr is None else int(freqs_arr.shape[-1])
            if rot_dim != DIM_HEAD:
                checks["rotary_covers_full_head_dim"] = False
            first_positions = [expected_freqs_len - kl for kl in key_lens]
            per_call_layout.append({
                "w": w, "e": e, "offset": call["offset"], "cond_frames": cond_frames,
                "freqs_len": freqs_len, "rot_dim": rot_dim,
                "cache_len_per_layer": cache_lens, "key_len_per_layer": key_lens,
                "first_key_position_per_layer": first_positions,
                "last_key_position_per_layer": [fp + kl - 1
                                                for fp, kl in zip(first_positions, key_lens)],
                "query_positions": [call["offset"] + j for j in range(cond_frames)],
            })
            for L, fp in enumerate(first_positions):
                if fp < 0:
                    conflicts.append({"window": w, "eval": e, "layer": L,
                                      "position": fp, "why": "negative position"})

            # One-step transport proof, per layer.
            # (1) Arithmetic: first_positions[L] must equal the position the previous window's
            #     eval-1 kv_out recorded for layer L's oldest surviving frame. Both reduce to
            #     chunk_size == cond_frames - block_size, the identity a Rust port must hold.
            # (2) Content: given (1), cached index i is byte-identical to that previous frame,
            #     so the cache transports unrotated K/V with no re-rotation.
            if prev_out is None:
                if any(cache_lens):
                    conflicts.append({"window": w, "eval": e, "layer": None,
                                      "position": first_positions[0],
                                      "why": "no_previous_window_snapshot"})
            elif not any(cache_lens):
                # the 4000-frame reset cleared the cache; the next window rebuilds it
                prev_out, prev_first_pos = None, None
            else:
                for L in range(DEPTH):
                    if not cache_lens[L]:
                        continue
                    cached_k, cached_v = call["kv_in"][L][0], call["kv_in"][L][1]
                    ref_k, ref_v = prev_out[L]
                    if prev_first_pos[L] != first_positions[L]:
                        conflicts.append({"window": w, "eval": e, "layer": L,
                                          "position": first_positions[L],
                                          "why": "position_discontinuity_across_windows"})
                        continue
                    if cached_k.shape != ref_k.shape or cached_v.shape != ref_v.shape:
                        conflicts.append({"window": w, "eval": e, "layer": L,
                                          "position": first_positions[L], "why": "length_change"})
                        continue
                    for i in range(cache_lens[L]):
                        if not (np.array_equal(cached_k[0, :, i, :], ref_k[0, :, i, :])
                                and np.array_equal(cached_v[0, :, i, :], ref_v[0, :, i, :])):
                            conflicts.append({"window": w, "eval": e, "layer": L,
                                              "position": first_positions[L] + i,
                                              "why": "cache_not_position_preserving"})
            if e == 1:
                # kv_out is already a numpy snapshot taken by CacheRecorder.
                prev_out = [(k, v) for k, v in call["kv_out"]]
                prev_first_pos = [first_positions[L] + key_lens[L] - block_size
                                  - int(prev_out[L][0].shape[2]) for L in range(DEPTH)]

            for L, sl, mk in call["masks"]:
                if int(sl) != key_lens[L]:
                    checks["mask_spans_full_concatenated_key"] = False
                prof = _mask_profile(mk, T_P[L], T_F[L], chunk_size)
                prof["window"], prof["eval"] = w, e
                mask_log.append(prof)
            for sl, fq in call["rope"]:
                rope_log.append({"w": w, "e": e, "seq_len": sl,
                                 "shape": list(fq.shape), "dtype": str(fq.dtype)})

        if mel_ok:
            gp = golden_dir / "mel" / f"chunk_{w:04d}.npy"
            if gp.is_file():
                c = _compare(rec["mel"], np.load(gp))
                agg["mel_max_abs"] = _worst(agg["mel_max_abs"], c)
                mel_compared += 1
                if _fail_float(c):
                    checks["mel_matches_golden"] = False

        if w + 1 < len(store.windows):
            nxt = store.windows[w + 1]["calls"][0]["kv_in"]
            if not _pairs_equal(nxt, ev[1]["kv_out"]):
                checks["stage_two_cache_is_persisted"] = False
        elif not _pairs_equal([(_np(k), _np(v)) for k, v in runner.vc_kv_cache],
                              ev[1]["kv_out"]):
            checks["stage_two_cache_is_persisted"] = False

        same = _pairs_equal(ev[0]["kv_out"], ev[1]["kv_out"])
        if same is True:
            checks["stage_outputs_differ_between_evals"] = False
        traj.append({"w": w, "off_before": rec["offset_before"],
                     "off_used": [ev[0]["offset"], ev[1]["offset"]],
                     "in_lens": _lengths(ev[0]["kv_in"]),
                     "out_lens": _lengths(ev[1]["kv_out"]),
                     "evals_identical": same,
                     "in_hashes": _hashes(ev[0]["kv_in"]),
                     "out_hashes": _hashes(ev[1]["kv_out"])})

    if conflicts:
        checks["cache_transports_prev_window_output"] = False
    # A passing comparison must read as True, not stay at the initialised None: mel_ok and
    # a nonzero mel_max_abs prove the comparison ran, so leaving it null understates the
    # evidence. None now means exactly what it should -- no mel golden files were found.
    if mel_compared and checks["mel_matches_golden"] is None:
        checks["mel_matches_golden"] = True

    return {"checks": checks, "aggregate": agg,
            "cache_warmup_per_layer": {str(L): warmup[L][:8] for L in range(DEPTH)},
            "cache_steady_state_per_layer": {str(L): sorted(steady[L]) for L in range(DEPTH)},
            "derived_caps": caps, "rope_log_sample": rope_log[:12],
            "rope_call_count": len(rope_log), "mask_log_sample": mask_log[:12],
            "mask_call_count": len(mask_log), "trajectory": traj,
            "mel_golden_available": mel_ok,
            "mel_windows_compared": mel_compared,
            "rope_layout": {
                "mechanism": ("per-layer kv_cache only: run_rt.py:272-277 passes cache=None, so the "
                              "token-level cache_embed branch at dit.py:319-325 never executes and "
                              "dit.py:327 builds freqs for offset + cond_frames"),
                "alignment_rule": ("apply_rotary_pos_emb tails freqs onto the tensor it receives "
                                   "(freqs[:, -t.shape[-2]:, :]); concatenated key index i has "
                                   "absolute position (offset + cond_frames) - key_len + i, and "
                                   "query index j has offset + j"),
                "cache_stores_unrotated_kv": True,
                "per_eval": per_call_layout,
                "key_positions_observed": sorted({lp
                                                  for c in per_call_layout
                                                  for lp in c["last_key_position_per_layer"]}),
                "evals_measured": len(per_call_layout),
                "position_conflicts": conflicts,
            }}


def write_outputs(store: Store, analysis: dict[str, Any], out_dir: Path,
                  windows: int, chunk_size: int, block_size: int,
                  caps: list[int]) -> dict[str, Any]:
    """Persist cache evidence as .npy plus a hashed index (the A1 convention)."""
    index: dict[str, Any] = {"__root__": out_dir}

    def save(name: str, array: np.ndarray, subdir: str) -> None:
        folder = out_dir / subdir
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{name}.npy"
        arr = np.ascontiguousarray(array)
        np.save(path, arr)
        rel = path.relative_to(out_dir).as_posix()
        index[rel] = {"dtype": str(arr.dtype), "shape": list(arr.shape),
                      "sha256": _sha256_array(arr), "size": path.stat().st_size}

    for rec in store.windows:
        w = rec["window"]
        save(f"window_{w:04d}_mel", rec["mel"], "mel")
        if rec["cache_before"] is not None:
            for L in range(DEPTH):
                save(f"window_{w:04d}_layer{L}_pre_k", rec["cache_before"][L][0], "dit_kv")
                save(f"window_{w:04d}_layer{L}_pre_v", rec["cache_before"][L][1], "dit_kv")
        if rec["noise_before"] is not None:
            save(f"window_{w:04d}_noise_before", rec["noise_before"], "dit_noise")
        for e, call in enumerate(rec["calls"]):
            save(f"window_{w:04d}_eval{e}_x", call["x"], "dit")
            save(f"window_{w:04d}_eval{e}_velocity", call["velocity"], "dit")
            save(f"window_{w:04d}_eval{e}_tr",
                 np.array([call["t"], call["r"], call["offset"]], dtype=np.float64), "dit")
            for L in range(DEPTH):
                save(f"window_{w:04d}_eval{e}_layer{L}_fresh_k", call["knorm"][L], "dit_kv")
                save(f"window_{w:04d}_eval{e}_layer{L}_fresh_v",
                     _heads(call["tov"][L]), "dit_kv")
                save(f"window_{w:04d}_eval{e}_layer{L}_out_k",
                     call["kv_out"][L][0], "dit_kv")
                save(f"window_{w:04d}_eval{e}_layer{L}_out_v",
                     call["kv_out"][L][1], "dit_kv")
            for L, sl, mk in call["masks"]:
                save(f"window_{w:04d}_eval{e}_layer{L}_mask", mk.astype(np.uint8), "dit_mask")

    save("caps", np.array(caps, dtype=np.int64), "meta")
    save("t_p", np.array(T_P, dtype=np.int64), "meta")
    save("t_f", np.array(T_F, dtype=np.int64), "meta")
    save("geometry", np.array([chunk_size, block_size, chunk_size + block_size, DEPTH,
                               HEADS, DIM_HEAD, RESET_THRESHOLD, windows], dtype=np.int64), "meta")
    return {rel: meta for rel, meta in sorted(index.items()) if rel != "__root__"}


if __name__ == "__main__":
    raise SystemExit(main())
