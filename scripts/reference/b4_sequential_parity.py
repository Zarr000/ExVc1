#!/usr/bin/env python3
"""Generate an independent Python streaming reference for M5-B B4 parity.

The reference is the pinned upstream runtime:

    upstream/MeanVC2/runtime/run_rt.py   VCRunner._vc_step (N=2, dt=0.5)
    upstream/MeanVC2/runtime/src/dit.py  DiT.forward(is_inference=True, ...)

The script wraps ``VCRunner.vc`` in a passive recording proxy, feeds the exact
upstream ``_vc_step`` call with deterministic synthetic conditions and supplied
noise (the same discipline as the ``streaming_v1`` reference), and writes every
pre-step cache, both ODE evaluation outputs, post-step cache, final x, emitted
mel, offset, and noise-cache state as ``.npy`` files plus a hashed manifest.

It also generates a deterministic reset-boundary scenario for both presets. The
cache/noise state is populated by a short real prefix, then the offset is seeded
to the last chunk-aligned offsets below 4000 so three real graph steps exercise:

    step immediately before reaching threshold
    step that reaches/crosses the threshold
    next step, which resets K/V and offset before snapshotting

This is a seeded boundary probe, not an organic 4000-frame stream; the manifest
records that distinction.

The Rust reference consumer is the `#[cfg(test)]` module
``crates/exvc1-decoder/src/b4_parity_tests.rs``. The Python side never imports
or consults Rust output, and all expected values are produced by the
authoritative upstream Python model.

Usage:
    .venv/Scripts/python.exe scripts/reference/b4_sequential_parity.py \
        --out-dir reports/dit_kv_v1/b4_latest --preset both --windows 8
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import inspect
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from _common import (  # noqa: E402
    DOCUMENTED_UPSTREAM_COMMIT,
    MODEL_DIR,
    ROOT,
    UPSTREAM,
    environment_info,
    sha256_file,
    tree_digest,
    verify_manifest_entries,
    write_json_lf,
)
from check_upstream_contract import check as check_contract  # noqa: E402

PROFILE = "dit_b4_v1"
DEPTH, HEADS, DIM_HEAD = 4, 2, 64
MEL_DIM, BN_DIM = 80, 256
RESET_THRESHOLD = 4000
T_P = [2, 2, 1, 1]
T_F = [1, 0, 0, 0]

PRESETS = {
    "40ms": {
        "chunk_size": 4,
        "block_size": 4,
        "config": "config_40ms_40ms.json",
        "ckpt": "meanvc2_40ms_40ms.safetensors",
    },
    "120ms": {
        "chunk_size": 12,
        "block_size": 4,
        "config": "config_120ms_40ms.json",
        "ckpt": "meanvc2_120ms_40ms.safetensors",
    },
}

TOLERATED_MISSING = {"cache_embed.weight", "cache_embed.bias"}


def _np(t: Any) -> np.ndarray:
    return t.detach().cpu().numpy().copy()


def _sha256_array(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).ravel().tobytes()).hexdigest()


def _src_digest(fn: Any) -> dict[str, Any]:
    source = inspect.getsource(fn)
    return {
        "qualified": getattr(fn, "__qualname__", repr(fn)),
        "lines": len(source.splitlines()),
        "sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
    }


def _caps(preset: str) -> list[int]:
    chunk = PRESETS[preset]["chunk_size"]
    return [(t_p + 1) * chunk for t_p in T_P]


def _empty_kv() -> np.ndarray:
    return np.zeros((1, HEADS, 0, DIM_HEAD), dtype=np.float32)


def _copy_kv(kv: Any) -> list[tuple[np.ndarray, np.ndarray]] | None:
    if kv is None:
        return None
    return [(_np(k), _np(v)) for k, v in kv]


def _layer_array(
    kv: list[tuple[np.ndarray, np.ndarray]] | None, layer: int, which: int
) -> np.ndarray:
    if kv is None:
        return _empty_kv()
    return np.ascontiguousarray(kv[layer][which], dtype=np.float32)


def _frames(kv: list[tuple[np.ndarray, np.ndarray]] | None) -> list[int]:
    if kv is None:
        return [0] * DEPTH
    return [int(pair[0].shape[2]) for pair in kv]


class Store:
    """Passive hook/call recorder for the upstream ``DiT`` model."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.pending_knorm: list[np.ndarray] = []
        self.pending_tov: list[np.ndarray] = []
        self.pending_masks: list[tuple[int, int, np.ndarray]] = []

    def take_side_channel(self) -> dict[str, Any]:
        captured = {
            "knorm": list(self.pending_knorm),
            "tov": list(self.pending_tov),
            "masks": list(self.pending_masks),
        }
        self.pending_knorm, self.pending_tov, self.pending_masks = [], [], []
        return captured


class RecordingDit:
    """Proxy around the unmodified upstream ``DiT``; records without altering it."""

    def __init__(self, inner: Any, store: Store) -> None:
        self._inner, self._store = inner, store

    def __call__(self, x: Any, t: Any, r: Any, *args: Any, **kwargs: Any):
        kv_in = kwargs.get("kv_cache")
        snap_in = _copy_kv(kv_in)
        self._store.take_side_channel()
        log_start = len(self._store.calls)

        velocity, kv_out = self._inner(x, t, r, *args, **kwargs)
        side = self._store.take_side_channel()
        snap_out = _copy_kv(kv_out)

        self._store.calls.append(
            {
                "x": _np(x),
                "cond": _np(kwargs["cond"]),
                "spks": _np(kwargs["spks"]),
                "t": float(t.reshape(-1)[0]),
                "r": float(r.reshape(-1)[0]),
                "offset": int(kwargs.get("offset", 0)),
                "is_inference": bool(kwargs.get("is_inference", False)),
                "velocity": _np(velocity),
                "kv_in": snap_in,
                "kv_out": snap_out,
                **side,
            }
        )
        if len(self._store.calls) != log_start + 1:
            raise RuntimeError("recording proxy appended an unexpected number of calls")
        return velocity, kv_out

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def install_hooks(model: Any, store: Store) -> list[Any]:
    handles = []

    def knorm_hook(_module: Any, _inputs: Any, output: Any) -> None:
        store.pending_knorm.append(_np(output))

    def tov_hook(_module: Any, _inputs: Any, output: Any) -> None:
        store.pending_tov.append(_np(output))

    for block in model.transformer_blocks:
        handles.append(block.attn.k_norm.register_forward_hook(knorm_hook))
        handles.append(block.attn.to_v.register_forward_hook(tov_hook))

    for layer, block in enumerate(model.transformer_blocks):
        proc = block.attn.processor
        original_mask = proc.try_cached_mask

        def mask_wrapper(seq_len: int, device: Any, _orig: Any = original_mask, _layer: int = layer):
            mask = _orig(seq_len, device)
            store.pending_masks.append((_layer, int(seq_len), mask.detach().cpu().numpy().copy()))
            return mask

        proc.try_cached_mask = mask_wrapper
        handles.append(proc)
    return handles


def load_model(rt: Any, torch: Any, config_path: Path, ckpt_path: Path) -> tuple[Any, list[dict]]:
    real_load = torch.nn.Module.load_state_dict
    reports: list[dict] = []

    def recording_load(self: Any, state_dict: Any, strict: bool = True, *args: Any, **kwargs: Any):
        result = real_load(self, state_dict, strict, *args, **kwargs)
        reports.append(
            {
                "module": type(self).__name__,
                "strict": bool(strict),
                "missing_keys": sorted(result.missing_keys),
                "unexpected_keys": sorted(result.unexpected_keys),
            }
        )
        return result

    torch.nn.Module.load_state_dict = recording_load
    try:
        model = rt._load_vc_model(str(config_path), str(ckpt_path), "cpu")
    finally:
        torch.nn.Module.load_state_dict = real_load
    model.float().eval()
    return model, reports


def build_runner(rt: Any, torch: Any, model: Any, spec: dict[str, Any], spks: np.ndarray) -> Any:
    runner = rt.VCRunner.__new__(rt.VCRunner)
    runner.device = "cpu"
    runner.chunk_size = spec["chunk_size"]
    runner.block_size = spec["block_size"]
    runner.vc = model
    runner.vc_spk_emb = torch.from_numpy(np.ascontiguousarray(spks))
    with torch.no_grad():
        runner.vc_gtm_kv = model.gtm(runner.vc_spk_emb)
    runner.vc_kv_cache = None
    runner.vc_offset = 0
    runner.noise_cache = None
    return runner


@contextlib.contextmanager
def supplied_noise(torch: Any, noise_rows: list[np.ndarray]):
    real_randn = torch.randn
    cursor = {"i": 0}

    def replay_randn(*size: Any, **kwargs: Any):
        if not (len(size) == 3 and size[0] == 1 and size[2] == MEL_DIM):
            return real_randn(*size, **kwargs)
        if cursor["i"] >= len(noise_rows):
            raise RuntimeError("supplied noise sequence exhausted")
        row = noise_rows[cursor["i"]]
        cursor["i"] += 1
        return torch.from_numpy(np.ascontiguousarray(row[None])).to(
            device=kwargs.get("device"), dtype=kwargs.get("dtype")
        )

    torch.randn = replay_randn
    try:
        yield cursor
    finally:
        torch.randn = real_randn


def run_captured(
    torch: Any,
    runner: Any,
    model: Any,
    store: Store,
    conds: list[np.ndarray],
    noises: list[np.ndarray],
) -> list[dict[str, Any]]:
    """Run upstream ``_vc_step`` windows and capture complete before/after state."""
    records: list[dict[str, Any]] = []
    runner.vc = RecordingDit(model, store)
    try:
        with torch.no_grad():
            with supplied_noise(torch, noises) as cursor:
                for w, (cond, _noise) in enumerate(zip(conds, noises)):
                    offset_before = int(runner.vc_offset)
                    cache_before = _copy_kv(runner.vc_kv_cache)
                    noise_before = None if runner.noise_cache is None else _np(runner.noise_cache)
                    call_start = len(store.calls)
                    mel = runner._vc_step(torch.from_numpy(np.ascontiguousarray(cond[None])))
                    calls = store.calls[call_start:]
                    if len(calls) != 2:
                        raise RuntimeError(f"window {w}: {len(calls)} DiT calls, expected 2")
                    state_after = _copy_kv(runner.vc_kv_cache)
                    noise_after = None if runner.noise_cache is None else _np(runner.noise_cache)
                    final_x = calls[1]["x"] - 0.5 * calls[1]["velocity"]
                    expected_mel = final_x[:, : runner.chunk_size, :].transpose(0, 2, 1)
                    if not np.array_equal(_np(mel), expected_mel):
                        raise RuntimeError(f"window {w}: emitted mel diverges from final x crop")
                    records.append(
                        {
                            "window": w,
                            "offset_before": offset_before,
                            "cache_before": cache_before,
                            "noise_before": noise_before,
                            "calls": calls,
                            "mel": _np(mel),
                            "final_x": final_x,
                            "offset_after": int(runner.vc_offset),
                            "cache_after": state_after,
                            "noise_after": noise_after,
                        }
                    )
                if cursor["i"] != len(noises):
                    raise RuntimeError(
                        f"supplied noise rows consumed {cursor['i']} != {len(noises)}"
                    )
    finally:
        runner.vc = model
    return records


def deterministic_sequence(preset: str, windows: int, seed: int) -> dict[str, np.ndarray]:
    spec = PRESETS[preset]
    cond_frames = spec["chunk_size"] + spec["block_size"]
    rng = np.random.Generator(np.random.PCG64(seed))
    spks = rng.standard_normal((1, BN_DIM), dtype=np.float32)
    conds = []
    noises = []
    for _ in range(windows):
        conds.append(rng.standard_normal((cond_frames, BN_DIM), dtype=np.float32))
        noises.append(rng.standard_normal((cond_frames, MEL_DIM), dtype=np.float32))
    return {
        "spks": spks.astype(np.float32),
        "conds": np.stack(conds, axis=0).astype(np.float32),
        "noises": np.stack(noises, axis=0).astype(np.float32),
    }


class Saver:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.index: dict[str, Any] = {}

    def save(self, rel: str, array: np.ndarray) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        arr = np.ascontiguousarray(array)
        np.save(path, arr)
        self.index[rel] = {
            "dtype": str(arr.dtype),
            "shape": list(arr.shape),
            "sha256": _sha256_array(arr),
        }

    def save_named(self, folder: Path, name: str, array: np.ndarray, root: Path) -> None:
        self.save((folder / name).relative_to(root).as_posix(), array)


def save_kv_bundle(
    saver: Saver,
    root: Path,
    folder: Path,
    prefix: str,
    kv: list[tuple[np.ndarray, np.ndarray]] | None,
) -> None:
    for layer in range(DEPTH):
        saver.save_named(folder, f"{prefix}_k{layer + 1}.npy", _layer_array(kv, layer, 0), root)
        saver.save_named(folder, f"{prefix}_v{layer + 1}.npy", _layer_array(kv, layer, 1), root)


def validate_record(preset: str, record: dict[str, Any]) -> None:
    spec = PRESETS[preset]
    chunk = spec["chunk_size"]
    block = spec["block_size"]
    caps = _caps(preset)
    calls = record["calls"]
    offset_before = record["offset_before"]
    expected_used = 0 if offset_before >= RESET_THRESHOLD else offset_before
    for call in calls:
        if call["offset"] != expected_used:
            raise RuntimeError(
                f"{preset} w{record['window']}: call offset {call['offset']} != {expected_used}"
            )
        if call["t"] != 1.0 and call["t"] != 0.5:
            raise RuntimeError(f"unexpected t {call['t']}")
    if calls[0]["t"] != 1.0 or calls[0]["r"] != 0.5:
        raise RuntimeError("first ODE stage is not (t=1.0, r=0.5)")
    if calls[1]["t"] != 0.5 or calls[1]["r"] != 0.0:
        raise RuntimeError("second ODE stage is not (t=0.5, r=0.0)")

    # Both stages saw the same pre-step snapshot; on a reset step that snapshot is None.
    for layer in range(DEPTH):
        a_k = _layer_array(calls[0]["kv_in"], layer, 0)
        b_k = _layer_array(calls[1]["kv_in"], layer, 0)
        a_v = _layer_array(calls[0]["kv_in"], layer, 1)
        b_v = _layer_array(calls[1]["kv_in"], layer, 1)
        if not (np.array_equal(a_k, b_k) and np.array_equal(a_v, b_v)):
            raise RuntimeError(f"{preset} w{record['window']}: evals saw different snapshots")

    # Persisted cache is exactly the second evaluation's returned cache.
    for layer in range(DEPTH):
        if not np.array_equal(
            _layer_array(record["cache_after"], layer, 0),
            _layer_array(calls[1]["kv_out"], layer, 0),
        ):
            raise RuntimeError(f"{preset} w{record['window']}: post cache != eval1 output")
        if not np.array_equal(
            _layer_array(record["cache_after"], layer, 1),
            _layer_array(calls[1]["kv_out"], layer, 1),
        ):
            raise RuntimeError(f"{preset} w{record['window']}: post V cache != eval1 output")
        out_len = _layer_array(record["cache_after"], layer, 0).shape[2]
        if out_len > caps[layer]:
            raise RuntimeError(f"{preset} w{record['window']} layer {layer}: cap exceeded")

    # Noise cache: previous tail is injected into the first block, then the
    # new tail is latched before the ODE runs. It is independent of K/V reset.
    if record["noise_before"] is not None:
        if not np.array_equal(calls[0]["x"][:, :block, :], record["noise_before"]):
            raise RuntimeError(f"{preset} w{record['window']}: noise tail not injected")
    if record["noise_after"] is not None:
        if not np.array_equal(record["noise_after"], calls[0]["x"][:, -block:, :]):
            raise RuntimeError(f"{preset} w{record['window']}: noise cache not updated")

    expected_after = expected_used + chunk
    if record["offset_after"] != expected_after:
        raise RuntimeError(
            f"{preset} w{record['window']}: offset after {record['offset_after']} != {expected_after}"
        )


def save_sequence_reference(
    saver: Saver,
    root: Path,
    preset_dir: Path,
    preset: str,
    records: list[dict[str, Any]],
    spks: np.ndarray,
    gtm_kv: tuple[np.ndarray, np.ndarray],
) -> None:
    spec = PRESETS[preset]
    chunk = spec["chunk_size"]
    block = spec["block_size"]
    caps = _caps(preset)
    for record in records:
        validate_record(preset, record)

    for w, record in enumerate(records):
        conds = [call["cond"] for call in record["calls"]]
        if not np.array_equal(conds[0], conds[1]):
            raise RuntimeError(f"{preset} w{w}: eval conditions differ")

    ref = preset_dir / "reference"
    for record in records:
        w = record["window"]
        folder = ref / f"w{w:04d}"
        calls = record["calls"]
        pre = calls[0]["kv_in"]
        save_kv_bundle(saver, root, folder, "pre", pre)
        save_kv_bundle(saver, root, folder, "post", record["cache_after"])
        for e, call in enumerate(calls):
            saver.save_named(folder, f"e{e}_x.npy", np.ascontiguousarray(call["x"], dtype=np.float32), root)
            saver.save_named(
                folder, f"e{e}_velocity.npy", np.ascontiguousarray(call["velocity"], dtype=np.float32), root
            )
            save_kv_bundle(saver, root, folder, f"e{e}", call["kv_out"])
        saver.save_named(folder, "final_x.npy", np.ascontiguousarray(record["final_x"], dtype=np.float32), root)
        saver.save_named(folder, "mel.npy", np.ascontiguousarray(record["mel"], dtype=np.float32), root)
        noise_before = (
            np.zeros((block, MEL_DIM), dtype=np.float32)
            if record["noise_before"] is None
            else record["noise_before"][0].astype(np.float32)
        )
        saver.save_named(folder, "noise_before.npy", noise_before, root)
        saver.save_named(
            folder,
            "noise_after.npy",
            np.ascontiguousarray(record["noise_after"][0], dtype=np.float32),
            root,
        )

    meta = ref / "meta"
    saver.save_named(
        meta, "offset_before.npy", np.array([r["offset_before"] for r in records], dtype=np.int64), root
    )
    saver.save_named(
        meta, "offset_after.npy", np.array([r["offset_after"] for r in records], dtype=np.int64), root
    )
    eval_offsets = np.array(
        [[r["calls"][0]["offset"], r["calls"][1]["offset"]] for r in records], dtype=np.int64
    )
    saver.save_named(meta, "eval_offset.npy", eval_offsets, root)
    saver.save_named(
        meta,
        "pre_frames.npy",
        np.array([_frames(r["calls"][0]["kv_in"]) for r in records], dtype=np.int64),
        root,
    )
    saver.save_named(
        meta,
        "post_frames.npy",
        np.array([_frames(r["cache_after"]) for r in records], dtype=np.int64),
        root,
    )
    saver.save_named(
        meta,
        "noise_before_present.npy",
        np.array([1 if r["noise_before"] is not None else 0 for r in records], dtype=np.int64),
        root,
    )
    saver.save_named(
        meta,
        "noise_after_present.npy",
        np.array([1 if r["noise_after"] is not None else 0 for r in records], dtype=np.int64),
        root,
    )
    saver.save_named(meta, "caps.npy", np.array(caps, dtype=np.int64), root)


def save_inputs(
    saver: Saver, root: Path, folder: Path, conds: np.ndarray, noises: np.ndarray, label: str = ""
) -> None:
    for w in range(conds.shape[0]):
        saver.save_named(
            folder,
            f"{label}cond_{w:04d}.npy",
            np.ascontiguousarray(conds[w], dtype=np.float32),
            root,
        )
        saver.save_named(
            folder,
            f"{label}noise_{w:04d}.npy",
            np.ascontiguousarray(noises[w], dtype=np.float32),
            root,
        )


def save_record_bundle(saver: Saver, root: Path, folder: Path, record: dict[str, Any]) -> None:
    calls = record["calls"]
    save_kv_bundle(saver, root, folder, "pre", calls[0]["kv_in"])
    save_kv_bundle(saver, root, folder, "post", record["cache_after"])
    for e, call in enumerate(calls):
        saver.save_named(folder, f"e{e}_x.npy", np.ascontiguousarray(call["x"], dtype=np.float32), root)
        saver.save_named(
            folder, f"e{e}_velocity.npy", np.ascontiguousarray(call["velocity"], dtype=np.float32), root
        )
        save_kv_bundle(saver, root, folder, f"e{e}", call["kv_out"])
    saver.save_named(folder, "final_x.npy", np.ascontiguousarray(record["final_x"], dtype=np.float32), root)
    saver.save_named(folder, "mel.npy", np.ascontiguousarray(record["mel"], dtype=np.float32), root)
    block = record["noise_after"].shape[0]
    noise_before = record["noise_before"]
    saver.save_named(
        folder,
        "noise_before.npy",
        np.zeros((block, MEL_DIM), dtype=np.float32)
        if noise_before is None
        else np.ascontiguousarray(noise_before[0], dtype=np.float32),
        root,
    )
    saver.save_named(
        folder,
        "noise_after.npy",
        np.ascontiguousarray(record["noise_after"][0], dtype=np.float32),
        root,
    )


def generate_preset(
    preset: str,
    args: argparse.Namespace,
    torch: Any,
    rt: Any,
    spec: dict[str, Any],
    out_dir: Path,
    saver: Saver,
) -> dict[str, Any]:
    chunk = spec["chunk_size"]
    block = spec["block_size"]
    cond_frames = chunk + block
    caps = _caps(preset)
    seed = args.seed + (0 if preset == "40ms" else 10_000)
    sequence = deterministic_sequence(preset, args.windows, seed)

    model, load_reports = load_model(
        rt, torch, UPSTREAM / "src" / "config" / spec["config"], args.assets_dir / spec["ckpt"]
    )
    failures: list[str] = []
    for rep in load_reports:
        if rep["unexpected_keys"]:
            failures.append(f"{rep['module']}: unexpected {rep['unexpected_keys']}")
        if rep["module"] == "DiT":
            extra = set(rep["missing_keys"]) - TOLERATED_MISSING
            if extra:
                failures.append(f"{rep['module']}: missing {sorted(extra)}")
        elif rep["missing_keys"]:
            failures.append(f"{rep['module']}: missing {rep['missing_keys']}")
    if failures:
        raise RuntimeError("checkpoint load mismatch: " + "; ".join(failures))

    store = Store()
    handles = install_hooks(model, store)
    try:
        runner = build_runner(rt, torch, model, spec, sequence["spks"])
        gtm_kv = (
            _np(runner.vc_gtm_kv[0]).astype(np.float32),
            _np(runner.vc_gtm_kv[1]).astype(np.float32),
        )
        conds = [sequence["conds"][w] for w in range(args.windows)]
        noises = [sequence["noises"][w] for w in range(args.windows)]
        records = run_captured(torch, runner, model, store, conds, noises)
        preset_dir = out_dir / preset
        save_inputs(
            saver,
            out_dir,
            preset_dir / "inputs",
            sequence["conds"],
            sequence["noises"],
        )
        saver.save(f"{preset}/spk.npy", sequence["spks"])
        saver.save(f"{preset}/gtm_k.npy", gtm_kv[0])
        saver.save(f"{preset}/gtm_v.npy", gtm_kv[1])
        save_sequence_reference(
            saver, out_dir, preset_dir, preset, records, sequence["spks"], gtm_kv
        )

        # ---- deterministic reset boundary probe -------------------------
        prefix = deterministic_sequence(preset, args.prefix_windows, seed + 100)
        start_offsets = {"40ms": 3992, "120ms": 3984}
        start_offset = start_offsets[preset]
        reset_runner = build_runner(rt, torch, model, spec, prefix["spks"])
        prefix_conds = [prefix["conds"][w] for w in range(args.prefix_windows)]
        prefix_noises = [prefix["noises"][w] for w in range(args.prefix_windows)]
        prefix_records = run_captured(
            torch, reset_runner, model, store, prefix_conds, prefix_noises
        )
        for rec in prefix_records:
            validate_record(preset, rec)
        prefix_state = prefix_records[-1]
        if prefix_state["offset_after"] != args.prefix_windows * chunk:
            raise RuntimeError("reset prefix offset mismatch")
        prefix_folder = preset_dir / "reset" / "prefix"
        save_inputs(
            saver,
            out_dir,
            prefix_folder,
            prefix["conds"],
            prefix["noises"],
        )
        saver.save(f"{preset}/reset/spk.npy", prefix["spks"])
        reset_gtm = (
            _np(reset_runner.vc_gtm_kv[0]).astype(np.float32),
            _np(reset_runner.vc_gtm_kv[1]).astype(np.float32),
        )
        saver.save(f"{preset}/reset/gtm_k.npy", reset_gtm[0])
        saver.save(f"{preset}/reset/gtm_v.npy", reset_gtm[1])
        prefix_ref = preset_dir / "reset" / "reference" / "prefix"
        save_kv_bundle(saver, out_dir, prefix_ref, "post", prefix_state["cache_after"])
        saver.save_named(
            prefix_ref,
            "noise_after.npy",
            np.ascontiguousarray(prefix_state["noise_after"][0], dtype=np.float32),
            out_dir,
        )
        saver.save_named(
            prefix_ref,
            "offset.npy",
            np.array([prefix_state["offset_after"]], dtype=np.int64),
            out_dir,
        )
        saver.save_named(
            prefix_ref,
            "frames.npy",
            np.array(_frames(prefix_state["cache_after"]), dtype=np.int64),
            out_dir,
        )

        boundary = deterministic_sequence(preset, 3, seed + 200)
        reset_runner.vc_offset = start_offset
        boundary_conds = [boundary["conds"][w] for w in range(3)]
        boundary_noises = [boundary["noises"][w] for w in range(3)]
        boundary_records = run_captured(
            torch, reset_runner, model, store, boundary_conds, boundary_noises
        )
        for rec in boundary_records:
            validate_record(preset, rec)

        expected_before = [start_offset, start_offset + chunk, start_offset + 2 * chunk]
        expected_used = [
            start_offset,
            start_offset + chunk,
            0,
        ]
        # For 120 ms, start+2*chunk = 4008 (>=4000); for 40 ms, = 4000 (>=4000).
        if preset == "120ms":
            expected_before = [3984, 3996, 4008]
            expected_used = [3984, 3996, 0]
        else:
            expected_before = [3992, 3996, 4000]
            expected_used = [3992, 3996, 0]
        expected_after = [expected_used[i] + chunk for i in range(3)]
        if [r["offset_before"] for r in boundary_records] != expected_before:
            raise RuntimeError(
                f"{preset} reset offset_before {[r['offset_before'] for r in boundary_records]} != {expected_before}"
            )
        if [r["calls"][0]["offset"] for r in boundary_records] != expected_used:
            raise RuntimeError(
                f"{preset} reset offset_used {[r['calls'][0]['offset'] for r in boundary_records]} != {expected_used}"
            )
        if [r["offset_after"] for r in boundary_records] != expected_after:
            raise RuntimeError(f"{preset} reset offset_after mismatch")
        reset_step = boundary_records[2]
        if reset_step["calls"][0]["kv_in"] is not None:
            raise RuntimeError("reset step did not clear the K/V snapshot")
        if reset_step["noise_before"] is None or reset_step["noise_after"] is None:
            raise RuntimeError("noise cache did not survive/advance across reset")
        if not np.array_equal(
            reset_step["calls"][0]["x"][:, :block, :], reset_step["noise_before"]
        ):
            raise RuntimeError("reset step did not inject the carried noise cache")
        if boundary_records[0]["cache_before"] is None:
            raise RuntimeError("pre-reset boundary cache is empty")
        if _frames(boundary_records[0]["cache_before"]) != caps:
            raise RuntimeError(
                f"{preset} reset pre-boundary frames {_frames(boundary_records[0]['cache_before'])} != {caps}"
            )
        if _frames(reset_step["cache_after"]) != [chunk] * DEPTH:
            raise RuntimeError(
                f"{preset} reset rebuilt frames {_frames(reset_step['cache_after'])} != {[chunk]*DEPTH}"
            )

        reset_folder = preset_dir / "reset"
        save_inputs(
            saver,
            out_dir,
            reset_folder,
            boundary["conds"],
            boundary["noises"],
            label="boundary_",
        )
        reset_ref = reset_folder / "reference"
        for j, rec in enumerate(boundary_records):
            folder = reset_ref / f"step_{j}"
            save_record_bundle(saver, out_dir, folder, rec)
            save_kv_bundle(saver, out_dir, folder, "state_before", rec["cache_before"])
        reset_meta = reset_ref / "meta"
        saver.save_named(
            reset_meta,
            "prefix_offset.npy",
            np.array([prefix_state["offset_after"]], dtype=np.int64),
            out_dir,
        )
        saver.save_named(
            reset_meta, "start_offset.npy", np.array([start_offset], dtype=np.int64), out_dir
        )
        saver.save_named(
            reset_meta,
            "offset_before.npy",
            np.array([r["offset_before"] for r in boundary_records], dtype=np.int64),
            out_dir,
        )
        saver.save_named(
            reset_meta,
            "offset_used.npy",
            np.array([r["calls"][0]["offset"] for r in boundary_records], dtype=np.int64),
            out_dir,
        )
        saver.save_named(
            reset_meta,
            "offset_after.npy",
            np.array([r["offset_after"] for r in boundary_records], dtype=np.int64),
            out_dir,
        )
        saver.save_named(
            reset_meta,
            "state_before_frames.npy",
            np.array([_frames(r["cache_before"]) for r in boundary_records], dtype=np.int64),
            out_dir,
        )
        saver.save_named(
            reset_meta,
            "snapshot_frames.npy",
            np.array([_frames(r["calls"][0]["kv_in"]) for r in boundary_records], dtype=np.int64),
            out_dir,
        )
        saver.save_named(
            reset_meta,
            "post_frames.npy",
            np.array([_frames(r["cache_after"]) for r in boundary_records], dtype=np.int64),
            out_dir,
        )
        saver.save_named(
            reset_meta,
            "noise_before_present.npy",
            np.array([1 if r["noise_before"] is not None else 0 for r in boundary_records], dtype=np.int64),
            out_dir,
        )
        saver.save_named(
            reset_meta,
            "noise_after_present.npy",
            np.array([1 if r["noise_after"] is not None else 0 for r in boundary_records], dtype=np.int64),
            out_dir,
        )
        saver.save_named(reset_meta, "caps.npy", np.array(caps, dtype=np.int64), out_dir)

        return {
            "preset": preset,
            "chunk_size": chunk,
            "block_size": block,
            "cond_frames": cond_frames,
            "caps": caps,
            "seed": seed,
            "windows": args.windows,
            "input_shapes": {
                "spks": list(sequence["spks"].shape),
                "conds": list(sequence["conds"].shape),
                "noises": list(sequence["noises"].shape),
            },
            "input_hashes": {
                "spks": _sha256_array(sequence["spks"]),
                "conds": _sha256_array(sequence["conds"]),
                "noises": _sha256_array(sequence["noises"]),
            },
            "gtm_shapes": [list(gtm_kv[0].shape), list(gtm_kv[1].shape)],
            "gtm_hashes": [_sha256_array(gtm_kv[0]), _sha256_array(gtm_kv[1])],
            "load_state_dict_reports": load_reports,
            "reset_scenario": {
                "kind": "seeded_offset_with_real_rerun_cache",
                "prefix_windows": args.prefix_windows,
                "prefix_seed": seed + 100,
                "boundary_seed": seed + 200,
                "prefix_offset": prefix_state["offset_after"],
                "seeded_start_offset": start_offset,
                "threshold": RESET_THRESHOLD,
                "offset_before": expected_before,
                "offset_used": expected_used,
                "offset_after": expected_after,
                "state_before_frames": [_frames(r["cache_before"]) for r in boundary_records],
                "snapshot_frames": [_frames(r["calls"][0]["kv_in"]) for r in boundary_records],
                "post_frames": [_frames(r["cache_after"]) for r in boundary_records],
                "reset_step_index": 2,
                "noise_cache_survived_reset": True,
                "reset_rebuild_frames": _frames(reset_step["cache_after"]),
                "reset_speaker_sha256": _sha256_array(prefix["spks"]),
                "reset_gtm_hashes": [_sha256_array(reset_gtm[0]), _sha256_array(reset_gtm[1])],
            },
            "source_digests": {
                "VCRunner._vc_step": _src_digest(rt.VCRunner._vc_step),
                "DiT.forward": _src_digest(type(model).forward),
                "BlockAttnProcessor.__call__": _src_digest(
                    sys.modules["src.modules"].BlockAttnProcessor.__call__
                ),
            },
            "lineage": "generated_by_python_upstream_runtime_only",
        }
    finally:
        for handle in handles:
            if hasattr(handle, "remove"):
                handle.remove()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preset", choices=["40ms", "120ms", "both"], default="both")
    parser.add_argument("--windows", type=int, default=8)
    parser.add_argument("--prefix-windows", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--assets-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--no-verify-assets", action="store_true")
    args = parser.parse_args()
    if args.windows < 1:
        parser.error("--windows must be >= 1")
    if args.prefix_windows < 1:
        parser.error("--prefix-windows must be >= 1")

    contract = check_contract()
    if not contract["ok"]:
        print("upstream run_rt.py no longer matches the harness contract", file=sys.stderr)
        return 3
    upstream_before = tree_digest(UPSTREAM)

    presets = ["40ms", "120ms"] if args.preset == "both" else [args.preset]
    wanted_assets = [PRESETS[p]["ckpt"] for p in presets]
    asset_report = verify_manifest_entries(
        ROOT / "assets" / "manifest.json",
        args.assets_dir,
        wanted_assets,
        check_hash=not args.no_verify_assets,
    )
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

    args.out_dir.mkdir(parents=True, exist_ok=True)
    saver = Saver(args.out_dir)
    preset_reports = {}
    for preset in presets:
        preset_reports[preset] = generate_preset(
            preset, args, torch, rt, PRESETS[preset], args.out_dir, saver
        )

    upstream_after = tree_digest(UPSTREAM)
    if upstream_after != upstream_before:
        print("ERROR: upstream tree changed during the run", file=sys.stderr)
        return 4

    manifest = {
        "profile": PROFILE,
        "profile_note": (
            "M5-B B4 independent Python streaming reference. Generated by the pinned "
            "upstream runtime/run_rt.py VCRunner._vc_step over runtime/src/dit.py; "
            "no Rust output is read or consulted."
        ),
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "presets": preset_reports,
        "settings": {
            "device": "cpu",
            "torch_threads": int(torch.get_num_threads()),
            "noise": "supplied deterministic NumPy PCG64 rows through torch.randn patch",
            "seed": args.seed,
            "windows": args.windows,
            "prefix_windows": args.prefix_windows,
            "reset_threshold": RESET_THRESHOLD,
            "expected_values_source": "upstream Python runtime only",
        },
        "upstream": {
            "documented_commit": DOCUMENTED_UPSTREAM_COMMIT,
            "tree_digest_before": upstream_before,
            "tree_digest_after": upstream_after,
            "unchanged": upstream_before == upstream_after,
            "extracted_constants": contract["constants"],
        },
        "assets_verified": asset_report,
        "environment": environment_info(),
        "files": saver.index,
    }
    write_json_lf(args.out_dir / "fixture_manifest.json", manifest)

    print(
        json.dumps(
            {
                "profile": PROFILE,
                "out_dir": str(args.out_dir),
                "presets": {
                    p: {
                        "windows": r["windows"],
                        "caps": r["caps"],
                        "reset_offsets_before": r["reset_scenario"]["offset_before"],
                        "reset_offsets_used": r["reset_scenario"]["offset_used"],
                        "reset_offsets_after": r["reset_scenario"]["offset_after"],
                    }
                    for p, r in preset_reports.items()
                },
                "file_count": len(saver.index),
                "upstream_unchanged": manifest["upstream"]["unchanged"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
