"""Streaming reference harness (profile ``streaming_v1``): primary ExVc1 oracle.

Wraps upstream ``runtime/run_rt.py::VCRunner`` WITHOUT modifying it and records every
intermediate needed to test a Rust implementation stage by stage:

    fbank per call -> ASR (inputs, offset, caches in/out, BN) -> BN upsample ->
    per-step DiT inputs/outputs (+ KV shapes/hashes) -> mel per chunk ->
    vocoder input/output per call -> final wav

Determinism
-----------
* Noise is *supplied*, not drawn from torch's RNG: ``torch.randn(1, L, 80, ...)`` inside
  upstream's ``_vc_step`` is replaced by values from a fixture (``--noise-file``) or from a
  seeded NumPy generator whose draws are saved as ``noise.npy``. Rust parity tests must
  consume ``noise.npy``; they must never try to reproduce torch's generator.
* Upstream's own ``torch.manual_seed(seed)`` inside ``process_file`` is left in place.
* CPU only, as upstream's ``torch.set_num_threads(1)`` setting is kept.

Speaker embedding (three mutually exclusive sources, recorded in the manifest)
    --spk-embedding FILE.npy   fixed vector [1,256] (decouples DiT/ASR/Vocos fixtures from WavLM)
    --spk-synthetic-seed N     deterministic Gaussian vector, labelled synthetic (smoke only)
    --target-wav FILE.wav      real WavLM+ECAPA path (depends on the UNVERIFIED reconstructed cfg)

Policy
------
* Input must be a 16 kHz wav (upstream would call librosa otherwise; resampling is R1 scope).
* Real-speech inputs/targets are NOT permitted until docs/REAL_SPEECH_DATA_POLICY.md is satisfied.
  Use the repo's synthetic fixtures for smoke fixtures.
* Output goes to ``--out-dir`` (never inside ``upstream/``). The upstream tree digest is
  verified unchanged before/after and recorded.
* Existing ``benchmarks/`` (profile ``offline_unseeded_v0``) are never touched.

Requires (dev PC): torch, torchaudio, soundfile, numpy, einops, x-transformers
(+ s3prl only for ``--target-wav``). See docs/R0_RUNBOOK.md.

Usage:
    python scripts/reference/run_streaming_reference.py --preset 40ms \
        --input tests/fixtures/synthetic_source.wav --spk-synthetic-seed 1 \
        --out-dir tests/reference/streaming_v1/40ms/run_a
"""
from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True  # never create __pycache__ inside upstream/
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

from _common import (DOCUMENTED_UPSTREAM_COMMIT, MODEL_DIR, ROOT, UPSTREAM, environment_info,  # noqa: E402
                     read_json, sha256_file, tree_digest, verify_manifest_entries, write_json_lf)
from check_upstream_contract import check as check_contract  # noqa: E402

PROFILE = "streaming_v1"
NOISE_CHANNELS = 80


class Store:
    """Collects per-call records, preserving call order."""

    def __init__(self) -> None:
        self.fbank: list[np.ndarray] = []
        self.bn_up: list[np.ndarray | None] = []
        self.asr: list[dict[str, np.ndarray]] = []
        self.dit: list[dict[str, Any]] = []
        self.mel: list[np.ndarray] = []
        self.vocoder: list[dict[str, np.ndarray]] = []
        self.wav_chunks: list[np.ndarray] = []
        self.noise_drawn: list[np.ndarray] = []
        self.load_reports: list[dict[str, Any]] = []


def _np(t: Any) -> np.ndarray:
    return t.detach().cpu().numpy().copy()


class NoiseSource:
    """Replaces ``torch.randn(1, L, 80, ...)`` with supplied values."""

    def __init__(self, torch_module: Any, seed: int | None, replay: np.ndarray | None, store: Store) -> None:
        self.torch = torch_module
        self.real_randn = torch_module.randn
        self.rng = np.random.Generator(np.random.PCG64(seed)) if replay is None else None
        self.replay = replay
        self.store = store
        self.calls = 0

    def __call__(self, *size: Any, **kwargs: Any):
        if not (len(size) == 3 and size[0] == 1 and size[2] == NOISE_CHANNELS):
            return self.real_randn(*size, **kwargs)  # not the DiT noise draw
        shape = (1, int(size[1]), NOISE_CHANNELS)
        if self.replay is not None:
            if self.calls >= self.replay.shape[0] or self.replay.shape[1:] != shape[1:]:
                raise RuntimeError(f"noise fixture exhausted or wrong shape at call {self.calls}: "
                                   f"need {shape}, fixture {tuple(self.replay.shape)}")
            noise = np.ascontiguousarray(self.replay[self.calls][None], dtype=np.float32)
        else:
            noise = self.rng.standard_normal(shape, dtype=np.float32)
        self.calls += 1
        self.store.noise_drawn.append(noise[0].copy())
        tensor = self.torch.from_numpy(noise)
        return tensor.to(device=kwargs.get("device"), dtype=kwargs.get("dtype"))


class AsrRecorder:
    """Proxy for upstream's TorchScript ASR module: records args and outputs."""

    def __init__(self, inner: Any, store: Store) -> None:
        self._inner, self._store = inner, store

    def __call__(self, fb, offset, req, att, cnn):
        out, att_out, cnn_out = self._inner(fb, offset, req, att, cnn)
        self._store.asr.append({"fb": _np(fb), "offset": np.array([int(offset)], dtype=np.int64),
                                "req": np.array([int(req)], dtype=np.int64),
                                "att_in": _np(att), "cnn_in": _np(cnn),
                                "bn": _np(out), "att_out": _np(att_out), "cnn_out": _np(cnn_out)})
        return out, att_out, cnn_out

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


class DitRecorder:
    """Proxy for the DiT ``nn.Module``: records each (x, t, r, cond, offset, KV) -> velocity call."""

    def __init__(self, inner: Any, store: Store, dump_kv: bool) -> None:
        self._inner, self._store, self._dump_kv = inner, store, dump_kv

    def __call__(self, x, t, r, *args, **kwargs):
        out = self._inner(x, t, r, *args, **kwargs)
        velocity, kv_out = out if isinstance(out, tuple) else (out, None)
        kv_in = kwargs.get("kv_cache")

        def describe(kv):
            if kv is None:
                return None
            return [[list(k.shape), list(v.shape)] for k, v in kv]

        def flat(kv):
            return [np.concatenate([_np(k).ravel(), _np(v).ravel()]) for k, v in kv] if kv else []

        record = {"x": _np(x), "t": float(t.reshape(-1)[0]) if hasattr(t, "reshape") else float(t),
                  "r": float(r.reshape(-1)[0]) if hasattr(r, "reshape") else float(r),
                  "cond": _np(kwargs["cond"]), "offset": int(kwargs.get("offset", 0)),
                  "velocity": _np(velocity), "kv_in_shapes": describe(kv_in), "kv_out_shapes": describe(kv_out)}
        if self._dump_kv:
            record["kv_in"], record["kv_out"] = flat(kv_in), flat(kv_out)
        self._store.dit.append(record)
        return out

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


class VocoderRecorder:
    def __init__(self, inner: Any, store: Store) -> None:
        self._inner, self._store = inner, store

    def decode(self, mel):
        wav = self._inner.decode(mel)
        self._store.vocoder.append({"mel_in": _np(mel), "wav_out": _np(wav)})
        return wav

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


class FbankShim:
    """Stands in for ``run_rt.kaldi`` (a module alias) so fbank calls are recorded."""

    def __init__(self, real: Any, store: Store) -> None:
        self._real, self._store = real, store

    def fbank(self, *args, **kwargs):
        out = self._real.fbank(*args, **kwargs)
        self._store.fbank.append(_np(out))
        return out

    def __getattr__(self, name: str):
        return getattr(self._real, name)


def flatten_tensors(obj: Any, prefix: str):
    """Yield (name, numpy array) for every tensor inside nested lists/tuples/dicts, or the tensor itself."""
    if hasattr(obj, "detach"):
        yield prefix, _np(obj)
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            yield from flatten_tensors(item, f"{prefix}_{i}")
    elif isinstance(obj, dict):
        for key, item in sorted(obj.items()):
            yield from flatten_tensors(item, f"{prefix}_{key}")


def save_npy(directory: Path, name: str, array: np.ndarray, index: dict[str, Any]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.npy"
    np.save(path, np.ascontiguousarray(array))
    index[path.relative_to(index["__root__"]).as_posix()] = {"dtype": str(array.dtype), "shape": list(array.shape)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preset", choices=["40ms", "120ms"], required=True)
    parser.add_argument("--input", type=Path, required=True, help="16 kHz mono wav (synthetic fixtures only until the data policy is met)")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--assets-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--seed", type=int, default=42, help="passed to upstream process_file (torch.manual_seed)")
    parser.add_argument("--noise-seed", type=int, default=None, help="seed of the NumPy noise generator (default: --seed)")
    parser.add_argument("--noise-file", type=Path, default=None, help="replay a saved noise.npy [N,L,80] instead of generating")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--spk-embedding", type=Path)
    group.add_argument("--spk-synthetic-seed", type=int)
    group.add_argument("--target-wav", type=Path)
    parser.add_argument("--wavlm-config", type=Path, default=MODEL_DIR / "wavlm_large_cfg.pt")
    parser.add_argument("--dump-kv", action="store_true", help="save full per-step KV tensors (larger output)")
    parser.add_argument("--no-verify-assets", action="store_true", help="skip SHA-256 verification of the checkpoints used")
    args = parser.parse_args()

    contract = check_contract()
    if not contract["ok"]:
        print("Upstream run_rt.py no longer matches the harness contract; run check_upstream_contract.py", file=sys.stderr)
        return 3
    upstream_before = tree_digest(UPSTREAM)

    import soundfile as sf
    info = sf.info(str(args.input))
    if info.samplerate != 16000 or info.channels != 1:
        print(f"Input must be 16 kHz mono (got {info.samplerate} Hz, {info.channels} ch); resampling is out of R0 scope.", file=sys.stderr)
        return 3

    # Asset names are the ExVc1 manifest's filenames (assets/manifest.json), authoritative for local files.
    preset_files = {"40ms": ("fastu2pp_80ms.pt", "meanvc2_40ms_40ms.safetensors"),
                    "120ms": ("fastu2pp_160ms.pt", "meanvc2_120ms_40ms.safetensors")}[args.preset]
    used_files = [*preset_files, "vocos.pt"]
    asset_report = verify_manifest_entries(ROOT / "assets" / "manifest.json", args.assets_dir, used_files,
                                           check_hash=not args.no_verify_assets)
    bad = [a for a in asset_report if a["status"] not in ("ok", "size_ok_hash_not_checked")]
    if bad:
        print("Asset verification failed:", *bad, sep="\n  ", file=sys.stderr)
        return 3

    import torch
    sys.path.insert(0, str(UPSTREAM / "runtime"))
    rt = importlib.import_module("run_rt")

    # Re-point upstream's module-level paths at the ExVc1 asset directory (module globals are read
    # at VCRunner construction time; upstream source is not edited).
    preset = rt.MODEL_PATHS[args.preset]
    preset["ckpt"] = str(args.assets_dir / preset_files[1])
    preset["asr_ckpt"] = str(args.assets_dir / preset_files[0])
    rt.VOCODER_PATH = str(args.assets_dir / "vocos.pt")
    rt.WAVLM_CONFIG_PATH = str(args.wavlm_config)

    store = Store()
    if args.target_wav:
        speaker_source = {"kind": "wavlm_ecapa", "target_wav": str(args.target_wav),
                          "target_wav_sha256": sha256_file(args.target_wav),
                          "wavlm_config": str(args.wavlm_config), "wavlm_config_sha256": sha256_file(args.wavlm_config),
                          "caveat": "depends on the reconstructed WavLM config, which is UNVERIFIED (see inspect_wavlm_config.py)"}
        embedding = None
    else:
        if args.spk_embedding:
            embedding = np.load(args.spk_embedding).astype(np.float32).reshape(1, -1)
            speaker_source = {"kind": "fixed_file", "file": str(args.spk_embedding),
                              "sha256": sha256_file(args.spk_embedding)}
        else:
            embedding = np.random.Generator(np.random.PCG64(args.spk_synthetic_seed)).standard_normal((1, 256), dtype=np.float32)
            speaker_source = {"kind": "synthetic_gaussian", "seed": args.spk_synthetic_seed,
                              "caveat": "not derived from any voice; out-of-distribution for the model; smoke fixture only"}
        rt.init_speaker_model = lambda *a, **k: None
        rt.extract_embedding = lambda *a, **k: torch.from_numpy(embedding.copy())

    noise_replay = np.load(args.noise_file).astype(np.float32) if args.noise_file else None
    noise_seed = args.noise_seed if args.noise_seed is not None else args.seed
    noise = NoiseSource(torch, noise_seed, noise_replay, store)
    torch.randn = noise  # restored in finally

    # Upstream loads checkpoints with strict=False and never inspects the result. Record it, so a
    # silent key mismatch (e.g. a zero-initialised projection left untouched) is visible.
    real_load_state_dict = torch.nn.Module.load_state_dict

    def recording_load_state_dict(self, state_dict, strict=True, *a, **k):
        result = real_load_state_dict(self, state_dict, strict, *a, **k)
        store.load_reports.append({"module": type(self).__name__, "strict": bool(strict),
                                   "missing_count": len(result.missing_keys), "unexpected_count": len(result.unexpected_keys),
                                   "missing_keys_first_30": list(result.missing_keys)[:30],
                                   "unexpected_keys_first_30": list(result.unexpected_keys)[:30]})
        return result

    torch.nn.Module.load_state_dict = recording_load_state_dict

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        runner = rt.VCRunner(target_wav=str(args.target_wav) if args.target_wav else "(unused)",
                             device="cpu", model=args.preset)
        runner.asr = AsrRecorder(runner.asr, store)
        runner.vc = DitRecorder(runner.vc, store, args.dump_kv)
        runner.vocoder = VocoderRecorder(runner.vocoder, store)
        rt.kaldi = FbankShim(rt.kaldi, store)

        encode, vc_step, decode = runner._encode_chunk, runner._vc_step, runner._decode_mel

        def encode_rec(*a, **k):
            result = encode(*a, **k)
            store.bn_up.append(None if result is None else _np(result))
            return result

        def vc_step_rec(*a, **k):
            result = vc_step(*a, **k)
            store.mel.append(_np(result))
            return result

        def decode_rec(*a, **k):
            result = decode(*a, **k)
            store.wav_chunks.append(_np(result) if hasattr(result, "detach") else np.asarray(result))
            return result

        runner._encode_chunk, runner._vc_step, runner._decode_mel = encode_rec, vc_step_rec, decode_rec
        output_wav = out_dir / "output.wav"
        runner.process_file(str(args.input), str(output_wav), seed=args.seed)
    finally:
        torch.randn = noise.real_randn
        torch.nn.Module.load_state_dict = real_load_state_dict

    # ---- write fixtures ---------------------------------------------------
    index: dict[str, Any] = {"__root__": out_dir}
    if embedding is None:  # real path: capture what upstream computed
        embedding = _np(runner.vc_spk_emb)
    save_npy(out_dir, "spk_embedding", np.asarray(embedding, dtype=np.float32), index)
    for name, array in flatten_tensors(runner.vc_gtm_kv, "gtm"):
        save_npy(out_dir / "gtm", name, array, index)
    if store.noise_drawn:
        save_npy(out_dir, "noise", np.stack(store.noise_drawn), index)
    for i, arr in enumerate(store.fbank):
        save_npy(out_dir / "fbank", f"call_{i:04d}", arr, index)
    for i, arr in enumerate(store.bn_up):
        if arr is not None:
            save_npy(out_dir / "bn_up", f"call_{i:04d}", arr, index)
    if store.asr:
        for key in store.asr[0]:
            save_npy(out_dir / "asr", key, np.stack([rec[key] for rec in store.asr]), index)
    if store.dit:
        for key in ("x", "cond", "velocity"):
            save_npy(out_dir / "dit", key, np.stack([rec[key] for rec in store.dit]), index)
        for key, dtype in (("t", np.float32), ("r", np.float32), ("offset", np.int64)):
            save_npy(out_dir / "dit", key, np.array([rec[key] for rec in store.dit], dtype=dtype), index)
        if args.dump_kv:
            for i, rec in enumerate(store.dit):
                for j, arr in enumerate(rec.get("kv_in", [])):
                    save_npy(out_dir / "dit_kv", f"step{i:04d}_layer{j}_in", arr, index)
                for j, arr in enumerate(rec.get("kv_out", [])):
                    save_npy(out_dir / "dit_kv", f"step{i:04d}_layer{j}_out", arr, index)
    for i, arr in enumerate(store.mel):
        save_npy(out_dir / "mel", f"chunk_{i:04d}", arr, index)
    for i, rec in enumerate(store.vocoder):
        save_npy(out_dir / "vocoder", f"call_{i:04d}_mel_in", rec["mel_in"], index)
        save_npy(out_dir / "vocoder", f"call_{i:04d}_wav_out", rec["wav_out"], index)
    for i, arr in enumerate(store.wav_chunks):
        save_npy(out_dir / "wav_chunks", f"chunk_{i:04d}", arr, index)

    # ---- self checks --------------------------------------------------------
    checks: dict[str, Any] = {}
    real_kaldi = rt.kaldi._real
    wav, _ = sf.read(str(args.input), dtype="float32")
    whole = _np(real_kaldi.fbank(torch.from_numpy(np.ascontiguousarray(wav)).unsqueeze(0) * (1 << 15),
                                 frame_length=25, frame_shift=10, snip_edges=True, num_mel_bins=80,
                                 energy_floor=0.0, dither=0.0, sample_frequency=16000))
    streamed = np.concatenate(store.fbank, axis=0) if store.fbank else np.zeros((0, 80), np.float32)
    n = min(len(whole), len(streamed))
    checks["streamed_fbank_frames"] = int(len(streamed))
    checks["whole_utterance_fbank_frames"] = int(len(whole))
    checks["fbank_grid_max_abs_diff_over_common_frames"] = float(np.abs(whole[:n] - streamed[:n]).max()) if n else None
    out_samples, out_sr = sf.read(str(output_wav), dtype="float32")
    checks["output_samples"], checks["output_sample_rate"] = int(len(out_samples)), int(out_sr)
    checks["input_samples"] = int(info.frames)
    checks["output_finite"] = bool(np.isfinite(out_samples).all())
    checks["dit_calls"] = len(store.dit)
    checks["offsets_seen_min_max"] = [min(r["offset"] for r in store.dit), max(r["offset"] for r in store.dit)] if store.dit else None
    checks["max_kv_in_frames_seen"] = max((max(s[0][2] for s in r["kv_in_shapes"]) for r in store.dit if r["kv_in_shapes"]), default=0)

    upstream_after = tree_digest(UPSTREAM)
    files = {rel: {**meta, "sha256": sha256_file(out_dir / rel), "size": (out_dir / rel).stat().st_size}
             for rel, meta in sorted(index.items()) if rel != "__root__"}
    files["output.wav"] = {"dtype": "pcm16_or_float_wav", "shape": None, "sha256": sha256_file(output_wav),
                           "size": output_wav.stat().st_size}
    manifest = {
        "profile": PROFILE,
        "profile_note": "primary parity target: upstream runtime/run_rt.py (streaming). Distinct from offline_unseeded_v0 (benchmarks/).",
        "preset": args.preset,
        "model_identity": "single ExVc1 identity; preset = runtime execution configuration",
        "upstream": {"documented_commit": DOCUMENTED_UPSTREAM_COMMIT, "tree_digest_before": upstream_before,
                     "tree_digest_after": upstream_after, "unchanged": upstream_before == upstream_after,
                     "extracted_constants": contract["constants"]},
        "settings": {"seed_passed_to_process_file": args.seed, "noise": ("replayed:" + str(args.noise_file)) if args.noise_file
                     else {"generator": "numpy PCG64 standard_normal float32", "seed": noise_seed},
                     "ode_steps_from_upstream_source": contract["constants"]["ode_steps"], "device": "cpu",
                     "torch_threads": torch.get_num_threads(), "dump_kv": args.dump_kv},
        "input": {"file": str(args.input), "sha256": sha256_file(args.input), "samples": int(info.frames)},
        "speaker_source": speaker_source,
        "assets_verified": asset_report,
        "load_state_dict_reports": store.load_reports,
        "environment": {**environment_info(), "torch_runtime_threads": torch.get_num_threads()},
        "self_checks": checks,
        "files": files,
    }
    write_json_lf(out_dir / "fixture_manifest.json", manifest)
    print(f"Wrote {len(files)} files + fixture_manifest.json to {out_dir}")
    print("self_checks:", checks)
    for rep in store.load_reports:
        flag = "OK" if not (rep["missing_count"] or rep["unexpected_count"]) else "KEY MISMATCH (strict=False hides this)"
        print(f"load_state_dict[{rep['module']}]: missing={rep['missing_count']} unexpected={rep['unexpected_count']}  {flag}")
    if not store.load_reports:
        print("load_state_dict: no calls recorded (checkpoints may be loaded another way); verify manually")
    if upstream_before != upstream_after:
        print("ERROR: upstream tree changed during the run", file=sys.stderr)
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
