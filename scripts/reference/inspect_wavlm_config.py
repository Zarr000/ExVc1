"""Verify the reconstructed WavLM configuration (``wavlm_large_cfg.pt``).

STATUS OF THE CONCERN: **UNVERIFIED** until this tool has been run with the
*original* WavLM-Large checkpoint and every difference has been explained.

Why: ``assets/upstream-models/wavlm_large_cfg.pt`` was reconstructed by
``scripts/run_python_baseline.py::wavlm_large_config`` because the upstream
download URL for ``WavLM-Large.pt`` returned 404. Upstream's own procedure
(``upstream/MeanVC2/initialization.py``) *extracts* the config from the ``cfg``
key of that original checkpoint. Upstream then loads the fine-tuned weights with
``load_state_dict(strict=False)`` (``runtime/src/speaker.py``), which silently
ignores missing/unexpected keys, so a wrong config can go unnoticed.

Rules this tool follows
-----------------------
* The authority is the configuration embedded in the original checkpoint
  (``--original-checkpoint``). Hugging Face configuration fields are NOT treated
  as interchangeable with fairseq/s3prl fields; no mapping is assumed.
* Architecture claims are made from the *weights* (tensor shapes of the
  convolutional feature extractor in the fine-tuned checkpoint), not from names.
* A config difference is reported as a difference. Whether it changes behavior is
  decided from (a) the key/shape evidence and (b) the optional embedding A/B test,
  and the verdict stays UNVERIFIED where evidence is missing.

Stages
------
1. Field-by-field diff: ``wavlm_large_cfg.pt`` vs original checkpoint ``cfg`` (needs the original).
2. Weight-derived architecture of the conv feature extractor in the fine-tuned ``.pth``:
   how many of the 7 conv layers own a 1-D (normalization) parameter. One layer is
   consistent with a group-norm-first-layer extractor; seven with per-layer norms.
3. ``strict=False`` load report for each config variant (``--build-model``): the missing /
   unexpected key lists that upstream never prints.
4. How s3prl's expert consumes ``cfg.normalize`` (source excerpt).
5. Optional A/B: embeddings from the same wav under each variant (``--ab-wav``). This shows
   *sensitivity* only; correctness needs the original config.

Needs torch (and s3prl for stages 3-5). The pure functions (``diff_cfg``,
``classify_conv_norms``) are unit-tested without torch.

Usage (on the machine holding the weights):
    python scripts/reference/inspect_wavlm_config.py \
        --original-checkpoint /path/to/WavLM-Large.pt --build-model --out wavlm_cfg_report.json
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import MODEL_DIR, UPSTREAM, sha256_file, write_json_lf  # noqa: E402

# Fields whose value changes the *shape or structure of the weights* if wrong, versus
# fields that only change numerical behavior without changing any tensor name/shape.
STRUCTURAL_FIELDS = {"extractor_mode", "encoder_layers", "encoder_embed_dim", "encoder_ffn_embed_dim",
                     "encoder_attention_heads", "layer_norm_first", "conv_feature_layers", "conv_bias",
                     "conv_pos", "conv_pos_groups", "relative_position_embedding", "num_buckets",
                     "max_distance", "gru_rel_pos"}


def diff_cfg(reconstructed: Mapping[str, Any], original: Mapping[str, Any]) -> dict[str, Any]:
    """Field-by-field comparison. Values are compared with ``==`` after bool/int normalisation
    only where Python already treats them as equal; nothing is coerced beyond that."""
    keys = sorted(set(reconstructed) | set(original))
    only_rec = [k for k in keys if k in reconstructed and k not in original]
    only_orig = [k for k in keys if k in original and k not in reconstructed]
    differing = {k: {"reconstructed": reconstructed[k], "original": original[k],
                     "structural": k in STRUCTURAL_FIELDS}
                 for k in keys if k in reconstructed and k in original and reconstructed[k] != original[k]}
    return {"equal": not (only_rec or only_orig or differing),
            "fields_only_in_reconstructed": only_rec,
            "fields_only_in_original": only_orig,
            "fields_with_different_values": differing}


_CONV_RE = re.compile(r"(?:^|\.)feature_extractor\.conv_layers\.(\d+)\.(.+)$")


def classify_conv_norms(shapes: Mapping[str, Sequence[int]]) -> dict[str, Any]:
    """From ``{param_name: shape}`` decide how many conv-feature-extractor layers own a
    1-D parameter (i.e. a normalization weight/bias). Conv kernels are 3-D.

    The classification is purely shape-based, so it does not depend on remembering any
    framework's key naming for the norm modules.
    """
    per_layer: dict[int, dict[str, list[int]]] = {}
    for name, shape in shapes.items():
        match = _CONV_RE.search(name)
        if match:
            per_layer.setdefault(int(match.group(1)), {})[match.group(2)] = list(shape)
    layers_with_1d = sorted(i for i, params in per_layer.items() if any(len(s) == 1 for s in params.values()))
    n_layers = len(per_layer)
    if n_layers == 0:
        mode = "no_conv_feature_extractor_keys_found"
    elif layers_with_1d == [0] and n_layers > 1:
        mode = "norm_parameters_on_first_conv_layer_only"
    elif layers_with_1d == sorted(per_layer):
        mode = "norm_parameters_on_every_conv_layer"
    else:
        mode = "unrecognised_pattern"
    return {"conv_layer_count": n_layers, "layers_with_1d_params": layers_with_1d,
            "pattern": mode, "per_layer": {str(k): v for k, v in sorted(per_layer.items())}}


def verdict(original_supplied: bool, cfg_diff: dict[str, Any] | None, arch: dict[str, Any],
            load_reports: dict[str, Any]) -> dict[str, Any]:
    reasons: list[str] = []
    status = "UNVERIFIED"
    if not original_supplied:
        reasons.append("original WavLM-Large checkpoint not supplied: reconstructed config cannot be validated")
    elif cfg_diff is not None and cfg_diff["equal"]:
        reasons.append("reconstructed config equals the original checkpoint's embedded config (all fields)")
        status = "CONFIG_MATCHES_ORIGINAL"
    elif cfg_diff is not None:
        structural = [k for k, v in cfg_diff["fields_with_different_values"].items() if v["structural"]]
        reasons.append(f"configs differ in {sorted(cfg_diff['fields_with_different_values'])}; "
                       f"structural fields among them: {structural}")
        status = "CONFIG_DIFFERS_FROM_ORIGINAL"
    for name, rep in load_reports.items():
        if rep.get("error"):
            reasons.append(f"variant '{name}': load failed ({rep['error']})")
        elif rep.get("missing_count") or rep.get("unexpected_count"):
            reasons.append(f"variant '{name}': strict=False silently skipped {rep['missing_count']} missing / "
                           f"{rep['unexpected_count']} unexpected keys")
    reasons.append(f"weights show conv-extractor pattern: {arch['pattern']}")
    return {"status": status, "reasons": reasons,
            "note": "Behavioral impact is not concluded here. A difference in a non-structural field such as "
                    "'normalize' changes no tensor name or shape and can only be judged against the original config."}


# ---------------------------------------------------------------------------
# torch-dependent part
# ---------------------------------------------------------------------------

def _torch_load(path: Path, allow_unsafe: bool):
    import torch
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001
        if not allow_unsafe:
            raise SystemExit(
                f"Could not load {path} with weights_only=True ({type(exc).__name__}: {exc}).\n"
                "Re-run with --allow-unsafe-pickle ONLY if you trust this file's origin: it executes pickled code.")
        return torch.load(path, map_location="cpu", weights_only=False)


def _speaker_module():
    sys.path.insert(0, str(UPSTREAM / "runtime"))
    import importlib
    return importlib.import_module("src.speaker")


def _s3prl_normalize_excerpt() -> list[str]:
    try:
        import inspect
        from s3prl.upstream.wavlm.expert import UpstreamExpert
        lines = inspect.getsource(UpstreamExpert.forward).splitlines()
        return [ln.rstrip() for ln in lines if "normalize" in ln or "layer_norm" in ln or "pad_sequence" in ln]
    except Exception as exc:  # noqa: BLE001
        return [f"<unavailable: {type(exc).__name__}: {exc}>"]


def _load_variant(spk_mod, cfg_path: Path, state: Mapping[str, Any]) -> dict[str, Any]:
    import torch
    report: dict[str, Any] = {"cfg_path": str(cfg_path)}
    try:
        model = spk_mod.ECAPA_TDNN_SMALL(feat_dim=1024, emb_dim=256, feat_type="wavlm_large",
                                         feature_selection="hidden_states", update_extract=False,
                                         config_path=str(cfg_path))
        result = model.load_state_dict(dict(state), strict=False)
        report.update({"missing_count": len(result.missing_keys), "unexpected_count": len(result.unexpected_keys),
                       "missing_keys_first_30": list(result.missing_keys)[:30],
                       "unexpected_keys_first_30": list(result.unexpected_keys)[:30]})
        model.eval()
        report["_model"] = model
    except RuntimeError as exc:  # shape mismatches raise even with strict=False
        report["error"] = f"RuntimeError: {str(exc)[:600]}"
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reconstructed-cfg", type=Path, default=MODEL_DIR / "wavlm_large_cfg.pt")
    parser.add_argument("--finetune-ckpt", type=Path, default=MODEL_DIR / "wavlm_large_finetune.pth")
    parser.add_argument("--original-checkpoint", type=Path, default=None,
                        help="original fairseq WavLM-Large.pt (its 'cfg' key is the authority)")
    parser.add_argument("--allow-unsafe-pickle", action="store_true")
    parser.add_argument("--build-model", action="store_true", help="stage 3: build ECAPA+WavLM per variant and report strict=False keys")
    parser.add_argument("--ab-wav", type=Path, default=None, help="stage 5: 16 kHz wav for an embedding A/B between variants")
    parser.add_argument("--scratch-dir", type=Path, default=Path("wavlm_cfg_scratch"),
                        help="where temporary variant cfg files are written (never inside upstream/ or assets/)")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    import torch

    rec_cfg = dict(_torch_load(args.reconstructed_cfg, args.allow_unsafe_pickle))
    report: dict[str, Any] = {"reconstructed_cfg_path": str(args.reconstructed_cfg),
                              "reconstructed_cfg_sha256": sha256_file(args.reconstructed_cfg),
                              "reconstructed_cfg": rec_cfg}

    orig_cfg = None
    if args.original_checkpoint:
        ckpt = _torch_load(args.original_checkpoint, args.allow_unsafe_pickle)
        orig_cfg = dict(ckpt.get("cfg", ckpt.get("config", {})))
        if not orig_cfg:
            raise SystemExit("original checkpoint has no 'cfg'/'config' key; cannot use it as the authority")
        report["original_checkpoint_sha256"] = sha256_file(args.original_checkpoint)
        report["original_cfg"] = orig_cfg
    cfg_diff = diff_cfg(rec_cfg, orig_cfg) if orig_cfg is not None else None
    report["cfg_diff"] = cfg_diff
    print("Stage 1 - config diff:", "original not supplied" if cfg_diff is None else cfg_diff)

    raw = _torch_load(args.finetune_ckpt, args.allow_unsafe_pickle)
    state = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
    report["finetune_ckpt_sha256"] = sha256_file(args.finetune_ckpt)
    report["finetune_ckpt_embeds_cfg"] = bool(isinstance(raw, dict) and ("cfg" in raw or "config" in raw))
    shapes = {k: tuple(v.shape) for k, v in state.items() if hasattr(v, "shape")}
    arch = classify_conv_norms(shapes)
    report["weight_derived_conv_extractor"] = arch
    print("Stage 2 - conv extractor from weights:", arch["pattern"], "layers_with_1d_params=", arch["layers_with_1d_params"])
    print("          reconstructed cfg extractor_mode =", rec_cfg.get("extractor_mode"),
          "| normalize =", rec_cfg.get("normalize"),
          "| original extractor_mode =", None if orig_cfg is None else orig_cfg.get("extractor_mode"))

    load_reports: dict[str, Any] = {}
    models: dict[str, Any] = {}
    if args.build_model:
        spk_mod = _speaker_module()
        args.scratch_dir.mkdir(parents=True, exist_ok=True)
        variants = {"reconstructed": args.reconstructed_cfg}
        if orig_cfg is not None:
            original_path = args.scratch_dir / "original_cfg.pt"
            torch.save(orig_cfg, original_path)
            variants["original"] = original_path
        for name, path in variants.items():
            rep = _load_variant(spk_mod, path, state)
            models[name] = rep.pop("_model", None)
            load_reports[name] = rep
            print(f"Stage 3 - variant '{name}':", {k: v for k, v in rep.items() if k.endswith('_count') or k == 'error'})
    report["strict_false_load_reports"] = load_reports
    report["s3prl_forward_excerpt"] = _s3prl_normalize_excerpt()
    print("Stage 4 - s3prl forward excerpt:", *report["s3prl_forward_excerpt"], sep="\n    ")

    if args.ab_wav and len(models) >= 2 and all(models.values()):
        spk_mod = _speaker_module()
        embs = {n: spk_mod.extract_embedding(m, str(args.ab_wav), device="cpu").detach().numpy().ravel()
                for n, m in models.items()}
        a, b = embs["reconstructed"], embs["original"]
        cosine = float((a @ b) / ((a @ a) ** 0.5 * (b @ b) ** 0.5))
        report["ab_embedding"] = {"wav": str(args.ab_wav), "cosine_reconstructed_vs_original": cosine,
                                  "max_abs_diff": float(abs(a - b).max()),
                                  "note": "sensitivity only; does not establish which config is correct"}
        print("Stage 5 - A/B:", report["ab_embedding"])

    report["verdict"] = verdict(args.original_checkpoint is not None, cfg_diff, arch, load_reports)
    print("\nVERDICT:", report["verdict"]["status"])
    for reason in report["verdict"]["reasons"]:
        print("  -", reason)
    if args.out:
        write_json_lf(args.out, report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
