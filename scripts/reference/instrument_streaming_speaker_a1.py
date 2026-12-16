#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_ROOT = ROOT / "upstream" / "MeanVC2"
UPSTREAM_RUNTIME = UPSTREAM_ROOT / "runtime"
UPSTREAM_SPEAKER = UPSTREAM_RUNTIME / "src" / "speaker.py"
UPSTREAM_RUN_RT = UPSTREAM_RUNTIME / "run_rt.py"
UPSTREAM_PREPROCESS_ECAPA = UPSTREAM_ROOT / "preprocess" / "models" / "ecapa_tdnn.py"
UPSTREAM_VERIFICATION = UPSTREAM_ROOT / "src" / "eval" / "verification.py"
EXPORT_SPEAKER_PROBE = ROOT / "scripts" / "export_speaker_probe.py"
EXPORT_ECAPA_PROBE = ROOT / "scripts" / "export_ecapa_probe.py"
ASSET_MANIFEST = ROOT / "assets" / "manifest.json"
DEFAULT_ASSET_DIR = ROOT / "assets" / "upstream-models"
DEFAULT_REFERENCE = ROOT / "tests" / "fixtures" / "authorized_synthetic_reference.wav"

REQUIRED_ASSETS = {
    "wavlm_finetune": "wavlm_large_finetune.pth",
    "wavlm_config": "wavlm_large_cfg.pt",
}
EXPECTED_LOAD_REPORT = {
    "missing_keys": [],
    "unexpected_keys": ["loss_calculator.projection.weight"],
}


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def package_info(distribution: str, import_name: str | None = None) -> dict[str, Any]:
    import_name = import_name or distribution
    present = importlib.util.find_spec(import_name) is not None
    try:
        version = importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        version = None
    return {"import_name": import_name, "available": present, "version": version}


def build_preflight(asset_dir: Path, reference_wav: Path) -> dict[str, Any]:
    """Check the exact manifest assets and runtime prerequisites, without torch."""
    report: dict[str, Any] = {
        "status": "ok",
        "repository_root": str(ROOT),
        "asset_manifest": str(ASSET_MANIFEST),
        "assets": {},
        "dependencies": {},
        "reference_wav": {"path": str(reference_wav), "exists": reference_wav.is_file()},
        "source_files": {
            "runtime_speaker_py": {"path": str(UPSTREAM_SPEAKER), "exists": UPSTREAM_SPEAKER.is_file()},
            "runtime_run_rt_py": {"path": str(UPSTREAM_RUN_RT), "exists": UPSTREAM_RUN_RT.is_file()},
        },
        "notes": [
            "The separate Microsoft WavLM-Large.pt base checkpoint is not required when the matching config is supplied.",
            "The ECAPA-only ONNX graph is not used; A1 instruments the upstream PyTorch streaming speaker path.",
        ],
    }

    if not ASSET_MANIFEST.is_file():
        report["status"] = "blocked"
        report["manifest_error"] = f"Missing asset manifest: {ASSET_MANIFEST}"
        return report

    assets = read_json(ASSET_MANIFEST).get("assets", {})
    for key, expected_filename in REQUIRED_ASSETS.items():
        entry = assets.get(key)
        if not entry:
            report["assets"][key] = {
                "status": "not_in_manifest",
                "expected_filename": expected_filename,
            }
            report["status"] = "blocked"
            continue
        filename = entry.get("filename")
        path = asset_dir / expected_filename
        record: dict[str, Any] = {
            "filename": filename,
            "path": str(path),
            "expected_size_bytes": entry.get("size"),
            "expected_sha256": str(entry.get("sha256", "")).lower(),
        }
        if filename != expected_filename:
            record["status"] = "manifest_filename_mismatch"
        elif not path.is_file():
            record["status"] = "missing"
        else:
            record["actual_size_bytes"] = path.stat().st_size
            if record["actual_size_bytes"] != entry.get("size"):
                record["status"] = "size_mismatch"
            else:
                record["actual_sha256"] = sha256_file(path)
                record["status"] = (
                    "verified"
                    if record["actual_sha256"] == record["expected_sha256"]
                    else "sha256_mismatch"
                )
        if record["status"] != "verified":
            report["status"] = "blocked"
        report["assets"][key] = record

    dependencies = {
        "torch": package_info("torch"),
        "torchaudio": package_info("torchaudio"),
        "numpy": package_info("numpy"),
        "soundfile": package_info("soundfile"),
        "s3prl": package_info("s3prl"),
        "fairseq": package_info("fairseq"),
        "omegaconf": package_info("omegaconf"),
    }
    report["dependencies"] = dependencies
    missing_dependencies = [name for name, item in dependencies.items() if not item["available"]]
    if missing_dependencies:
        report["missing_dependencies"] = missing_dependencies
        report["status"] = "blocked"

    def version_tuple(value: str | None) -> tuple[int, int, int] | None:
        if not value:
            return None
        match = re.match(r"^(\d+)\.(\d+)(?:\.(\d+))?", value)
        if not match:
            return None
        return (int(match.group(1)), int(match.group(2)), int(match.group(3) or 0))

    constraints = {
        "torch": "==2.5.1",
        "torchaudio": "==2.5.1",
        "numpy": ">=1.26,<2.1",
        "soundfile": ">=0.12",
        "s3prl": ">=0.4",
        "fairseq": ">=0.12",
        "omegaconf": ">=2.3",
    }
    checks: dict[str, Any] = {}
    for name, constraint in constraints.items():
        parsed = version_tuple(dependencies[name]["version"])
        okay = False
        if parsed is not None:
            if constraint == "==2.5.1":
                okay = parsed == (2, 5, 1)
            elif constraint == ">=1.26,<2.1":
                okay = (1, 26, 0) <= parsed < (2, 1, 0)
            else:
                minimum = version_tuple(constraint[2:])
                okay = minimum is not None and parsed >= minimum
        checks[name] = {"required": constraint, "installed": dependencies[name]["version"],
                        "status": "ok" if okay else "mismatch_or_missing"}
        if not okay:
            report["status"] = "blocked"
    report["dependency_version_checks"] = checks

    if not reference_wav.is_file():
        report["status"] = "blocked"
    for source_name, source_record in report["source_files"].items():
        if not source_record["exists"]:
            report["status"] = "blocked"
            report.setdefault("missing_source_files", []).append(source_name)

    return report


def configure_determinism(seed: int, device: str) -> None:
    if device.startswith("cuda"):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(1)
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def tensor_to_numpy(tensor: Any):
    import numpy as np

    if not hasattr(tensor, "detach"):
        raise TypeError(f"Expected a torch tensor, got {type(tensor).__name__}")
    value = tensor.detach().cpu().contiguous().numpy()
    return np.asarray(value)


def _tensor_clone(value: Any) -> Any:
    if not hasattr(value, "detach"):
        raise TypeError(f"Expected tensor in speaker trace, got {type(value).__name__}")
    return value.detach().clone()


def aggregate_hidden_states(hidden_states: list[Any] | tuple[Any, ...], feature_weight: Any):
    """Apply the exact source softmax/stack/weighted-sum/transpose expression."""
    import torch
    import torch.nn.functional as F

    logits = feature_weight.detach()
    weights = F.softmax(feature_weight, dim=-1)
    norm_weights = weights.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
    stacked = torch.stack(list(hidden_states), dim=0)
    weighted_btc = (norm_weights * stacked).sum(dim=0)
    weighted_bct_eps = torch.transpose(weighted_btc, 1, 2) + 1e-6
    return logits, weights.detach(), weighted_btc, weighted_bct_eps


class SpeakerTrace:
    """Passive forward-hook collector for upstream ECAPA_TDNN."""

    def __init__(self, model: Any):
        self.model = model
        self.handles: list[Any] = []
        self.values: dict[str, Any] = {}

    def _put(self, name: str, value: Any) -> None:
        self.values[name] = _tensor_clone(value)

    def clear(self) -> None:
        self.values.clear()

    def attach(self) -> None:
        model = self.model

        def root_pre(_module: Any, inputs: tuple[Any, ...]) -> None:
            self._put("waveform_post_downmix_resample", inputs[0])

        expert = model.feature_extract
        if not hasattr(expert, "_hook_hiddens"):
            raise AttributeError(
                "UpstreamExpert exposes no '_hook_hiddens' buffer; the installed S3PRL "
                "interface differs from the pinned 0.4.18 contract."
            )

        def encoder_post(_module: Any, _inputs: tuple[Any, ...], _output: Any) -> None:
            entries = list(expert._hook_hiddens)
            if len(entries) != int(model.feat_num):
                raise RuntimeError(
                    "S3PRL hook buffer holds "
                    f"{len(entries)} entries; expected model.feat_num={model.feat_num}. "
                    "Hook ordering inside the WavLM encoder is not as assumed."
                )
            self.values["feature_extract_output"] = {
                "hidden_states": tuple(tensor for _, tensor in entries),
                "_hidden_states_info": tuple(name for name, _ in entries),
                "last_hidden_state": entries[-1][1],
            }

        def instance_pre(_module: Any, inputs: tuple[Any, ...]) -> None:
            self._put("instance_norm_input_bct", inputs[0])

        def instance_post(_module: Any, _inputs: tuple[Any, ...], output: Any) -> None:
            self._put("instance_norm_output_bct", output)

        def conv_pre(_module: Any, inputs: tuple[Any, ...]) -> None:
            self._put("ecapa_conv_input_bct", inputs[0])

        def pooling_pre(_module: Any, inputs: tuple[Any, ...]) -> None:
            self._put("ecapa_conv_relu_output_bct", inputs[0])

        self.handles.append(model.register_forward_pre_hook(root_pre))
        self.handles.append(expert.model.encoder.register_forward_hook(encoder_post))
        self.handles.append(model.instance_norm.register_forward_pre_hook(instance_pre))
        self.handles.append(model.instance_norm.register_forward_hook(instance_post))
        self.handles.append(model.conv.register_forward_pre_hook(conv_pre))
        self.handles.append(model.pooling.register_forward_pre_hook(pooling_pre))

        for name in ("layer1", "layer2", "layer3", "layer4", "conv", "pooling", "bn", "linear"):
            module = getattr(model, name)

            def make_hook(module_name: str):
                def hook(_module: Any, _inputs: tuple[Any, ...], output: Any) -> None:
                    self._put(f"ecapa_{module_name}_output", output)
                return hook

            self.handles.append(module.register_forward_hook(make_hook(name)))

        self.handles.append(model.register_forward_hook(
            lambda _module, _inputs, output: self._put("model_forward_output", output)
        ))

    def detach(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def finalize(self) -> dict[str, Any]:
        """Derive the source aggregation observables and cross-check its input."""
        import torch

        output = self.values.pop("feature_extract_output", None)
        if output is None:
            raise RuntimeError("WavLM feature extractor hook did not run")
        selected = output.get(self.model.feature_selection)
        if not isinstance(selected, (list, tuple)):
            raise TypeError(
                f"Expected feature_extract['{self.model.feature_selection}'] to be a list/tuple; "
                f"got {type(selected).__name__}"
            )
        hidden_states = list(selected)
        if not hidden_states:
            raise RuntimeError("WavLM returned an empty hidden-state sequence")
        if len(hidden_states) != int(self.model.feat_num):
            raise RuntimeError(
                f"Hidden-state count mismatch: returned {len(hidden_states)}, "
                f"model.feat_num={self.model.feat_num}"
            )

        shapes = [tuple(item.shape) for item in hidden_states]
        if any(len(shape) != 3 for shape in shapes):
            raise RuntimeError(f"Expected each hidden state [B,T,C], got {shapes}")
        if len(set(shapes)) != 1:
            raise RuntimeError(f"WavLM hidden-state shapes differ and cannot be stacked: {shapes}")
        if shapes[0][0] != 1 or shapes[0][2] != 1024:
            raise RuntimeError(f"Expected hidden state [1,T,1024], got {shapes[0]}")

        logits, weights, weighted_btc, weighted_bct_eps = aggregate_hidden_states(
            hidden_states, self.model.feature_weight
        )

        observed_instance_input = self.values.get("instance_norm_input_bct")
        if observed_instance_input is None:
            raise RuntimeError("InstanceNorm pre-hook did not run")
        if tuple(observed_instance_input.shape) != tuple(weighted_bct_eps.shape):
            raise RuntimeError(
                "Weighted feature aggregation shape does not match actual InstanceNorm input: "
                f"{tuple(weighted_bct_eps.shape)} vs {tuple(observed_instance_input.shape)}"
            )
        aggregation_max_abs = float((observed_instance_input - weighted_bct_eps).abs().max().item())
        aggregation_exact = bool(torch.equal(observed_instance_input, weighted_bct_eps))
        if not aggregation_exact:
            raise RuntimeError(
                "Recomputed weighted aggregation differs from the actual InstanceNorm input "
                f"(max_abs={aggregation_max_abs:.9g}); the reference contract may have changed."
            )

        self.values["feature_weight_logits"] = logits
        self.values["feature_weight_softmax"] = weights.detach()
        self.values["weighted_aggregation_btc"] = weighted_btc
        self.values["weighted_aggregation_bct_plus_eps"] = weighted_bct_eps
        self.values["wavlm_hidden_states"] = hidden_states

        required = {
            "waveform_post_downmix_resample",
            "instance_norm_output_bct",
            "ecapa_layer1_output",
            "ecapa_layer2_output",
            "ecapa_layer3_output",
            "ecapa_layer4_output",
            "ecapa_conv_input_bct",
            "ecapa_conv_output",
            "ecapa_conv_relu_output_bct",
            "ecapa_pooling_output",
            "ecapa_bn_output",
            "ecapa_linear_output",
            "model_forward_output",
        }
        missing = sorted(required - set(self.values))
        if missing:
            raise RuntimeError(f"Missing expected trace tensors: {missing}")

        model_output = self.values["model_forward_output"]
        linear_output = self.values["ecapa_linear_output"]
        if not torch.equal(model_output, linear_output):
            raise RuntimeError("ECAPA linear output differs from model forward output")
        if tuple(model_output.shape) != (1, 256):
            raise RuntimeError(f"Expected raw speaker embedding [1,256], got {tuple(model_output.shape)}")

        return {
            "values": self.values,
            "hidden_state_shapes": [list(shape) for shape in shapes],
            "hidden_state_count": len(hidden_states),
            "aggregation_matches_instance_norm_input_exactly": aggregation_exact,
            "aggregation_max_abs_difference": aggregation_max_abs,
        }


def capture_state_dict_load(torch: Any):
    """Context manager that observes the root ECAPA load_state_dict result."""
    from contextlib import contextmanager

    @contextmanager
    def manager():
        original = torch.nn.Module.load_state_dict
        reports: list[dict[str, Any]] = []

        def wrapped(module: Any, state_dict: Any, *args: Any, **kwargs: Any):
            result = original(module, state_dict, *args, **kwargs)
            if module.__class__.__name__ == "ECAPA_TDNN":
                reports.append({
                    "missing_keys": list(result.missing_keys),
                    "unexpected_keys": list(result.unexpected_keys),
                    "strict_argument": kwargs.get("strict", args[0] if args else True),
                })
            return result

        torch.nn.Module.load_state_dict = wrapped
        try:
            yield reports
        finally:
            torch.nn.Module.load_state_dict = original

    return manager()


def environment_report(torch: Any, device: str) -> dict[str, Any]:
    import numpy as np
    import soundfile as sf
    import torchaudio

    try:
        s3prl_version = importlib.metadata.version("s3prl")
    except importlib.metadata.PackageNotFoundError:
        s3prl_version = None
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "torch": torch.__version__,
        "torchaudio": torchaudio.__version__,
        "numpy": np.__version__,
        "soundfile": sf.__version__,
        "s3prl": s3prl_version,
        "device": device,
        "torch_threads": torch.get_num_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_enabled": torch.backends.cudnn.enabled,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
    }


def save_trace(output_dir: Path, values: dict[str, Any], metadata: dict[str, Any]) -> dict[str, Any]:
    import numpy as np

    files: dict[str, Any] = {}
    for name, value in values.items():
        if name == "wavlm_hidden_states":
            for index, tensor in enumerate(value):
                if index < len(value) - 1:
                    filename = f"wavlm/hidden_state_{index:02d}_encoder_layer_{index:02d}_input.npy"
                else:
                    filename = f"wavlm/hidden_state_{index:02d}_encoder_output.npy"
                _save_array(output_dir, filename, tensor_to_numpy(tensor), files)
            continue
        filename = _array_filename(name)
        _save_array(output_dir, filename, tensor_to_numpy(value), files)

    metadata["files"] = files
    manifest_path = output_dir / "fixture_manifest.json"
    manifest_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return {"manifest": str(manifest_path), "file_count": len(files)}


def _array_filename(name: str) -> str:
    names = {
        "waveform_post_downmix_resample": "input/waveform_post_downmix_resample.npy",
        "feature_weight_logits": "wavlm/feature_weight_logits.npy",
        "feature_weight_softmax": "wavlm/feature_weight_softmax.npy",
        "weighted_aggregation_btc": "wavlm/weighted_aggregation_btc.npy",
        "weighted_aggregation_bct_plus_eps": "wavlm/weighted_aggregation_bct_plus_eps.npy",
        "instance_norm_input_bct": "ecapa/instance_norm_input_bct.npy",
        "instance_norm_output_bct": "ecapa/instance_norm_output_bct.npy",
        "ecapa_layer1_output": "ecapa/layer1_output.npy",
        "ecapa_layer2_output": "ecapa/layer2_output.npy",
        "ecapa_layer3_output": "ecapa/layer3_output.npy",
        "ecapa_layer4_output": "ecapa/layer4_output.npy",
        "ecapa_conv_input_bct": "ecapa/conv_input_concat_layer2_3_4.npy",
        "ecapa_conv_output": "ecapa/conv_pre_relu_output.npy",
        "ecapa_conv_relu_output_bct": "ecapa/conv_post_relu_output.npy",
        "ecapa_pooling_output": "ecapa/pooling_output.npy",
        "ecapa_bn_output": "ecapa/bn_output.npy",
        "ecapa_linear_output": "ecapa/raw_embedding.npy",
        "model_forward_output": "ecapa/model_forward_output.npy",
        "public_extract_embedding_return": "ecapa/public_extract_embedding_return.npy",
    }
    if name not in names:
        raise KeyError(f"No output filename mapping for trace tensor {name!r}")
    return names[name]


def _save_array(output_dir: Path, relative: str, array: Any, files: dict[str, Any]) -> None:
    import numpy as np

    destination = output_dir / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.save(destination, array, allow_pickle=False)
    files[relative] = {
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "size_bytes": destination.stat().st_size,
        "sha256": sha256_file(destination),
    }


def _run(args: argparse.Namespace, preflight: dict[str, Any]) -> int:
    import numpy as np
    import soundfile as sf
    import torch

    configure_determinism(args.seed, args.device)

    sys.path.insert(0, str(UPSTREAM_RUNTIME / "src"))
    from speaker import extract_embedding, init_speaker_model  # type: ignore[import-not-found]

    with capture_state_dict_load(torch) as load_reports:
        model = init_speaker_model(
            ckpt_path=str(args.asset_dir / REQUIRED_ASSETS["wavlm_finetune"]),
            device=args.device,
            wavlm_config=str(args.asset_dir / REQUIRED_ASSETS["wavlm_config"]),
        )
    if len(load_reports) != 1:
        raise RuntimeError(f"Expected one root ECAPA checkpoint load, observed {len(load_reports)}")
    load_report = load_reports[0]
    if load_report.get("strict_argument") is not False:
        raise RuntimeError(f"Expected the upstream checkpoint loader to use strict=False, got {load_report}")
    if load_report["missing_keys"] != EXPECTED_LOAD_REPORT["missing_keys"] or \
            load_report["unexpected_keys"] != EXPECTED_LOAD_REPORT["unexpected_keys"]:
        raise RuntimeError(
            "Checkpoint load incompatibility differs from the documented exact checkpoint contract: "
            f"{load_report}"
        )

    model.eval()
    trace = SpeakerTrace(model)
    trace.attach()
    passes: list[dict[str, Any]] = []
    try:
        for pass_index in range(args.repeat_count):
            trace.clear()
            with torch.no_grad():
                embedding = extract_embedding(model, str(args.reference_wav), device=args.device)
            result = trace.finalize()
            if not torch.equal(embedding.detach(), result["values"]["ecapa_linear_output"]):
                raise RuntimeError("extract_embedding result is not the raw ECAPA linear output")
            result["values"]["public_extract_embedding_return"] = embedding.detach().clone()
            result["pass_index"] = pass_index
            passes.append(result)
    finally:
        trace.detach()

    baseline = passes[0]["values"]
    reproducibility: dict[str, Any] = {"pass_count": len(passes), "bitwise_identical": True, "tensors": {}}
    for pass_index, current in enumerate(passes[1:], start=1):
        if baseline.keys() != current["values"].keys():
            raise RuntimeError("Trace tensor names differ between repeated runs")
        for name in sorted(baseline):
            left_value = baseline[name]
            right_value = current["values"][name]
            left_items = left_value if isinstance(left_value, (list, tuple)) else [left_value]
            right_items = right_value if isinstance(right_value, (list, tuple)) else [right_value]
            if len(left_items) != len(right_items):
                raise RuntimeError(f"Trace sequence length differs for {name}")
            comparisons = []
            for item_index, (left_item, right_item) in enumerate(zip(left_items, right_items)):
                left = tensor_to_numpy(left_item)
                right = tensor_to_numpy(right_item)
                same = bool(np.array_equal(left, right))
                max_abs = float(np.max(np.abs(left.astype(np.float64) - right.astype(np.float64)))) if left.size else 0.0
                comparisons.append({
                    "item_index": item_index,
                    "bitwise_identical": same,
                    "max_abs_difference": max_abs,
                })
                if not same:
                    reproducibility["bitwise_identical"] = False
            reproducibility["tensors"][name] = {
                "repeat_index": pass_index,
                "items": comparisons,
                "bitwise_identical": all(item["bitwise_identical"] for item in comparisons),
            }
    if not reproducibility["bitwise_identical"]:
        raise RuntimeError(f"Repeated speaker extraction was not bitwise identical: {reproducibility}")

    input_info = sf.info(str(args.reference_wav))
    embedding = tensor_to_numpy(baseline["ecapa_linear_output"])
    output_dir = args.output
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing trace directory: {output_dir}")
    output_dir.mkdir(parents=True)

    saved_values = dict(baseline)
    metadata = {
        "profile": "exvc1_speaker_a1_trace_v1",
        "status": "completed",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "upstream_commit": "13acf84c1bf135ea5edad9c245b345289b06b33e",
        "reference_path": str(args.reference_wav),
        "reference_sha256": sha256_file(args.reference_wav),
        "reference_audio_header": {
            "samplerate": input_info.samplerate,
            "channels": input_info.channels,
            "frames": input_info.frames,
            "duration_seconds": input_info.duration,
            "subtype": input_info.subtype,
        },
        "post_read_downmix_resample_waveform_shape": list(baseline["waveform_post_downmix_resample"].shape),
        "speaker_checkpoint_load_report": load_report,
        "checkpoint_and_config_preflight": preflight["assets"],
        "checkpoint_load_contract": "strict=False; expected zero missing keys and one unused training-only loss_calculator.projection.weight key",
        "speaker_output_contract": {
            "shape": list(embedding.shape),
            "l2_norm": float(np.linalg.norm(embedding.astype(np.float64), axis=-1)[0]),
            "normalization_applied": False,
            "meaning": "raw ECAPA linear projection; no L2 normalization",
        },
        "wavlm_hidden_state_count": passes[0]["hidden_state_count"],
        "wavlm_hidden_state_shapes": passes[0]["hidden_state_shapes"],
        "feature_weight_sum": float(tensor_to_numpy(baseline["feature_weight_softmax"]).sum()),
        "aggregation_matches_actual_instance_norm_input_exactly": passes[0]["aggregation_matches_instance_norm_input_exactly"],
        "aggregation_max_abs_difference": passes[0]["aggregation_max_abs_difference"],
        "reproducibility": reproducibility,
        "settings": {
            "seed": args.seed,
            "device": args.device,
            "torch_threads": torch.get_num_threads(),
            "repeat_count": args.repeat_count,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cudnn_enabled": torch.backends.cudnn.enabled,
        },
        "environment": environment_report(torch, args.device),
        "source_sha256": {
            "runtime_speaker_py": sha256_file(UPSTREAM_SPEAKER),
            "runtime_run_rt_py": sha256_file(UPSTREAM_RUN_RT),
            "preprocess_ecapa_py": sha256_file(UPSTREAM_PREPROCESS_ECAPA),
            "verification_py": sha256_file(UPSTREAM_VERIFICATION),
            "export_speaker_probe_py": sha256_file(EXPORT_SPEAKER_PROBE),
            "export_ecapa_probe_py": sha256_file(EXPORT_ECAPA_PROBE),
            "asset_manifest_json": sha256_file(ASSET_MANIFEST),
            "instrumentation_script": sha256_file(Path(__file__).resolve()),
        },
        "limitations": [
            "This is an upstream Python reference trace, not a Rust parity result.",
            "No DiT or Vocos component is invoked by this script.",
        ],
    }
    saved = save_trace(output_dir, saved_values, metadata)
    print(json.dumps({
        "status": "completed",
        "output_dir": str(output_dir),
        "manifest": saved["manifest"],
        "trace_files": saved["file_count"],
        "hidden_state_count": metadata["wavlm_hidden_state_count"],
        "hidden_state_shape": metadata["wavlm_hidden_state_shapes"][0],
        "raw_embedding_shape": metadata["speaker_output_contract"]["shape"],
        "raw_embedding_l2_norm": metadata["speaker_output_contract"]["l2_norm"],
        "normalization_applied": False,
        "repeat_bitwise_identical": reproducibility["bitwise_identical"],
        "aggregation_exact_match": metadata["aggregation_matches_actual_instance_norm_input_exactly"],
    }, indent=2))
    return 0


def _default_output() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return ROOT / "reports" / "speaker_a1" / f"run_{stamp}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-wav", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--asset-dir", type=Path, default=DEFAULT_ASSET_DIR,
                        help="directory containing manifest-verified wavlm_large_finetune.pth and wavlm_large_cfg.pt")
    parser.add_argument("--output", type=Path, default=None,
                        help="new output directory; existing directories are never overwritten")
    parser.add_argument("--device", default="cpu", help="cpu (default) or cuda[:index]")
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--repeat-count", type=int, default=2,
                        help="number of identical extractions to compare; must be >= 2")
    parser.add_argument("--preflight-only", action="store_true",
                        help="report local asset/dependency availability without importing the model")
    parser.add_argument("--preflight-json", type=Path, default=None,
                        help="optional path for a JSON preflight report")
    args = parser.parse_args()

    if args.repeat_count < 2:
        parser.error("--repeat-count must be at least 2 for a reproducibility check")
    if args.device != "cpu" and not args.device.startswith("cuda"):
        parser.error("--device must be 'cpu' or 'cuda[:index]'")

    args.reference_wav = args.reference_wav.resolve()
    args.asset_dir = args.asset_dir.resolve()
    args.output = (args.output or _default_output()).resolve()
    preflight = build_preflight(args.asset_dir, args.reference_wav)

    if args.preflight_json:
        args.preflight_json.parent.mkdir(parents=True, exist_ok=True)
        args.preflight_json.write_text(
            json.dumps(preflight, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    if args.preflight_only or preflight["status"] != "ok":
        print(json.dumps(preflight, indent=2, sort_keys=True))
        return 0 if preflight["status"] == "ok" else 2

    try:
        if args.device.startswith("cuda"):
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        return _run(args, preflight)
    except Exception as exc:
        print(json.dumps({
            "status": "failed",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "output_dir": str(args.output),
        }, indent=2), file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
