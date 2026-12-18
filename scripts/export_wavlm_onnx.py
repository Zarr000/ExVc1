#!/usr/bin/env python3
"""Export the WavLM-Large + ECAPA speaker graph without S3PRL list batching.

The blocked export path called `ECAPA_TDNN.forward`, which passed `[sample for
sample in x]` into the S3PRL `UpstreamExpert.forward`.  That wrapper calls
`torch.nn.utils.rnn.pad_sequence`, which the legacy ONNX exporter cannot lower.
For the single-reference streaming speaker path the list has exactly one item;

    UpstreamExpert.forward  (s3prl/upstream/wavlm/expert.py)
      1. F.layer_norm(wav, wav.shape)                     # cfg.normalize
      2. build an all-false padding mask of shape [1, L]
      3. pad_sequence([wav], batch_first=True)            # trivial [1, L]
      4. WavLM.extract_features(padded_wav, padding_mask=all_false, mask=False)

The exported wrapper keeps the **actual loaded upstream modules** and bypasses
only steps 2-3, which are pure list-batching bookkeeping for one utterance:

  * input is a single `[1, L]` float32 waveform, dynamic axis 1 (`samples`);
  * step 1 is kept semantically identical.  For parallel PyTorch execution the
    wrapper can call `F.layer_norm` directly (`dynamic_normalize=False`); for
    ONNX export it uses the same mean / biased-variance / rsqrt formula with
    eps=1e-5 (`dynamic_normalize=True`) because legacy tracing bakes the
    normalized_shape only when `F.layer_norm` is traced, which would freeze L;
  * WavLM feature extractor, `post_extract_proj`, `dropout_input`, `layer_norm`,
    position conv, all 24 Transformer layers (including relative position bias
    propagation and GRU gating, untouched), and final encoder `layer_norm` are
    called through the loaded upstream modules.  Passing no padding mask instead
    of an all-false mask is bitwise identical for a single unpadded utterance
    (verified by the test suite against `UpstreamExpert.forward`);
  * the 25 hidden representations match the upstream hooks:
    `hidden_state_00..23` = each encoder layer input transposed to `[1, T, 1024]`
    by its pre-hook, `hidden_state_24` = encoder output after the final
    `layer_norm`, shape `[1, T, 1024]`.  Hidden axis 1 is dynamic (`frames`);
  * the learned aggregation is the exact upstream expression:
    softmax(feature_weight) weighted sum over the 25 states, transpose to
    `[1, 1024, T]`, then `+ 1e-6`.  This pre-InstanceNorm tensor is exported as
    `wavlm_features`, the same boundary consumed by `ecapa_only.onnx`;
  * ECAPA-TDNN runs through the loaded upstream `instance_norm`, `layer1..4`,
    concat, `conv` + ReLU, attentive statistics pooling, `bn`, and `linear`.
    No L2 normalization is added: `speaker_embedding` is the raw `[1, 256]`
    linear output.  `wavlm_features` feeds the single `InstanceNormalization`
    node (eps=1e-5) and `speaker_embedding` is produced by the final `Gemm`.

Graph contract (versioned, `assets/onnx/wavlm_ecapa_v1.onnx`):

  input   wav              FLOAT [1, samples]          samples dynamic
  output  hidden_state_00..hidden_state_24
                           FLOAT [1, frames, 1024]     frames dynamic
  output  wavlm_features   FLOAT [1, 1024, frames]     pre-InstanceNorm
  output  speaker_embedding FLOAT [1, 256]             raw, no L2 norm

The output graph is never overwritten.  The export report records manifest
asset hashes, checkpoint/config consistency, environment versions, graph
signature, op counts, external data usage and graph SHA-256.

Usage:
    .venv/Scripts/python.exe scripts/export_wavlm_onnx.py
    .venv/Scripts/python.exe scripts/export_wavlm_onnx.py --output assets/onnx/wavlm_ecapa_v1.onnx --report reports/wavlm_onnx_v1/export_report.json
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream" / "MeanVC2"
UPSTREAM_RUNTIME = UPSTREAM / "runtime"
UPSTREAM_SPEAKER = UPSTREAM_RUNTIME / "src" / "speaker.py"
UPSTREAM_EXPERT = ROOT / ".venv" / "Lib" / "site-packages" / "s3prl" / "upstream" / "wavlm" / "expert.py"
ASSET_MANIFEST = ROOT / "assets" / "manifest.json"
DEFAULT_ASSET_DIR = ROOT / "assets" / "upstream-models"
DEFAULT_OUT = ROOT / "assets" / "onnx" / "wavlm_ecapa_v1.onnx"
DEFAULT_REPORT = ROOT / "reports" / "wavlm_onnx_v1" / "export_report.json"

REQUIRED_ASSETS = {
    "wavlm_finetune": "wavlm_large_finetune.pth",
    "wavlm_config": "wavlm_large_cfg.pt",
}
EXPECTED_LOAD_REPORT = {
    "missing_keys": [],
    "unexpected_keys": ["loss_calculator.projection.weight"],
}

#: Manifest-pinned `wavlm_large_cfg.pt` fields (35 total).  The architecture and
#: preprocessing fields are checked exactly; the full dict is compared so a
#: swapped config cannot silently alter the export contract.
EXPECTED_WAVLM_CONFIG: dict[str, Any] = {
    "activation_dropout": 0.0,
    "activation_fn": "gelu",
    "attention_dropout": 0.0,
    "conv_bias": False,
    "conv_feature_layers": "[(512,10,5)] + [(512,3,2)] * 4 + [(512,2,2)] * 2",
    "conv_pos": 128,
    "conv_pos_groups": 16,
    "dropout": 0.0,
    "dropout_features": 0.0,
    "dropout_input": 0.0,
    "encoder_attention_heads": 16,
    "encoder_embed_dim": 1024,
    "encoder_ffn_embed_dim": 4096,
    "encoder_layerdrop": 0.0,
    "encoder_layers": 24,
    "extractor_mode": "layer_norm",
    "feature_grad_mult": 1.0,
    "gru_rel_pos": True,
    "layer_norm_first": True,
    "mask_channel_length": 10,
    "mask_channel_min_space": 1,
    "mask_channel_other": 0.0,
    "mask_channel_prob": 0.0,
    "mask_channel_selection": "static",
    "mask_length": 10,
    "mask_min_space": 1,
    "mask_other": 0.0,
    "mask_prob": 0.8,
    "mask_selection": "static",
    "max_distance": 800,
    "no_mask_channel_overlap": False,
    "no_mask_overlap": False,
    "normalize": True,
    "num_buckets": 320,
    "relative_position_embedding": True,
}

NUM_HIDDEN_STATES = 25
EMBED_DIM = 1024
SPEAKER_DIM = 256
INPUT_NAME = "wav"
WAVLM_FEATURES_NAME = "wavlm_features"
SPEAKER_EMBEDDING_NAME = "speaker_embedding"
HIDDEN_STATE_NAMES = [f"hidden_state_{index:02d}" for index in range(NUM_HIDDEN_STATES)]
OUTPUT_NAMES = HIDDEN_STATE_NAMES + [WAVLM_FEATURES_NAME, SPEAKER_EMBEDDING_NAME]
SAMPLE_DIM = "samples"
FRAME_DIM = "frames"
PARITY_ATOL = 1e-4
PARITY_RTOL = 1e-4
EXAMPLE_WAVEFORM_SEED = 20261217
MANIFEST_KEY = "wavlm_ecapa_v1_onnx"
MANIFEST_FILENAME = "../onnx/wavlm_ecapa_v1.onnx"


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


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def package_info(distribution: str, import_name: str | None = None) -> dict[str, Any]:
    import_name = import_name or distribution
    present = importlib.util.find_spec(import_name) is not None
    try:
        version = importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        version = None
    return {"import_name": import_name, "available": present, "version": version}


def verify_manifest_assets(
    manifest_path: Path = ASSET_MANIFEST,
    asset_dir: Path = DEFAULT_ASSET_DIR,
) -> dict[str, Any]:
    """Verify the pinned WavLM checkpoint/config files against the manifest."""
    report: dict[str, Any] = {
        "status": "ok",
        "asset_manifest": str(manifest_path),
        "asset_dir": str(asset_dir),
        "assets": {},
    }
    if not manifest_path.is_file():
        report["status"] = "blocked"
        report["manifest_error"] = f"Missing asset manifest: {manifest_path}"
        return report
    assets = read_json(manifest_path).get("assets", {})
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
    return report


def dependency_checks() -> dict[str, Any]:
    """Record installed versions and enforce the declared project constraints."""
    dependencies = {
        "torch": package_info("torch"),
        "numpy": package_info("numpy"),
        "s3prl": package_info("s3prl"),
        "onnx": package_info("onnx"),
        "onnxruntime": package_info("onnxruntime"),
    }

    def version_tuple(value: str | None) -> tuple[int, int, int] | None:
        if not value:
            return None
        match = re.match(r"^(\d+)\.(\d+)(?:\.(\d+))?", value)
        if not match:
            return None
        return (int(match.group(1)), int(match.group(2)), int(match.group(3) or 0))

    constraints = {
        "torch": "==2.5.1",
        "numpy": ">=1.26,<2.1",
        "s3prl": ">=0.4",
        "onnx": ">=1.15",
        "onnxruntime": ">=1.17",
    }
    checks: dict[str, Any] = {}
    status = "ok"
    for name, constraint in constraints.items():
        parsed = version_tuple(dependencies[name]["version"])
        okay = False
        if parsed is not None:
            if constraint.startswith("=="):
                okay = parsed == version_tuple(constraint[2:])
            elif constraint == ">=1.26,<2.1":
                okay = (1, 26, 0) <= parsed < (2, 1, 0)
            elif constraint.startswith(">="):
                minimum = version_tuple(constraint[2:])
                okay = minimum is not None and parsed >= minimum
        checks[name] = {
            "required": constraint,
            "installed": dependencies[name]["version"],
            "status": "ok" if okay else "mismatch_or_missing",
        }
        if not okay:
            status = "blocked"
    return {"status": status, "dependencies": dependencies, "checks": checks}


def build_preflight(
    manifest_path: Path = ASSET_MANIFEST,
    asset_dir: Path = DEFAULT_ASSET_DIR,
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "status": "ok",
        "assets": verify_manifest_assets(manifest_path, asset_dir),
        "dependencies": dependency_checks(),
        "source_files": {
            "runtime_speaker_py": {"path": str(UPSTREAM_SPEAKER), "exists": UPSTREAM_SPEAKER.is_file()},
        },
    }
    if report["assets"]["status"] != "ok" or report["dependencies"]["status"] != "ok":
        report["status"] = "blocked"
    for record in report["source_files"].values():
        if not record["exists"]:
            report["status"] = "blocked"
    return report


@contextlib.contextmanager
def capture_state_dict_load(torch: Any):
    """Observe the root `ECAPA_TDNN.load_state_dict` result from upstream."""
    reports: list[dict[str, Any]] = []
    original = torch.nn.Module.load_state_dict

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


def check_checkpoint_config_consistency(
    model: Any,
    cfg_dict: dict[str, Any],
    load_report: dict[str, Any],
    feature_extract_cfg: dict[str, Any],
    *,
    expected_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fail unless the checkpoint load and WavLM config match the A2 contract."""
    expected = EXPECTED_WAVLM_CONFIG if expected_config is None else expected_config
    problems: list[str] = []
    if load_report.get("strict_argument") is not False:
        problems.append(f"expected strict=False load, got {load_report.get('strict_argument')!r}")
    if load_report.get("missing_keys") != EXPECTED_LOAD_REPORT["missing_keys"]:
        problems.append(f"unexpected missing_keys {load_report.get('missing_keys')!r}")
    if load_report.get("unexpected_keys") != EXPECTED_LOAD_REPORT["unexpected_keys"]:
        problems.append(f"unexpected unexpected_keys {load_report.get('unexpected_keys')!r}")
    if cfg_dict != expected:
        differing = {
            key: {"expected": expected.get(key), "actual": cfg_dict.get(key)}
            for key in sorted(set(expected) | set(cfg_dict))
            if expected.get(key) != cfg_dict.get(key)
        }
        problems.append(f"config differs from expected contract: {differing}")
    if feature_extract_cfg != cfg_dict:
        problems.append("model.feature_extract.cfg differs from loaded config file")
    if getattr(model, "feat_type", None) != "wavlm_large":
        problems.append(f"unexpected feat_type {getattr(model, 'feat_type', None)!r}")
    if getattr(model, "feature_selection", None) != "hidden_states":
        problems.append(f"unexpected feature_selection {getattr(model, 'feature_selection', None)!r}")
    if bool(getattr(model, "update_extract", True)):
        problems.append("update_extract must be False")
    if getattr(model, "feat_num", None) != NUM_HIDDEN_STATES:
        problems.append(f"unexpected feat_num {getattr(model, 'feat_num', None)!r}")
    feature_weight = getattr(model, "feature_weight", None)
    if feature_weight is None or tuple(feature_weight.shape) != (NUM_HIDDEN_STATES,):
        problems.append(
            f"unexpected feature_weight shape {None if feature_weight is None else tuple(feature_weight.shape)}"
        )
    wavlm = getattr(getattr(model, "feature_extract", None), "model", None)
    if wavlm is None:
        problems.append("missing feature_extract.model WavLM")
    else:
        if len(wavlm.encoder.layers) != NUM_HIDDEN_STATES - 1:
            problems.append(f"unexpected encoder layer count {len(wavlm.encoder.layers)}")
        if float(wavlm.feature_grad_mult) != 0.0:
            problems.append(f"feature_grad_mult must be 0.0, got {wavlm.feature_grad_mult}")
        if float(wavlm.encoder.layerdrop) != 0.0:
            problems.append(f"encoder.layerdrop must be 0.0, got {wavlm.encoder.layerdrop}")
        feature_extract = getattr(model, "feature_extract", None)
        if feature_extract is None or getattr(feature_extract, "cfg", None) is None or not bool(feature_extract.cfg.normalize):
            problems.append("feature_extract.cfg.normalize must be True")
    return {
        "status": "ok" if not problems else "failed",
        "problems": problems,
        "load_report": load_report,
        "config_field_count": len(cfg_dict),
        "config": cfg_dict,
        "feature_weight_shape": None if feature_weight is None else list(feature_weight.shape),
    }


def make_waveform(sample_count: int, seed: int = EXAMPLE_WAVEFORM_SEED):
    """Deterministic, non-zero synthetic reference waveform `[1, samples]`."""
    import torch

    if sample_count <= 0:
        raise ValueError("sample_count must be positive")
    generator = torch.Generator().manual_seed(int(seed))
    noise = torch.randn((1, int(sample_count)), generator=generator, dtype=torch.float32)
    t = torch.arange(int(sample_count), dtype=torch.float32).unsqueeze(0) / 16000.0
    tone = torch.sin(2.0 * math.pi * 220.0 * t) + 0.35 * torch.sin(2.0 * math.pi * 330.0 * t)
    waveform = 0.35 * tone + 0.05 * noise
    return waveform.to(torch.float32)


def build_wrapper(model: Any, dynamic_normalize: bool = True):
    """Build the single-utterance wrapper around the loaded upstream modules."""
    import torch
    import torch.nn.functional as F

    class WavLMSpeakerWrapper(torch.nn.Module):
        """Single-utterance `[1, L]` path around the loaded upstream modules."""

        def __init__(self, wrapped_model: torch.nn.Module, dynamic_norm: bool) -> None:
            super().__init__()
            if getattr(wrapped_model, "feat_type", None) != "wavlm_large":
                raise ValueError(
                    f"expected wavlm_large model, got {getattr(wrapped_model, 'feat_type', None)!r}"
                )
            if getattr(wrapped_model, "feature_selection", None) != "hidden_states":
                raise ValueError("expected hidden_states feature selection")
            if bool(getattr(wrapped_model, "update_extract", True)):
                raise ValueError("update_extract=True is not supported by this boundary")
            self.model = wrapped_model
            self.wavlm = wrapped_model.feature_extract.model
            self.encoder = self.wavlm.encoder
            self._dynamic_normalize = bool(dynamic_norm)
            self._normalize = bool(wrapped_model.feature_extract.cfg.normalize)
            if float(self.wavlm.feature_grad_mult) != 0.0:
                raise ValueError("feature_grad_mult must be 0.0")
            if float(self.encoder.layerdrop) != 0.0:
                raise ValueError("encoder.layerdrop must be 0.0")

        @property
        def hidden_state_names(self) -> list[str]:
            count = len(self.encoder.layers) + 1
            return [f"hidden_state_{index:02d}" for index in range(count)]

        @property
        def output_names(self) -> list[str]:
            return self.hidden_state_names + [WAVLM_FEATURES_NAME, SPEAKER_EMBEDDING_NAME]

        def _normalize_waveform(self, wav: torch.Tensor) -> torch.Tensor:
            if not self._normalize:
                return wav
            if self._dynamic_normalize:
                # Mathematically F.layer_norm(wav, wav.shape) with eps=1e-5,
                # expressed with dynamic-shape-safe primitives.
                mean = wav.mean(dim=-1, keepdim=True)
                centered = wav - mean
                variance = (centered * centered).mean(dim=-1, keepdim=True)
                return centered * torch.rsqrt(variance + 1e-5)
            return F.layer_norm(wav, wav.shape)

        def forward(self, wav: torch.Tensor):
            features_in = self._normalize_waveform(wav)

            # WavLM.extract_features single-utterance path (mask=False).
            x = self.wavlm.feature_extractor(features_in)
            x = x.transpose(1, 2)
            x = self.wavlm.layer_norm(x)
            if self.wavlm.post_extract_proj is not None:
                x = self.wavlm.post_extract_proj(x)
            x = self.wavlm.dropout_input(x)

            # TransformerEncoder.extract_features.  For a single unpadded
            # utterance the all-false padding mask in UpstreamExpert.forward is
            # a no-op; it is omitted rather than frozen to a trace length.
            x_conv = self.encoder.pos_conv(x.transpose(1, 2)).transpose(1, 2)
            x = x + x_conv
            if not self.encoder.layer_norm_first:
                x = self.encoder.layer_norm(x)
            x = F.dropout(x, p=self.encoder.dropout, training=self.encoder.training)
            x = x.transpose(0, 1)

            hidden_states: list[torch.Tensor] = []
            pos_bias = None
            for layer in self.encoder.layers:
                # Same tensor/order as the upstream forward_pre_hook
                # `input[0].transpose(0, 1)`.
                hidden_states.append(x.transpose(0, 1))
                x, _attn, pos_bias = layer(
                    x,
                    self_attn_mask=None,
                    self_attn_padding_mask=None,
                    need_weights=False,
                    pos_bias=pos_bias,
                )
            # Same tensor as the upstream encoder forward_hook `output[0]`
            # after TransformerEncoder.forward applies the final layer_norm.
            x = x.transpose(0, 1)
            if self.encoder.layer_norm_first:
                x = self.encoder.layer_norm(x)
            hidden_states.append(x)

            # Exact `ECAPA_TDNN._get_feat` aggregation expression.
            stacked = torch.stack(hidden_states, dim=0)
            weights = (
                F.softmax(self.model.feature_weight, dim=-1)
                .unsqueeze(-1)
                .unsqueeze(-1)
                .unsqueeze(-1)
            )
            aggregate_btc = (weights * stacked).sum(dim=0)
            wavlm_features = aggregate_btc.transpose(1, 2) + 1e-6

            # Exact upstream ECAPA-TDNN forward path (pre-norm feature ->
            # InstanceNorm1d -> layer1..4 -> concat -> conv/ReLU -> AS pooling ->
            # bn -> linear).  No L2 normalization.
            ecapa_x = self.model.instance_norm(wavlm_features)
            out1 = self.model.layer1(ecapa_x)
            out2 = self.model.layer2(out1)
            out3 = self.model.layer3(out2)
            out4 = self.model.layer4(out3)
            out = torch.cat([out2, out3, out4], dim=1)
            out = F.relu(self.model.conv(out))
            out = self.model.bn(self.model.pooling(out))
            embedding = self.model.linear(out)
            return (*hidden_states, wavlm_features, embedding)

    return WavLMSpeakerWrapper(model, dynamic_normalize).eval()


def expected_output_names(num_hidden_states: int = NUM_HIDDEN_STATES) -> list[str]:
    return [f"hidden_state_{index:02d}" for index in range(num_hidden_states)] + [
        WAVLM_FEATURES_NAME,
        SPEAKER_EMBEDDING_NAME,
    ]


def _dims(value_info: Any) -> list[Any]:
    tensor_type = value_info.type.tensor_type
    if not tensor_type.HasField("shape"):
        return []
    dims: list[Any] = []
    for dim in tensor_type.shape.dim:
        if dim.dim_param:
            dims.append(dim.dim_param)
        elif dim.HasField("dim_value"):
            dims.append(int(dim.dim_value))
        else:
            dims.append("")
    return dims


def _tensor_nbytes(tensor: Any, path: Path) -> int:
    import onnx

    if tensor.data_location == onnx.TensorProto.EXTERNAL:
        for entry in tensor.external_data:
            if entry.key in ("length", "size") and entry.value.isdigit():
                return int(entry.value)
        return 0
    if tensor.raw_data:
        return len(tensor.raw_data)
    if tensor.data_type == onnx.TensorProto.FLOAT:
        return len(tensor.float_data) * 4
    if tensor.data_type == onnx.TensorProto.DOUBLE:
        return len(tensor.double_data) * 8
    if tensor.data_type == onnx.TensorProto.INT64:
        return len(tensor.int64_data) * 8
    if tensor.data_type == onnx.TensorProto.INT32:
        return len(tensor.int32_data) * 4
    try:
        import numpy as np

        dtype = onnx.helper.tensor_dtype_to_np_dtype(tensor.data_type)
        count = 1
        for dim in tensor.dims:
            count *= int(dim)
        return count * int(np.dtype(dtype).itemsize)
    except Exception:
        return tensor.ByteSize()


def describe_graph(path: Path, *, run_checker: bool = True) -> dict[str, Any]:
    """Structural inspection of the exported graph."""
    import onnx

    path = Path(path)
    checker_passed = False
    if run_checker:
        onnx.checker.check_model(str(path))
        checker_passed = True

    graph = onnx.load(str(path), load_external_data=False)
    nodes = list(graph.graph.node)
    initializers = list(graph.graph.initializer)
    op_counts: dict[str, int] = {}
    for node in nodes:
        key = node.op_type if not node.domain else f"{node.domain}::{node.op_type}"
        op_counts[key] = op_counts.get(key, 0) + 1
    op_counts = dict(sorted(op_counts.items()))

    opsets = [
        {"domain": entry.domain or "ai.onnx", "version": entry.version}
        for entry in graph.opset_import
    ]
    standard_opset = next(
        (entry["version"] for entry in opsets if entry["domain"] == "ai.onnx"),
        None,
    )
    custom_domains = sorted({node.domain for node in nodes if node.domain not in ("", "ai.onnx")})
    unsupported_ops: list[str] = []
    for node in nodes:
        if node.domain not in ("", "ai.onnx"):
            continue
        try:
            onnx.defs.get_schema(node.op_type, standard_opset or 17, "")
        except Exception:
            unsupported_ops.append(node.op_type)

    external_initializers = []
    data_files_seen: set[str] = set()
    for tensor in initializers:
        if tensor.data_location == onnx.TensorProto.EXTERNAL:
            locations = [entry.value for entry in tensor.external_data if entry.key == "location"]
            data_files_seen.update(locations)
            external_initializers.append({"name": tensor.name, "locations": locations})
    candidate_data = path.with_name(path.name + ".data")
    if candidate_data.is_file():
        data_files_seen.add(candidate_data.name)
    external_files = []
    for location in sorted(data_files_seen):
        data_path = path.parent / location
        entry = {"location": location, "path": str(data_path), "exists": data_path.is_file()}
        if data_path.is_file():
            entry["size_bytes"] = data_path.stat().st_size
            entry["sha256"] = sha256_file(data_path)
        external_files.append(entry)

    input_to_node = {
        output: node for node in nodes for output in node.output
    }
    consumers: dict[str, list[str]] = {}
    for node in nodes:
        for name in node.input:
            if name:
                consumers.setdefault(name, []).append(node.op_type)

    instance_norm_nodes = []
    for node in nodes:
        if node.op_type != "InstanceNormalization":
            continue
        epsilon = 1e-5
        for attribute in node.attribute:
            if attribute.name == "epsilon":
                epsilon = float(attribute.f)
        instance_norm_nodes.append({
            "node": node.name,
            "inputs": list(node.input),
            "outputs": list(node.output),
            "epsilon": epsilon,
        })
    embedding_producer = None
    producer = input_to_node.get(SPEAKER_EMBEDDING_NAME)
    if producer is not None:
        embedding_producer = {
            "node": producer.name,
            "op_type": producer.op_type,
            "inputs": list(producer.input),
            "outputs": list(producer.output),
        }

    inputs = [
        {
            "name": value.name,
            "dtype": onnx.TensorProto.DataType.Name(value.type.tensor_type.elem_type),
            "dims": _dims(value),
        }
        for value in graph.graph.input
    ]
    outputs = [
        {
            "name": value.name,
            "dtype": onnx.TensorProto.DataType.Name(value.type.tensor_type.elem_type),
            "dims": _dims(value),
        }
        for value in graph.graph.output
    ]
    initializer_bytes = sum(_tensor_nbytes(tensor, path) for tensor in initializers)
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
        "ir_version": graph.ir_version,
        "opset": opsets,
        "producer": graph.producer_name,
        "producer_version": graph.producer_version,
        "checker_passed": checker_passed,
        "node_count": len(nodes),
        "function_count": len(graph.functions),
        "initializer_count": len(initializers),
        "initializer_bytes": initializer_bytes,
        "op_counts": op_counts,
        "custom_domains": custom_domains,
        "unsupported_ops": sorted(set(unsupported_ops)),
        "inputs": inputs,
        "outputs": outputs,
        "external_data_used": bool(external_initializers or external_files),
        "external_data_initializer_count": len(external_initializers),
        "external_data_files": external_files,
        "instance_norm_nodes": instance_norm_nodes,
        "wavlm_features_consumers": sorted(set(consumers.get(WAVLM_FEATURES_NAME, []))),
        "speaker_embedding_producer": embedding_producer,
    }


def assert_contract(info: dict[str, Any], num_hidden_states: int = NUM_HIDDEN_STATES) -> None:
    """Fail unless the exported graph satisfies the A2 contract."""
    expected_outputs = expected_output_names(num_hidden_states)
    got_inputs = [entry["name"] for entry in info["inputs"]]
    if got_inputs != [INPUT_NAME]:
        raise RuntimeError(f"inputs {got_inputs} != {[INPUT_NAME]}")
    got_outputs = [entry["name"] for entry in info["outputs"]]
    if got_outputs != expected_outputs:
        raise RuntimeError(f"outputs {got_outputs} != {expected_outputs}")

    wav_input = info["inputs"][0]
    if wav_input["dtype"] != "FLOAT":
        raise RuntimeError(f"input dtype {wav_input['dtype']} != FLOAT")
    if wav_input["dims"] != [1, SAMPLE_DIM]:
        raise RuntimeError(f"input dims {wav_input['dims']} != [1, {SAMPLE_DIM!r}]")

    for entry in info["outputs"]:
        if entry["dtype"] != "FLOAT":
            raise RuntimeError(f"output {entry['name']} dtype {entry['dtype']} != FLOAT")
    for entry in info["outputs"][:num_hidden_states]:
        dims = entry["dims"]
        if dims != [1, FRAME_DIM, EMBED_DIM]:
            raise RuntimeError(
                f"hidden output {entry['name']} dims {dims} != [1, {FRAME_DIM!r}, {EMBED_DIM}]"
            )
    features_entry = next(item for item in info["outputs"] if item["name"] == WAVLM_FEATURES_NAME)
    if features_entry["dims"] != [1, EMBED_DIM, FRAME_DIM]:
        raise RuntimeError(
            f"wavlm_features dims {features_entry['dims']} != [1, {EMBED_DIM}, {FRAME_DIM!r}]"
        )
    embedding_entry = next(item for item in info["outputs"] if item["name"] == SPEAKER_EMBEDDING_NAME)
    if embedding_entry["dims"] != [1, SPEAKER_DIM]:
        raise RuntimeError(f"speaker_embedding dims {embedding_entry['dims']} != [1, {SPEAKER_DIM}]")

    if info["ir_version"] != 8:
        raise RuntimeError(f"IR version {info['ir_version']} != 8")
    if info["opset"] != [{"domain": "ai.onnx", "version": 17}]:
        raise RuntimeError(f"unexpected opset imports {info['opset']}")
    if info["custom_domains"]:
        raise RuntimeError(f"custom domains present: {info['custom_domains']}")
    if info["function_count"]:
        raise RuntimeError(f"unexpected local functions: {info['function_count']}")
    if info["unsupported_ops"]:
        raise RuntimeError(f"unsupported ops for opset 17: {info['unsupported_ops']}")

    instance_norm_nodes = info["instance_norm_nodes"]
    if len(instance_norm_nodes) != 1:
        raise RuntimeError(f"expected 1 InstanceNormalization node, got {len(instance_norm_nodes)}")
    instance_norm = instance_norm_nodes[0]
    if instance_norm["inputs"][:1] != [WAVLM_FEATURES_NAME]:
        raise RuntimeError(
            f"InstanceNormalization input {instance_norm['inputs']} does not consume {WAVLM_FEATURES_NAME}"
        )
    if abs(float(instance_norm["epsilon"]) - 1e-5) > 1e-12:
        raise RuntimeError(f"InstanceNormalization epsilon {instance_norm['epsilon']} != 1e-5")
    if "InstanceNormalization" not in info["wavlm_features_consumers"]:
        raise RuntimeError("wavlm_features is not consumed by InstanceNormalization")

    producer = info["speaker_embedding_producer"]
    if producer is None or producer["op_type"] != "Gemm":
        raise RuntimeError(
            f"speaker_embedding must be produced by the raw final Gemm, got {producer}"
        )


def dynamic_axes_for(num_hidden_states: int) -> dict[str, dict[int, str]]:
    axes: dict[str, dict[int, str]] = {INPUT_NAME: {1: SAMPLE_DIM}}
    for index in range(num_hidden_states):
        axes[f"hidden_state_{index:02d}"] = {1: FRAME_DIM}
    axes[WAVLM_FEATURES_NAME] = {2: FRAME_DIM}
    return axes


def write_onnx_graph(
    model: Any,
    out_path: Path,
    *,
    example_samples: int = 16000,
    opset_version: int = 17,
    dynamic_normalize: bool = True,
    num_hidden_states: int = NUM_HIDDEN_STATES,
) -> dict[str, Any]:
    """Trace and write the graph to a new file; never overwrites.

    The legacy TorchScript exporter writes a single protobuf file and
    automatically switches to external tensor data if the weights would exceed
    the 2 GB protobuf limit.  We deliberately do not load the graph back here:
    the caller can release the 1+ GB PyTorch model first so graph inspection
    does not double peak memory.
    """
    import torch

    out_path = Path(out_path)
    if out_path.exists():
        raise FileExistsError(f"refusing to overwrite existing graph: {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    wrapper = build_wrapper(model, dynamic_normalize=dynamic_normalize).eval()
    for parameter in wrapper.parameters():
        parameter.requires_grad_(False)
    output_names = expected_output_names(len(wrapper.encoder.layers) + 1)
    if len(output_names) != num_hidden_states + 2:
        raise RuntimeError(
            f"model has {len(output_names) - 2} hidden states, expected {num_hidden_states}"
        )
    example_wav = make_waveform(example_samples)
    started = time.perf_counter()
    try:
        with torch.no_grad():
            torch.onnx.export(
                wrapper,
                (example_wav,),
                str(out_path),
                input_names=[INPUT_NAME],
                output_names=output_names,
                dynamic_axes=dynamic_axes_for(num_hidden_states),
                opset_version=opset_version,
                do_constant_folding=True,
                training=torch.onnx.TrainingMode.EVAL,
                dynamo=False,
                export_params=True,
                keep_initializers_as_inputs=False,
                verbose=False,
            )
        duration = time.perf_counter() - started
        return {
            "duration_seconds": duration,
            "wrapper_output_names": output_names,
        }
    except Exception:
        # Remove only the partial artifacts this call created.
        for candidate in (out_path, out_path.with_name(out_path.name + ".data")):
            if candidate.exists():
                candidate.unlink()
        raise


def inspect_export(
    out_path: Path,
    *,
    num_hidden_states: int = NUM_HIDDEN_STATES,
) -> dict[str, Any]:
    """Run checker + contract assertions on a written graph."""
    info = describe_graph(Path(out_path))
    assert_contract(info, num_hidden_states=num_hidden_states)
    return info


def export_onnx(
    model: Any,
    out_path: Path,
    *,
    example_samples: int = 16000,
    opset_version: int = 17,
    dynamic_normalize: bool = True,
    num_hidden_states: int = NUM_HIDDEN_STATES,
) -> dict[str, Any]:
    """Export and fully inspect the wrapped model (convenience for tests)."""
    written = write_onnx_graph(
        model,
        out_path,
        example_samples=example_samples,
        opset_version=opset_version,
        dynamic_normalize=dynamic_normalize,
        num_hidden_states=num_hidden_states,
    )
    info = inspect_export(out_path, num_hidden_states=num_hidden_states)
    return {
        "info": info,
        "duration_seconds": written["duration_seconds"],
        "wrapper_output_names": written["wrapper_output_names"],
    }


def run_export(args: argparse.Namespace) -> int:
    output_path = Path(args.output)
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite existing graph: {output_path}")

    preflight = build_preflight(Path(args.manifest), Path(args.asset_dir))
    report: dict[str, Any] = {
        "status": "blocked",
        "component": "wavlm_ecapa_v1",
        "scope": "M5-A2 single-utterance WavLM-Large + ECAPA speaker ONNX export",
        "output_path": str(output_path),
        "overwrote_existing_graph": False,
        "preflight": preflight,
        "report_path": str(args.report),
    }
    if preflight["status"] != "ok":
        write_json(Path(args.report), report)
        print(f"[export] BLOCKED: preflight status {preflight['status']}; report {args.report}")
        return 1

    import torch

    torch.set_num_threads(int(args.threads))
    sys.path.insert(0, str(UPSTREAM))
    sys.path.insert(0, str(UPSTREAM_RUNTIME / "src"))
    from speaker import init_speaker_model  # type: ignore[import-not-found]

    asset_dir = Path(args.asset_dir)
    cfg_path = asset_dir / REQUIRED_ASSETS["wavlm_config"]
    cfg_dict = torch.load(cfg_path, map_location="cpu", weights_only=True)
    with capture_state_dict_load(torch) as load_reports:
        model = init_speaker_model(
            ckpt_path=str(asset_dir / REQUIRED_ASSETS["wavlm_finetune"]),
            device="cpu",
            wavlm_config=str(cfg_path),
        )
    if len(load_reports) != 1:
        raise RuntimeError(f"expected one root ECAPA load, observed {len(load_reports)}")
    model.eval()
    consistency = check_checkpoint_config_consistency(
        model,
        dict(cfg_dict),
        load_reports[0],
        dict(model.feature_extract.cfg.__dict__),
    )
    if consistency["status"] != "ok":
        raise RuntimeError(f"checkpoint/config consistency failed: {consistency['problems']}")

    export_result = write_onnx_graph(
        model,
        output_path,
        example_samples=int(args.example_samples),
        opset_version=int(args.opset),
        dynamic_normalize=True,
        num_hidden_states=NUM_HIDDEN_STATES,
    )

    # Free the 1.3 GB model before loading/checking the ~1.3 GB ONNX graph.
    del model
    gc.collect()
    info = inspect_export(output_path, num_hidden_states=NUM_HIDDEN_STATES)
    gc.collect()

    report.update({
        "status": "ok",
        "checkpoint_config_consistency": consistency,
        "environment": {
            "python": sys.version.split()[0],
            "platform": sys.platform,
            "dependencies": preflight["dependencies"],
        },
        "export": {
            "exporter": "torch.onnx.export legacy TorchScript tracer (dynamo=False)",
            "torch_version": package_info("torch")["version"],
            "opset_version": int(args.opset),
            "dynamic_axes": dynamic_axes_for(NUM_HIDDEN_STATES),
            "example_samples": int(args.example_samples),
            "example_waveform": "deterministic synthetic tone+noise (seed=20261217)",
            "dynamic_normalize_lowering": (
                "mean/biased-variance/rsqrt(eps=1e-5) formula matching F.layer_norm "
                "for cfg.normalize=True; F.layer_norm cannot trace a dynamic length"
            ),
            "torch_threads": int(args.threads),
            "duration_seconds": export_result["duration_seconds"],
        },
        "graph": info,
        "output_size_bytes": info["size_bytes"],
        "output_sha256": info["sha256"],
        "external_data_used": info["external_data_used"],
        "external_data_files": info["external_data_files"],
        "source_files": {
            "runtime_speaker_py": {
                "path": str(UPSTREAM_SPEAKER),
                "sha256": sha256_file(UPSTREAM_SPEAKER),
            },
            "s3prl_expert_py": {
                "path": str(UPSTREAM_EXPERT),
                "exists": UPSTREAM_EXPERT.is_file(),
                "sha256": sha256_file(UPSTREAM_EXPERT) if UPSTREAM_EXPERT.is_file() else None,
            },
            "exporter_script": {
                "path": str(Path(__file__).resolve()),
                "sha256": sha256_file(Path(__file__).resolve()),
            },
        },
        "notes": [
            "List-of-waveforms pad_sequence in UpstreamExpert.forward is bypassed for the single-reference utterance only.",
            "All network modules and weights come from the manifest-pinned upstream ECAPA_TDNN/WavLM checkpoint and config.",
            "Non-semantic S3PRL list padding (all-false padding mask for batch size 1) is omitted; perturbed tests show this is bitwise identical.",
            "The graph is FP32 with dynamic sample/frame axes; CPUExecutionProvider parity is validated separately.",
            "A2 scope only: no Rust integration, no A3/A4 parity, and no waveform synthesis is claimed.",
        ],
    })
    write_json(Path(args.report), report)
    print(
        f"[export] OK: {output_path} ({info['size_bytes']:,} bytes, sha256 {info['sha256']}) "
        f"opset={info['opset']} ir={info['ir_version']} nodes={info['node_count']}"
    )
    print(
        f"[export] external_data_used={info['external_data_used']} "
        f"report={args.report}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, default=ASSET_MANIFEST)
    parser.add_argument("--asset-dir", type=Path, default=DEFAULT_ASSET_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--example-samples", type=int, default=16000)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    try:
        return run_export(args)
    except FileExistsError as error:
        print(f"[export] REFUSED: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
