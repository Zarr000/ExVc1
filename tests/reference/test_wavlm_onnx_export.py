"""Focused unit tests for the M5-A2 WavLM/ECAPA ONNX exporter and validator.

These tests exercise the exporter/validator contracts with small synthetic
models and temporary manifests so they are fast.  Model-backed WavLM-Large
parity evidence is produced separately by `scripts/validate_wavlm_onnx.py`.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
EXPORTER_PATH = ROOT / "scripts" / "export_wavlm_onnx.py"
VALIDATOR_PATH = ROOT / "scripts" / "validate_wavlm_onnx.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


EXPORT = _load_module("export_wavlm_onnx", EXPORTER_PATH)
VALIDATE = _load_module("validate_wavlm_onnx", VALIDATOR_PATH)


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


class _FakeFeatureExtractor(nn.Module):
    def __init__(self, embed_dim: int = 1024) -> None:
        super().__init__()
        self.conv = nn.Conv1d(1, embed_dim, kernel_size=4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x.unsqueeze(1))


class _FakeEncoderLayer(nn.Module):
    def __init__(self, scale: float) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(float(scale), dtype=torch.float32))

    def forward(
        self,
        x: torch.Tensor,
        self_attn_mask=None,
        self_attn_padding_mask=None,
        need_weights: bool = False,
        pos_bias=None,
        **kwargs,
    ):
        return x * self.scale, None, pos_bias


class _FakeEncoder(nn.Module):
    def __init__(self, num_layers: int = 24, embed_dim: int = 1024) -> None:
        super().__init__()
        self.layer_norm_first = True
        self.layerdrop = 0.0
        self.dropout = 0.0
        self.layer_norm = nn.LayerNorm(embed_dim)
        self.pos_conv = nn.Identity()
        self.layers = nn.ModuleList(
            _FakeEncoderLayer(1.0 + 0.005 * index) for index in range(num_layers)
        )


class _FakeWavLM(nn.Module):
    def __init__(self, num_layers: int = 24, embed_dim: int = 1024) -> None:
        super().__init__()
        self.feature_extractor = _FakeFeatureExtractor(embed_dim)
        self.layer_norm = nn.LayerNorm(embed_dim)
        self.post_extract_proj = None
        self.dropout_input = nn.Dropout(0.0)
        self.feature_grad_mult = 0.0
        self.encoder = _FakeEncoder(num_layers, embed_dim)


class _FakeFeatureExtract(nn.Module):
    def __init__(self, num_layers: int = 24, embed_dim: int = 1024) -> None:
        super().__init__()
        self.model = _FakeWavLM(num_layers, embed_dim)
        self.cfg = SimpleNamespace(normalize=True)


class _FakePooling(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=2)
        std = torch.sqrt(x.var(dim=2, unbiased=False).clamp(min=1e-5))
        return torch.cat([mean, std], dim=1)


class _FakeSpeakerModel(nn.Module):
    """Small stand-in with the exact module layout the exporter wrapper calls."""

    def __init__(self) -> None:
        super().__init__()
        self.feat_type = "wavlm_large"
        self.feature_selection = "hidden_states"
        self.update_extract = False
        self.feat_num = 25
        self.feature_weight = nn.Parameter(torch.linspace(-0.5, 0.5, 25))
        self.feature_extract = _FakeFeatureExtract()
        self.instance_norm = nn.InstanceNorm1d(1024)
        self.layer1 = nn.Conv1d(1024, 16, kernel_size=1)
        self.layer2 = nn.Conv1d(16, 16, kernel_size=1)
        self.layer3 = nn.Conv1d(16, 16, kernel_size=1)
        self.layer4 = nn.Conv1d(16, 16, kernel_size=1)
        self.conv = nn.Conv1d(48, 8, kernel_size=1)
        self.pooling = _FakePooling()
        self.bn = nn.BatchNorm1d(16)
        self.linear = nn.Linear(16, 256)


def _make_fake_model() -> _FakeSpeakerModel:
    torch.manual_seed(20261217)
    return _FakeSpeakerModel().eval()


def _write_manifest_entry(
    tmp_path: Path,
    *,
    key: str,
    filename: str,
    payload: bytes,
    sha_override: str | None = None,
    size_override: int | None = None,
) -> tuple[Path, Path, Path]:
    asset_dir = tmp_path / "upstream-models"
    asset_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = tmp_path / "manifest.json"
    manifest = {
        "assets": {
            key: {
                "filename": filename,
                "size": size_override if size_override is not None else len(payload),
                "sha256": (sha_override if sha_override is not None else _sha256_bytes(payload)).upper(),
            }
        }
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path, asset_dir, asset_dir / filename


def test_preflight_manifest_assets_cover_verified_missing_and_corrupt_cases(tmp_path: Path) -> None:
    ckpt_payload = b"fake-wavlm-checkpoint-bytes"
    cfg_payload = b"fake-wavlm-config-bytes"
    asset_dir = tmp_path / "assets"
    asset_dir.mkdir()
    (asset_dir / EXPORT.REQUIRED_ASSETS["wavlm_finetune"]).write_bytes(ckpt_payload)
    (asset_dir / EXPORT.REQUIRED_ASSETS["wavlm_config"]).write_bytes(cfg_payload)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "assets": {
                    "wavlm_finetune": {
                        "filename": EXPORT.REQUIRED_ASSETS["wavlm_finetune"],
                        "size": len(ckpt_payload),
                        "sha256": _sha256_bytes(ckpt_payload).upper(),
                    },
                    "wavlm_config": {
                        "filename": EXPORT.REQUIRED_ASSETS["wavlm_config"],
                        "size": len(cfg_payload),
                        "sha256": _sha256_bytes(cfg_payload).upper(),
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    verified = EXPORT.verify_manifest_assets(manifest_path, asset_dir)
    assert verified["status"] == "ok"
    assert {entry["status"] for entry in verified["assets"].values()} == {"verified"}

    # Preflight must accept valid local asset files and reject a corrupt one.
    preflight_ok = EXPORT.build_preflight(manifest_path, asset_dir)
    assert preflight_ok["status"] == "ok"
    (asset_dir / EXPORT.REQUIRED_ASSETS["wavlm_config"]).write_bytes(b"tampered")
    corrupt = EXPORT.build_preflight(manifest_path, asset_dir)
    assert corrupt["status"] == "blocked"
    assert corrupt["assets"]["assets"]["wavlm_config"]["status"] in {
        "size_mismatch",
        "sha256_mismatch",
    }

    # Exact same-size tamper must be caught by SHA-256, not only size.
    (asset_dir / EXPORT.REQUIRED_ASSETS["wavlm_config"]).write_bytes(cfg_payload[:-1] + b"X")
    sha_bad = EXPORT.verify_manifest_assets(manifest_path, asset_dir)
    assert sha_bad["status"] == "blocked"
    assert sha_bad["assets"]["wavlm_config"]["status"] == "sha256_mismatch"

    missing_manifest = EXPORT.verify_manifest_assets(tmp_path / "absent.json", asset_dir)
    assert missing_manifest["status"] == "blocked"
    assert "Missing asset manifest" in missing_manifest["manifest_error"]


def test_checkpoint_config_consistency_accepts_contract_and_rejects_drift() -> None:
    model = _make_fake_model()
    cfg = dict(EXPORT.EXPECTED_WAVLM_CONFIG)
    feature_cfg = dict(cfg)
    load_report = {
        "missing_keys": EXPORT.EXPECTED_LOAD_REPORT["missing_keys"],
        "unexpected_keys": EXPORT.EXPECTED_LOAD_REPORT["unexpected_keys"],
        "strict_argument": False,
    }
    ok = EXPORT.check_checkpoint_config_consistency(
        model, cfg, load_report, feature_cfg
    )
    assert ok["status"] == "ok", ok["problems"]
    assert ok["config_field_count"] == len(EXPORT.EXPECTED_WAVLM_CONFIG) == 35
    assert ok["feature_weight_shape"] == [25]
    assert ok["load_report"] == load_report

    bad_load = dict(load_report, missing_keys=["unexpected.missing"])
    assert (
        EXPORT.check_checkpoint_config_consistency(model, cfg, bad_load, feature_cfg)[
            "status"
        ]
        == "failed"
    )
    bad_cfg = dict(cfg, normalize=False)
    bad_cfg_result = EXPORT.check_checkpoint_config_consistency(
        model, bad_cfg, load_report, bad_cfg
    )
    assert bad_cfg_result["status"] == "failed"
    assert any("config differs" in problem for problem in bad_cfg_result["problems"])

    model.feature_extract.cfg.normalize = False
    bad_model = EXPORT.check_checkpoint_config_consistency(
        model, cfg, load_report, feature_cfg
    )
    assert bad_model["status"] == "failed"
    assert any("cfg.normalize" in problem for problem in bad_model["problems"])


def _valid_contract_info() -> dict:
    outputs = []
    for name in EXPORT.HIDDEN_STATE_NAMES:
        outputs.append({"name": name, "dtype": "FLOAT", "dims": [1, "frames", 1024]})
    outputs.append({"name": "wavlm_features", "dtype": "FLOAT", "dims": [1, 1024, "frames"]})
    outputs.append({"name": "speaker_embedding", "dtype": "FLOAT", "dims": [1, 256]})
    return {
        "inputs": [{"name": "wav", "dtype": "FLOAT", "dims": [1, "samples"]}],
        "outputs": outputs,
        "ir_version": 8,
        "opset": [{"domain": "ai.onnx", "version": 17}],
        "custom_domains": [],
        "function_count": 0,
        "unsupported_ops": [],
        "instance_norm_nodes": [
            {
                "node": "instance_norm",
                "inputs": ["wavlm_features", "scale", "bias"],
                "outputs": ["normalized"],
                "epsilon": 1e-5,
            }
        ],
        "wavlm_features_consumers": ["InstanceNormalization"],
        "speaker_embedding_producer": {
            "node": "linear",
            "op_type": "Gemm",
            "inputs": ["pooled", "weight", "bias"],
            "outputs": ["speaker_embedding"],
        },
    }


def test_assert_contract_accepts_valid_and_rejects_violations() -> None:
    EXPORT.assert_contract(_valid_contract_info())

    def reject(mutator) -> None:
        info = _valid_contract_info()
        mutator(info)
        try:
            EXPORT.assert_contract(info)
        except RuntimeError:
            return
        raise AssertionError("assert_contract accepted an invalid graph description")

    reject(lambda info: info["inputs"][0].__setitem__("dims", [1, 16000]))
    reject(lambda info: info["inputs"][0].__setitem__("dtype", "DOUBLE"))
    reject(lambda info: info["outputs"].pop())
    reject(lambda info: info["outputs"][0].__setitem__("dims", [1, 16000, 1024]))
    reject(lambda info: info["outputs"][-2].__setitem__("dims", [1, "frames", 1024]))
    reject(lambda info: info["outputs"][-1].__setitem__("dims", [1, 512]))
    reject(lambda info: info.__setitem__("ir_version", 7))
    reject(lambda info: info.__setitem__("opset", [{"domain": "ai.onnx", "version": 18}]))
    reject(lambda info: info.__setitem__("custom_domains", ["custom"]))
    reject(lambda info: info.__setitem__("function_count", 1))
    reject(lambda info: info.__setitem__("unsupported_ops", ["PadSequence"]))
    reject(lambda info: info["instance_norm_nodes"][0].__setitem__("epsilon", 1e-3))
    reject(
        lambda info: info["instance_norm_nodes"][0].__setitem__(
            "inputs", ["other", "scale", "bias"]
        )
    )
    reject(lambda info: info.__setitem__("wavlm_features_consumers", ["Add"]))
    reject(
        lambda info: info.__setitem__(
            "speaker_embedding_producer",
            {"node": "norm", "op_type": "LpNormalization", "inputs": [], "outputs": []},
        )
    )


def test_dynamic_axes_cover_input_and_all_outputs() -> None:
    axes = EXPORT.dynamic_axes_for(EXPORT.NUM_HIDDEN_STATES)
    assert set(axes) == {EXPORT.INPUT_NAME, *EXPORT.OUTPUT_NAMES[:-1]}
    assert axes[EXPORT.INPUT_NAME] == {1: "samples"}
    for name in EXPORT.HIDDEN_STATE_NAMES:
        assert axes[name] == {1: "frames"}
    assert axes[EXPORT.WAVLM_FEATURES_NAME] == {2: "frames"}
    assert "speaker_embedding" not in axes
    assert len(EXPORT.OUTPUT_NAMES) == 27


def test_fake_model_export_contract_dynamic_lengths_parity_and_repeatability(
    tmp_path: Path,
) -> None:
    import onnxruntime as ort

    model = _make_fake_model()
    out_path = tmp_path / "fake_wavlm_ecapa.onnx"
    result = EXPORT.export_onnx(
        model,
        out_path,
        example_samples=320,
        opset_version=17,
        dynamic_normalize=True,
        num_hidden_states=25,
    )
    info = result["info"]
    assert info["checker_passed"]
    assert info["ir_version"] == 8
    assert info["opset"] == [{"domain": "ai.onnx", "version": 17}]
    assert info["custom_domains"] == []
    assert info["unsupported_ops"] == []
    assert info["function_count"] == 0
    assert [entry["name"] for entry in info["inputs"]] == ["wav"]
    assert [entry["name"] for entry in info["outputs"]] == EXPORT.OUTPUT_NAMES
    assert info["inputs"][0]["dims"] == [1, "samples"]
    assert info["outputs"][0]["dims"] == [1, "frames", 1024]
    assert info["outputs"][-2]["dims"] == [1, 1024, "frames"]
    assert info["outputs"][-1]["dims"] == [1, 256]
    assert len(info["instance_norm_nodes"]) == 1

    # No-overwrite guard must preserve the existing graph bytes.
    original_sha = EXPORT.sha256_file(out_path)
    try:
        EXPORT.export_onnx(
            model,
            out_path,
            example_samples=320,
            num_hidden_states=25,
        )
    except FileExistsError:
        pass
    else:
        raise AssertionError("exporter overwrote an existing graph")
    assert EXPORT.sha256_file(out_path) == original_sha

    session = ort.InferenceSession(
        str(out_path), providers=["CPUExecutionProvider"]
    )
    assert session.get_providers() == ["CPUExecutionProvider"]
    output_names = [entry.name for entry in session.get_outputs()]
    assert output_names == EXPORT.OUTPUT_NAMES

    wrapper = EXPORT.build_wrapper(model, dynamic_normalize=True).eval()
    frame_counts: set[int] = set()
    for length in (160, 240, 400):
        waveform = EXPORT.make_waveform(length, seed=VALIDATE.waveform_seed(length))
        with torch.no_grad():
            expected = [tensor.numpy() for tensor in wrapper(waveform)]
        actual = session.run(output_names, {"wav": waveform.numpy()})
        actual_again = session.run(output_names, {"wav": waveform.numpy()})
        frame_count = int(actual[0].shape[1])
        frame_counts.add(frame_count)
        assert actual[0].shape == (1, frame_count, 1024)
        assert actual[-2].shape == (1, 1024, frame_count)
        assert actual[-1].shape == (1, 256)
        for name, expected_array, actual_array, again_array in zip(
            output_names, expected, actual, actual_again
        ):
            assert actual_array.shape == expected_array.shape, (length, name)
            assert np.allclose(actual_array, expected_array, atol=1e-4, rtol=1e-4), (
                length,
                name,
                float(np.max(np.abs(actual_array - expected_array))),
            )
            assert np.array_equal(actual_array, again_array), (length, name)
            metrics = VALIDATE.compare_tensors(name, expected_array, actual_array)
            assert metrics["pass_fail"], (length, name, metrics)
            assert metrics["element_count"] == expected_array.size
    assert len(frame_counts) == 3


def test_validate_compare_tensors_metrics_and_verdicts() -> None:
    reference = np.linspace(-2.0, 2.0, 16, dtype=np.float32).reshape(1, 4, 4)
    same = VALIDATE.compare_tensors("same", reference, reference.copy())
    assert same["shape_match"]
    assert same["exact_equality"]
    assert same["max_abs"] == 0.0
    assert same["mean_abs"] == 0.0
    assert same["relative_error"] == 0.0
    assert same["element_count"] == 16
    assert same["tolerance"] == {
        "atol": 1e-4,
        "rtol": 1e-4,
        "reference_abs_max": 2.0,
        "max_abs_threshold": 1e-4 + 1e-4 * 2.0,
        "rule": (
            "finite + shape match + max_abs <= atol + rtol * "
            "reference_abs_max; strict elementwise allclose reported "
            "separately"
        ),
    }
    assert same["strict_elementwise"]["allclose"]
    assert same["strict_elementwise"]["fail_count"] == 0
    assert same["pass_fail"]

    shifted = reference + np.float32(1e-5)
    expected_diff = np.abs(shifted.astype(np.float64) - reference.astype(np.float64))
    expected_max = float(expected_diff.max())
    expected_ref_abs_max = float(np.abs(reference.astype(np.float64)).max())
    close = VALIDATE.compare_tensors("close", reference, shifted)
    assert not close["exact_equality"]
    assert close["max_abs"] == expected_max
    assert close["mean_abs"] == float(expected_diff.mean())
    assert close["relative_error"] == expected_max / expected_ref_abs_max
    assert close["strict_elementwise"]["allclose"]
    assert close["strict_elementwise"]["fail_count"] == 0
    assert close["pass_fail"]

    too_far = VALIDATE.compare_tensors("far", reference, reference + np.float32(1e-2))
    assert not too_far["pass_fail"]
    assert too_far["max_abs"] > 1e-4
    assert not too_far["strict_elementwise"]["allclose"]
    assert too_far["strict_elementwise"]["fail_count"] == 16

    # High-dynamic-range output: near-zero element noise can fail strict
    # elementwise tolerance while staying far below the peak-relative limit.
    scaled_reference = reference * np.float32(1000.0)
    scaled_reference[0, 0, 0] = 0.0
    scaled_actual = scaled_reference.copy()
    scaled_actual[0, 0, 0] = np.float32(0.01)
    scaled = VALIDATE.compare_tensors("scaled", scaled_reference, scaled_actual)
    assert scaled["pass_fail"]
    assert scaled["max_abs"] == float(np.float32(0.01))
    assert scaled["strict_elementwise"]["fail_count"] == 1
    assert not scaled["strict_elementwise"]["allclose"]

    shape_bad = VALIDATE.compare_tensors("shape", reference, reference[:, :, :2])
    assert not shape_bad["shape_match"]
    assert not shape_bad["pass_fail"]
    assert shape_bad["strict_elementwise"]["fail_count"] is None
    assert shape_bad["reference_element_count"] == 16
    assert shape_bad["element_count"] == 8

    non_finite = reference.copy()
    non_finite[0, 0, 0] = np.nan
    non_finite_result = VALIDATE.compare_tensors("nan", reference, non_finite)
    assert non_finite_result["non_finite_count"] == 1
    assert not non_finite_result["pass_fail"]


def test_manifest_onnx_entry_hash_verification(tmp_path: Path) -> None:
    payload = b"fake-onnx-graph-bytes"
    asset_dir = tmp_path / "upstream-models"
    onnx_dir = tmp_path / "onnx"
    asset_dir.mkdir()
    onnx_dir.mkdir()
    onnx_path = onnx_dir / "wavlm_ecapa_v1.onnx"
    onnx_path.write_bytes(payload)
    manifest_path, _, _ = _write_manifest_entry(
        tmp_path,
        key=EXPORT.MANIFEST_KEY,
        filename="../onnx/wavlm_ecapa_v1.onnx",
        payload=payload,
    )
    # _write_manifest_entry builds paths from tmp_path; ensure the filename
    # resolves relative to asset_dir (assets/upstream-models -> assets/onnx).
    verified = VALIDATE.verify_manifest_onnx_entry(
        onnx_path, manifest_path=manifest_path, asset_dir=asset_dir
    )
    assert verified["status"] == "verified", verified
    assert verified["sha256_match"]
    assert verified["actual_size_bytes"] == len(payload)

    onnx_path.write_bytes(payload[:-1] + b"X")
    tampered = VALIDATE.verify_manifest_onnx_entry(
        onnx_path, manifest_path=manifest_path, asset_dir=asset_dir
    )
    assert tampered["status"] == "sha256_mismatch"

    manifest_path.write_text(
        json.dumps(
            {
                "assets": {
                    EXPORT.MANIFEST_KEY: {
                        "filename": "../onnx/wavlm_ecapa_v1.onnx",
                        "size": len(payload) + 1,
                        "sha256": _sha256_bytes(payload).upper(),
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    size_bad = VALIDATE.verify_manifest_onnx_entry(
        onnx_path, manifest_path=manifest_path, asset_dir=asset_dir
    )
    assert size_bad["status"] == "size_mismatch"

    manifest_path.write_text(json.dumps({"assets": {}}), encoding="utf-8")
    absent = VALIDATE.verify_manifest_onnx_entry(
        onnx_path, manifest_path=manifest_path, asset_dir=asset_dir
    )
    assert absent["status"] == "not_in_manifest"

    missing = VALIDATE.verify_manifest_onnx_entry(
        tmp_path / "no.onnx", manifest_path=manifest_path, asset_dir=asset_dir
    )
    assert missing["status"] == "onnx_missing"


def test_repository_manifest_pins_wavlm_v1_graph() -> None:
    manifest = json.loads((ROOT / "assets" / "manifest.json").read_text(encoding="utf-8"))
    entry = manifest["assets"][EXPORT.MANIFEST_KEY]
    assert entry["filename"] == EXPORT.MANIFEST_FILENAME
    assert isinstance(entry["size"], int) and entry["size"] > 0
    assert isinstance(entry["sha256"], str) and len(entry["sha256"]) == 64
    onnx_path = ROOT / "assets" / "onnx" / "wavlm_ecapa_v1.onnx"
    if onnx_path.is_file():
        record = VALIDATE.verify_manifest_onnx_entry(onnx_path)
        assert record["status"] == "verified", record


if __name__ == "__main__":
    failures = 0
    for test_name, test_fn in sorted(globals().items()):
        if test_name.startswith("test_") and callable(test_fn):
            with tempfile.TemporaryDirectory() as temp_dir:
                try:
                    if test_fn.__code__.co_argcount == 1:
                        test_fn(Path(temp_dir))
                    else:
                        test_fn()
                except Exception as exc:  # noqa: BLE001
                    failures += 1
                    print(f"FAIL {test_name}: {type(exc).__name__}: {exc}")
                else:
                    print(f"PASS {test_name}")
    raise SystemExit(1 if failures else 0)
