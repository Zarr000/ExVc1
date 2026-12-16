"""Unit tests for the B2-B streaming DiT cache exporter helpers.

Run either with pytest or directly:
    .venv/Scripts/python.exe tests/reference/test_dit_cache_streaming.py
"""

from __future__ import annotations

import importlib.util
import json
import tempfile
from pathlib import Path

import onnx
import torch
from onnx import TensorProto, helper

ROOT = Path(__file__).resolve().parents[2]
EXPORTER_PATH = ROOT / "scripts" / "export_dit_cache_streaming.py"
SPEC = importlib.util.spec_from_file_location("export_dit_cache_streaming", EXPORTER_PATH)
assert SPEC is not None and SPEC.loader is not None
EXPORT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EXPORT)

T_P = [2, 2, 1, 1]


def test_presets_match_streaming_geometry() -> None:
    assert EXPORT.PRESETS["40ms"]["chunk_size"] == 4
    assert EXPORT.PRESETS["40ms"]["cond_frames"] == 8
    assert EXPORT.PRESETS["40ms"]["caps"] == (12, 12, 8, 8)
    assert EXPORT.PRESETS["120ms"]["chunk_size"] == 12
    assert EXPORT.PRESETS["120ms"]["cond_frames"] == 16
    assert EXPORT.PRESETS["120ms"]["caps"] == (36, 36, 24, 24)
    for spec in EXPORT.PRESETS.values():
        assert spec["cond_frames"] == spec["chunk_size"] + spec["block_size"]
        assert spec["caps"] == tuple((t_p + 1) * spec["chunk_size"] for t_p in T_P)
    # The upstream DiT defaults this exporter relies on (runtime/src/dit.py:203-206).
    upstream_base = ROOT / "upstream" / "MeanVC2" / "runtime" / "src" / "dit.py"
    source = upstream_base.read_text(encoding="utf-8")
    assert "t_f_num = [1, 0, 0, 0]" in source
    assert "t_p_num = [2, 2, 1, 1]" in source


def test_dynamic_axes_cover_every_cache_io_once_with_distinct_names() -> None:
    axes = EXPORT.dynamic_axes()
    assert len(EXPORT.CACHE_INPUTS) == 8
    assert len(EXPORT.CACHE_OUTPUTS) == 8
    assert set(axes) == set(EXPORT.CACHE_INPUTS) | set(EXPORT.CACHE_OUTPUTS)
    labels = [label for mapping in axes.values() for label in mapping.values()]
    assert len(labels) == 16
    assert len(set(labels)) == 16, "each cache tensor needs its own dynamic symbol"
    for mapping in axes.values():
        assert list(mapping) == [2], "only the frame axis is dynamic"


def test_example_inputs_are_traced_at_saturation() -> None:
    for preset, spec in EXPORT.PRESETS.items():
        args, feed = EXPORT.make_example_inputs(preset)
        assert len(args) == len(EXPORT.BASE_INPUTS) + len(EXPORT.CACHE_INPUTS)
        assert feed["x"].shape == (1, spec["cond_frames"], 80)
        assert feed["cond"].shape == (1, spec["cond_frames"], 256)
        assert feed["offset"].dtype == torch.int64
        assert int(feed["offset"]) >= max(spec["caps"])
        for name, cap in zip(EXPORT.CACHE_INPUTS, [c for c in spec["caps"] for _ in range(2)]):
            assert feed[name].shape == (1, 2, cap, 64)


def test_unconditional_cap_slice_matches_upstream_branch_for_every_length() -> None:
    """`x[..., -cap:, :]` must equal upstream's `if len > cap: x[..., -cap:, :]`."""
    cap = 12
    for length in range(0, cap + 7):
        tensor = torch.randn(1, 2, length, 64)
        wrapped = tensor[:, :, -cap:, :]
        branched = tensor[:, :, -cap:, :] if tensor.shape[2] > cap else tensor
        assert wrapped.shape == branched.shape, f"length {length}"
        assert torch.equal(wrapped, branched), f"length {length}"
        assert torch.equal(wrapped[:, :, -cap:, :], wrapped), "cap slice must be idempotent"


def _synthetic_graph() -> onnx.ModelProto:
    starts_trim = onnx.helper.make_tensor("s0", TensorProto.INT64, [1], [0])
    ends_trim = onnx.helper.make_tensor("e0", TensorProto.INT64, [1], [-4])
    axes = onnx.helper.make_tensor("a2", TensorProto.INT64, [1], [2])
    starts_cap = onnx.helper.make_tensor("s1", TensorProto.INT64, [1], [-8])
    ends_cap = onnx.helper.make_tensor(
        "e1", TensorProto.INT64, [1], [9223372036854775807]
    )
    axes1 = onnx.helper.make_tensor("a1", TensorProto.INT64, [1], [1])
    nodes = [
        helper.make_node("Slice", ["x", "s0", "e0", "a2"], ["trimmed"], name="trim"),
        helper.make_node("Slice", ["x", "s1", "e1", "a2"], ["capped"], name="cap"),
        helper.make_node("Slice", ["x", "s1", "e1", "a1"], ["query_tail"], name="qtail"),
    ]
    graph = helper.make_graph(
        nodes,
        "synthetic",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 12, 64])],
        [
            helper.make_tensor_value_info("trimmed", TensorProto.FLOAT, [1, 2, 8, 64]),
            helper.make_tensor_value_info("capped", TensorProto.FLOAT, [1, 2, 8, 64]),
            helper.make_tensor_value_info("query_tail", TensorProto.FLOAT, [1, 2, 12, 64]),
        ],
        initializer=[starts_trim, ends_trim, axes, starts_cap, ends_cap, axes1],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def test_describe_graph_classifies_trim_cap_and_query_tail_slices() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "synthetic.onnx"
        onnx.save(_synthetic_graph(), str(path))
        info = EXPORT.describe_graph(path)
    assert [entry["node"] for entry in info["trim_slices"]] == ["trim"]
    assert [(entry["node"], entry["starts"]) for entry in info["cap_slices"]] == [
        ("cap", [-8])
    ]
    assert [(entry["node"], entry["starts"], entry["axes"]) for entry in info["other_negative_slices"]] == [
        ("qtail", [-8], [1])
    ]


def _valid_contract_info() -> dict:
    caps = EXPORT.PRESETS["40ms"]["caps"]
    cap_entries = []
    for cap in caps:
        cap_entries.extend([{"starts": [-cap]}] * 4)
    inputs = []
    for name in EXPORT.BASE_INPUTS + EXPORT.CACHE_INPUTS:
        entry = {
            "name": name,
            "dtype": "INT64" if name == "offset" else "FLOAT",
            "dims": [1, 2, f"cache_len_{name}", 64] if name in EXPORT.CACHE_INPUTS else [],
        }
        inputs.append(entry)
    outputs = []
    for name in EXPORT.BASE_OUTPUTS + EXPORT.CACHE_OUTPUTS:
        entry = {
            "name": name,
            "dtype": "FLOAT",
            "dims": [1, 2, f"out_len_{name}", 64] if name in EXPORT.CACHE_OUTPUTS else [],
        }
        outputs.append(entry)
    return {
        "inputs": inputs,
        "outputs": outputs,
        "frozen_cache_dims": [],
        "cache_input_consumers": {name: ["Concat"] for name in EXPORT.CACHE_INPUTS},
        "trim_slices": [{} for _ in range(8)],
        "cap_slices": cap_entries,
        "mask_ranges": ["r0", "r1", "r2", "r3"],
        "rope_ranges": ["r0"],
    }


def _expect_contract_error(info: dict, preset: str = "40ms") -> None:
    try:
        EXPORT.assert_contract(info, preset)
    except RuntimeError:
        return
    raise AssertionError("assert_contract accepted an invalid graph description")


def test_assert_contract_accepts_valid_and_rejects_violations() -> None:
    EXPORT.assert_contract(_valid_contract_info(), "40ms")

    info = _valid_contract_info()
    info["frozen_cache_dims"] = [{"name": "k1", "dim2": 4}]
    _expect_contract_error(info)

    info = _valid_contract_info()
    info["cache_input_consumers"]["k1"] = ["Concat", "Shape"]
    _expect_contract_error(info)

    info = _valid_contract_info()
    info["trim_slices"] = info["trim_slices"][:-1]
    _expect_contract_error(info)

    info = _valid_contract_info()
    info["cap_slices"][0] = {"starts": [-7]}
    _expect_contract_error(info)

    info = _valid_contract_info()
    info["mask_ranges"] = info["mask_ranges"][:-1]
    _expect_contract_error(info)

    info = _valid_contract_info()
    info["outputs"][1] = {"name": "k1"}
    _expect_contract_error(info)

    # The 40 ms description must not pass for the 120 ms preset.
    _expect_contract_error(_valid_contract_info(), "120ms")


def test_contract_description_is_json_serialisable() -> None:
    json.dumps(_valid_contract_info())


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
            except Exception as exc:  # noqa: BLE001
                failures += 1
                print(f"FAIL {name}: {type(exc).__name__}: {exc}")
            else:
                print(f"PASS {name}")
    raise SystemExit(1 if failures else 0)
