from __future__ import annotations

import json
from pathlib import Path

import torch
import onnx
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets" / "upstream-models"
OUTPUT = ROOT / "assets" / "onnx"


def probe_vocos() -> dict:
    vocos = torch.jit.load(ASSETS / "vocos.pt", map_location="cpu").eval()
    mel = torch.zeros(1, 80, 192, dtype=torch.float32)
    model = torch.jit.trace(vocos.decode, mel)
    out_path = OUTPUT / "vocos.onnx"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        mel,
        out_path,
        input_names=["mel"],
        output_names=["wav"],
        dynamic_axes={"mel": {2: "frames"}, "wav": {2: "samples"}},
        opset_version=17,
    )
    graph = onnx.load(str(out_path))
    onnx.checker.check_model(graph)
    session = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    expected = model(mel)
    actual = session.run(None, {"mel": mel.numpy()})[0]
    error = float(abs(expected.numpy() - actual).max())
    return {
        "component": "vocos",
        "status": "exported",
        "output": str(out_path),
        "parity_max_abs_error": error,
    }


def probe_asr(checkpoint: str, window: int, req_cache: int) -> dict:
    model = torch.jit.load(ASSETS / checkpoint, map_location="cpu").eval()
    fb = torch.zeros(1, window, 80, dtype=torch.float32)
    offset = torch.tensor(8 if window == 19 else 4, dtype=torch.int64)
    req = torch.tensor(req_cache, dtype=torch.int64)
    att_cache = torch.zeros(6, 4, req_cache, 128, dtype=torch.float32)
    cnn_cache = torch.zeros(6, 1, 256, 8, dtype=torch.float32)
    args = (fb, offset, req, att_cache, cnn_cache)
    out_path = OUTPUT / checkpoint.replace(".pt", ".onnx")
    torch.onnx.export(
        model,
        args,
        out_path,
        input_names=["fbanks", "offset", "req_cache", "att_cache", "cnn_cache"],
        output_names=["bn", "att_cache_out", "cnn_cache_out"],
        dynamic_axes={
            "fbanks": {1: "window"},
            "att_cache": {2: "att_cache_frames"},
            "att_cache_out": {2: "att_cache_frames"},
        },
        opset_version=17,
    )
    graph = onnx.load(str(out_path))
    onnx.checker.check_model(graph)
    session = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    feeds = {
        "fbanks": fb.numpy(),
        "offset": offset.numpy(),
        "req_cache": req.numpy(),
        "att_cache": att_cache.numpy(),
        "cnn_cache": cnn_cache.numpy(),
    }
    actual = session.run(None, feeds)
    expected = model(*args)
    bn_error = float(abs(expected[0].detach().numpy() - actual[0]).max())
    return {
        "component": checkpoint,
        "status": "exported",
        "output": str(out_path),
        "bn_shape": list(actual[0].shape),
        "parity_max_abs_error": bn_error,
    }


def main() -> int:
    results = [
        probe_vocos(),
        probe_asr("fastu2pp_80ms.pt", 11, 4),
        probe_asr("fastu2pp_160ms.pt", 19, 8),
    ]
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
