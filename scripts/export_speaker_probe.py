from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import onnx
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream" / "MeanVC2"
ASSETS = ROOT / "assets" / "upstream-models"
OUTPUT = ROOT / "assets" / "onnx"
sys.path.insert(0, str(UPSTREAM))
sys.path.insert(0, str(UPSTREAM / "runtime" / "src"))
from speaker import init_speaker_model


def main() -> int:
    model = init_speaker_model(
        ckpt_path=str(ASSETS / "wavlm_large_finetune.pth"),
        device="cpu",
        wavlm_config=str(ASSETS / "wavlm_large_cfg.pt"),
    ).eval()
    wav = torch.zeros(1, 16000, dtype=torch.float32)
    out_path = OUTPUT / "wavlm_ecapa.onnx"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        wav,
        out_path,
        input_names=["wav"],
        output_names=["speaker_embedding"],
        dynamic_axes={"wav": {1: "samples"}, "speaker_embedding": {1: "embedding_dim"}},
        opset_version=17,
    )
    graph = onnx.load(str(out_path))
    onnx.checker.check_model(graph)
    session = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    actual = session.run(None, {"wav": wav.numpy()})[0]
    expected = model(wav).detach().numpy()
    print(json.dumps({
        "component": "wavlm_ecapa",
        "status": "exported",
        "output": str(out_path),
        "speaker_shape": list(actual.shape),
        "parity_max_abs_error": float(abs(expected - actual).max()),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
