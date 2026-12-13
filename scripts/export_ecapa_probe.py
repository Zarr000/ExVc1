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


class EcapaOnly(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, features):
        x = self.model.instance_norm(features)
        out1 = self.model.layer1(x)
        out2 = self.model.layer2(out1)
        out3 = self.model.layer3(out2)
        out4 = self.model.layer4(out3)
        out = torch.cat([out2, out3, out4], dim=1)
        out = torch.relu(self.model.conv(out))
        out = self.model.bn(self.model.pooling(out))
        return self.model.linear(out)


def main() -> int:
    full = init_speaker_model(
        ckpt_path=str(ASSETS / "wavlm_large_finetune.pth"),
        device="cpu",
        wavlm_config=str(ASSETS / "wavlm_large_cfg.pt"),
    ).eval()
    wrapper = EcapaOnly(full).eval()
    features = torch.randn(1, 1024, 100)
    out_path = OUTPUT / "ecapa_only.onnx"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        features,
        out_path,
        input_names=["wavlm_features"],
        output_names=["speaker_embedding"],
        dynamic_axes={"wavlm_features": {2: "frames"}},
        opset_version=17,
    )
    graph = onnx.load(str(out_path))
    onnx.checker.check_model(graph)
    session = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    actual = session.run(None, {"wavlm_features": features.numpy()})[0]
    expected = wrapper(features).detach().numpy()
    print(json.dumps({
        "component": "ecapa_only",
        "status": "exported",
        "output": str(out_path),
        "speaker_shape": list(actual.shape),
        "parity_max_abs_error": float(abs(expected - actual).max()),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
