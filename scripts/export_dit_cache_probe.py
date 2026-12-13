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
sys.path.insert(0, str(UPSTREAM / "src" / "infer"))

from src.infer.dit_kvcache import DiT
from src.infer.modules_kvcahe import RMSNorm
from src.model.utils import load_checkpoint


def rms_norm_forward(self, x):
    variance = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
    normalized = x * torch.rsqrt(variance + self.eps)
    if self.weight.dtype in [torch.float16, torch.bfloat16]:
        normalized = normalized.to(self.weight.dtype)
    return normalized * self.weight


RMSNorm.forward = rms_norm_forward
torch.nn.functional.rms_norm = lambda x, normalized_shape, weight=None, eps=1e-6: (
    x * torch.rsqrt(x.to(torch.float32).pow(2).mean(-1, keepdim=True) + eps)
) * weight


class VcWithCache(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, t, r, cond, spks, offset,
                k1, v1, k2, v2, k3, v3, k4, v4):
        cache = [(k1, v1), (k2, v2), (k3, v3), (k4, v4)]
        u, new_cache = self.model(
            x,
            t,
            r,
            cache=None,
            cond=cond,
            spks=spks,
            offset=offset,
            is_inference=True,
            kv_cache=cache,
        )
        return (
            u,
            new_cache[0][0], new_cache[0][1],
            new_cache[1][0], new_cache[1][1],
            new_cache[2][0], new_cache[2][1],
            new_cache[3][0], new_cache[3][1],
        )


def main() -> int:
    import os
    os.chdir(UPSTREAM)
    config = UPSTREAM / "src" / "config" / "config_40ms_40ms.json"
    with config.open("r", encoding="utf-8") as handle:
        model_config = json.load(handle)
    model = DiT(**model_config["model"])
    model = load_checkpoint(
        model,
        str(ASSETS / "meanvc2_40ms_40ms.safetensors"),
        device="cpu",
        use_ema=True,
    ).float().eval()
    wrapper = VcWithCache(model).eval()

    x = torch.randn(1, 8, 80)
    t = torch.tensor([1.0])
    r = torch.tensor([0.0])
    cond = torch.randn(1, 8, 256)
    spks = torch.randn(1, 256)
    offset = torch.tensor(4, dtype=torch.int64)
    cache = [torch.zeros(1, 2, 4, 64) for _ in range(8)]
    probe_args = (x, t, r, cond, spks, offset, *cache)
    out_path = OUTPUT / "dit_40ms_cache.onnx"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    input_names = ["x", "t", "r", "cond", "spks", "offset"]
    output_names = ["velocity"]
    for index in range(1, 5):
        input_names.extend([f"k{index}", f"v{index}"])
        output_names.extend([f"k{index}_out", f"v{index}_out"])
    torch.onnx.export(
        wrapper,
        probe_args,
        out_path,
        input_names=input_names,
        output_names=output_names,
        opset_version=17,
    )
    graph = onnx.load(str(out_path))
    onnx.checker.check_model(graph)
    session = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    feeds = {
        "x": x.numpy(),
        "t": t.numpy(),
        "r": r.numpy(),
        "cond": cond.numpy(),
        "spks": spks.numpy(),
        "offset": offset.numpy(),
    }
    feeds["k1"] = cache[0].numpy()
    feeds["v1"] = cache[1].numpy()
    feeds["k2"] = cache[2].numpy()
    feeds["v2"] = cache[3].numpy()
    feeds["k3"] = cache[4].numpy()
    feeds["v3"] = cache[5].numpy()
    feeds["k4"] = cache[6].numpy()
    feeds["v4"] = cache[7].numpy()
    actual = session.run(None, feeds)
    expected = wrapper(*probe_args)
    print(json.dumps({
        "component": "dit_40ms_cache",
        "status": "exported",
        "output": str(out_path),
        "output_shapes": [list(value.shape) for value in actual],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
