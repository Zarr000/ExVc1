from __future__ import annotations

import json
import argparse
from pathlib import Path

import torch
import onnx
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream" / "MeanVC2"
ASSETS = ROOT / "assets" / "upstream-models"
OUTPUT = ROOT / "assets" / "onnx"

import sys
sys.path.insert(0, str(UPSTREAM))
sys.path.insert(0, str(UPSTREAM / "src" / "infer"))
from src.infer.dit_kvcache import DiT
from safetensors.torch import load_file
from src.infer.modules_kvcahe import RMSNorm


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


def decompose_rms_norm(module):
    module.native_rms_norm = False
    return module


class VcWithoutCache(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, t, r, cond, spks, offset):
        u, _ = self.model(
            x,
            t,
            r,
            cache=None,
            cond=cond,
            spks=spks,
            offset=offset,
            is_inference=True,
            kv_cache=None,
        )
        return u


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["40ms", "120ms"], default="40ms")
    args = parser.parse_args()
    import os
    os.chdir(UPSTREAM)
    from src.model.utils import load_checkpoint

    config_name = "config_40ms_40ms.json" if args.model == "40ms" else "config_120ms_40ms.json"
    checkpoint_name = "meanvc2_40ms_40ms.safetensors" if args.model == "40ms" else "meanvc2_120ms_40ms.safetensors"
    config = UPSTREAM / "src" / "config" / config_name
    import json as std_json
    with config.open("r", encoding="utf-8") as handle:
        model_config = std_json.load(handle)
    model = DiT(**model_config["model"])
    model = load_checkpoint(
        model,
        str(ASSETS / checkpoint_name),
        device="cpu",
        use_ema=True,
    ).float().eval()
    wrapper = VcWithoutCache(model).eval()

    x = torch.randn(1, 16 if args.model == "120ms" else 8, 80)
    t = torch.tensor([1.0])
    r = torch.tensor([0.0])
    cond = torch.randn(1, 16 if args.model == "120ms" else 8, 256)
    spks = torch.randn(1, 256)
    offset = torch.tensor(0, dtype=torch.int64)
    probe_args = (x, t, r, cond, spks, offset)
    out_path = OUTPUT / f"dit_{args.model}_no_cache.onnx"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        probe_args,
        out_path,
        input_names=["x", "t", "r", "cond", "spks", "offset"],
        output_names=["velocity"],
        dynamic_axes={
            "x": {1: "frames"},
            "cond": {1: "cond_frames"},
        },
        opset_version=17,
    )
    graph = onnx.load(str(out_path))
    onnx.checker.check_model(graph)
    session = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    actual = session.run(None, {
        "x": x.numpy(),
        "t": t.numpy(),
        "r": r.numpy(),
        "cond": cond.numpy(),
        "spks": spks.numpy(),
        "offset": offset.numpy(),
    })[0]
    expected = wrapper(*probe_args).detach().numpy()
    prefix = OUTPUT / f"dit_{args.model}"
    (prefix.parent / f"{prefix.name}_x.bin").write_bytes(x.numpy().astype("<f4").tobytes())
    (prefix.parent / f"{prefix.name}_cond.bin").write_bytes(cond.numpy().astype("<f4").tobytes())
    (prefix.parent / f"{prefix.name}_spks.bin").write_bytes(spks.numpy().astype("<f4").tobytes())
    (prefix.parent / f"{prefix.name}_velocity.bin").write_bytes(expected.astype("<f4").tobytes())
    print(json.dumps({
        "component": f"dit_{args.model}_no_cache",
        "status": "exported",
        "output": str(out_path),
        "velocity_shape": list(actual.shape),
        "parity_max_abs_error": float(abs(expected - actual).max()),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
