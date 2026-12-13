from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.compliance.kaldi as kaldi

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream" / "MeanVC2"
ASSETS = ROOT / "assets" / "upstream-models"
sys.path.insert(0, str(UPSTREAM))
sys.path.insert(0, str(UPSTREAM / "src" / "infer"))

from src.infer.dit_kvcache import DiT
from src.model.utils import load_checkpoint

sys.path.insert(0, str(UPSTREAM / "runtime" / "src"))
from speaker import init_speaker_model, extract_embedding


PRESETS = {
    "40ms": {
        "asr": "fastu2pp_80ms.pt",
        "vc": "meanvc2_40ms_40ms.safetensors",
        "config": "config_40ms_40ms.json",
        "window": 11,
        "stride": 8,
        "offset_init": 4,
        "offset_step": 2,
        "req_cache": 4,
        "chunk_size": 4,
    },
    "120ms": {
        "asr": "fastu2pp_160ms.pt",
        "vc": "meanvc2_120ms_40ms.safetensors",
        "config": "config_120ms_40ms.json",
        "window": 19,
        "stride": 16,
        "offset_init": 8,
        "offset_step": 4,
        "req_cache": 8,
        "chunk_size": 12,
    },
}


def wavlm_large_config() -> dict:
    return {
        "extractor_mode": "default",
        "encoder_layers": 24,
        "encoder_embed_dim": 1024,
        "encoder_ffn_embed_dim": 4096,
        "encoder_attention_heads": 16,
        "activation_fn": "gelu",
        "layer_norm_first": True,
        "conv_feature_layers": "[(512,10,5)] + [(512,3,2)] * 4 + [(512,2,2)] * 2",
        "conv_bias": False,
        "feature_grad_mult": 0.0,
        "normalize": False,
        "dropout": 0.0,
        "attention_dropout": 0.0,
        "activation_dropout": 0.0,
        "encoder_layerdrop": 0.0,
        "dropout_input": 0.0,
        "dropout_features": 0.0,
        "mask_length": 10,
        "mask_prob": 0.0,
        "mask_selection": "static",
        "mask_other": 0,
        "no_mask_overlap": False,
        "mask_min_space": 1,
        "mask_channel_length": 10,
        "mask_channel_prob": 0.0,
        "mask_channel_selection": "static",
        "mask_channel_other": 0,
        "no_mask_channel_overlap": False,
        "mask_channel_min_space": 1,
        "conv_pos": 128,
        "conv_pos_groups": 16,
        "relative_position_embedding": True,
        "num_buckets": 320,
        "max_distance": 800,
        "gru_rel_pos": True,
    }


def create_fixtures(output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    sample_rate = 16000
    duration = 2.0
    t = np.arange(int(sample_rate * duration), dtype=np.float32) / sample_rate
    source = 0.18 * np.sin(2 * np.pi * 220 * t)
    source += 0.08 * np.sin(2 * np.pi * 440 * t)
    reference = 0.18 * np.sin(2 * np.pi * 165 * t)
    reference += 0.06 * np.sin(2 * np.pi * 330 * t)
    source_path = output_dir / "synthetic_source.wav"
    reference_path = output_dir / "authorized_synthetic_reference.wav"
    sf.write(source_path, source, sample_rate)
    sf.write(reference_path, reference, sample_rate)
    return source_path, reference_path


def extract_bn(wav_path: Path, asr_model, preset: dict) -> np.ndarray:
    wav, sample_rate = sf.read(wav_path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sample_rate != 16000:
        wav = torch.nn.functional.interpolate(
            torch.from_numpy(wav).unsqueeze(0).unsqueeze(0),
            size=int(len(wav) * 16000 / sample_rate),
            mode="linear",
            align_corners=False,
        ).squeeze().numpy()
    wav_tensor = torch.from_numpy(wav * (1 << 15)).unsqueeze(0)
    fbanks = kaldi.fbank(
        wav_tensor,
        frame_length=25,
        frame_shift=10,
        snip_edges=True,
        num_mel_bins=80,
        energy_floor=0.0,
        dither=0.0,
        sample_frequency=16000,
    ).squeeze(0)

    offset = preset["offset_init"]
    att_cache = torch.zeros(6, 4, preset["req_cache"], 128)
    cnn_cache = torch.zeros(6, 1, 256, 8)
    features = []
    i = 0
    while i + preset["window"] <= fbanks.shape[0]:
        fb = fbanks[i:i + preset["window"]].unsqueeze(0)
        out, att_cache, cnn_cache = asr_model(
            fb,
            torch.tensor(offset, dtype=torch.int64),
            torch.tensor(preset["req_cache"], dtype=torch.int64),
            att_cache,
            cnn_cache,
        )
        features.append(out.squeeze(0).detach())
        offset += preset["offset_step"]
        i += preset["stride"]
    if not features:
        raise RuntimeError("ASR produced no BN frames")
    return torch.cat(features, dim=0).cpu().numpy()


@torch.inference_mode()
def vc_inference(model, vocos, bn: np.ndarray, speaker: np.ndarray,
                 preset: dict, device: torch.device, steps: int):
    timesteps = torch.linspace(1.0, 0.0, steps + 1, device=device)
    bn_t = torch.from_numpy(bn).to(device).unsqueeze(0).transpose(1, 2)
    bn_t = torch.nn.functional.interpolate(
        bn_t,
        size=int(bn_t.shape[2] * 4),
        mode="linear",
        align_corners=True,
    ).transpose(1, 2)
    spk_t = torch.from_numpy(speaker).to(device)
    if spk_t.ndim == 1:
        spk_t = spk_t.unsqueeze(0)
    seq_len = bn_t.shape[1]
    chunk_size = preset["chunk_size"]
    block_size = 4
    noise = torch.randn(1, seq_len, 80, device=device, dtype=bn_t.dtype)
    chunks = []
    offset = 0
    kv_cache = None
    for chunk_id in range((seq_len + chunk_size - 1) // chunk_size):
        start = chunk_id * chunk_size
        mid = min(start + chunk_size, seq_len)
        end = min(mid + block_size, seq_len)
        curr_len = mid - start
        cond = torch.cat([bn_t[:, start:mid], bn_t[:, mid:end]], dim=1)
        x = noise[:, start:end]
        for i in range(steps):
            t = timesteps[i]
            r = timesteps[i + 1]
            u, tmp_kv = model(
                x,
                torch.full((x.size(0),), t, device=device),
                torch.full((x.size(0),), r, device=device),
                cache=None,
                cond=cond,
                spks=spk_t,
                offset=offset,
                is_inference=True,
                kv_cache=kv_cache,
            )
            x = x - (t - r) * u
        kv_cache = tmp_kv
        chunks.append(x[:, :curr_len])
        offset += curr_len
    mel = torch.cat(chunks, dim=1).transpose(1, 2)
    wav = vocos.decode((mel + 1) / 2)
    return mel, wav


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["40ms", "120ms"], default="40ms")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--steps", type=int, default=1)
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(args.device)
    preset = PRESETS[args.model]

    config_path = ASSETS / "wavlm_large_cfg.pt"
    if not config_path.exists():
        torch.save(wavlm_large_config(), config_path)

    fixture_dir = ROOT / "tests" / "fixtures"
    source_path, reference_path = create_fixtures(fixture_dir)

    asr = torch.jit.load(ASSETS / preset["asr"], map_location="cpu")
    asr.eval()

    vc_config = UPSTREAM / "src" / "config" / preset["config"]
    with vc_config.open("r", encoding="utf-8") as handle:
        model_config = json.load(handle)
    vc = DiT(**model_config["model"]).to(device)
    vc = load_checkpoint(vc, str(ASSETS / preset["vc"]), device=args.device, use_ema=True)
    vc.float().eval()

    vocos = torch.jit.load(ASSETS / "vocos.pt", map_location=args.device).to(device)
    vocos.eval()

    speaker = init_speaker_model(
        ckpt_path=str(ASSETS / "wavlm_large_finetune.pth"),
        device=args.device,
        wavlm_config=str(config_path),
    )

    start = time.perf_counter()
    bn = extract_bn(source_path, asr, preset)
    spk = extract_embedding(speaker, str(reference_path), device=args.device).cpu().numpy()
    feature_time = time.perf_counter() - start

    start = time.perf_counter()
    mel, wav = vc_inference(vc, vocos, bn, spk, preset, device, args.steps)
    inference_time = time.perf_counter() - start

    output_path = ROOT / "benchmarks" / f"baseline_{args.model}_{args.device}.wav"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, wav.cpu().squeeze().numpy(), 16000)
    mel_path = ROOT / "benchmarks" / f"baseline_{args.model}_{args.device}_mel.npy"
    np.save(mel_path, mel.cpu().numpy())

    duration = wav.numel() / 16000
    print(json.dumps({
        "model": args.model,
        "device": args.device,
        "torch": torch.__version__,
        "cuda": torch.cuda.is_available(),
        "bn_shape": list(bn.shape),
        "speaker_shape": list(spk.shape),
        "mel_shape": list(mel.shape),
        "wav_frames": wav.numel(),
        "wav_seconds": duration,
        "feature_seconds": feature_time,
        "inference_seconds": inference_time,
        "rtf": inference_time / max(duration, 1e-9),
        "output": str(output_path),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
