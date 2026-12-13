from pathlib import Path
import numpy as np
import torch
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets" / "upstream-models"
OUT = ROOT / "benchmarks"

torch.manual_seed(1234)
mel = torch.randn(1, 80, 192, dtype=torch.float32)
vocos = torch.jit.load(ASSETS / "vocos.pt", map_location="cpu").eval()
with torch.no_grad():
    embed = vocos.backbone.embed(mel)
    normed = vocos.backbone.norm(embed.transpose(1, 2)).transpose(1, 2)
    block0 = getattr(vocos.backbone.convnext, "0")(normed, None)
    backbone = vocos.backbone(mel, None)
    spectrum = vocos.head.out(backbone)
    wav = vocos.decode(mel).cpu().numpy().astype("<f4")

mel_numpy = mel.cpu().numpy().astype("<f4")
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "vocos_mel.bin").write_bytes(mel_numpy.tobytes())
(OUT / "vocos_python.bin").write_bytes(wav.tobytes())
sf.write(OUT / "vocos_python.wav", wav.squeeze(), 16000)
S = vocos.head.out(backbone).transpose(1, 2)
mag, phase = S.chunk(2, dim=1)
magnitude = torch.exp(mag).clamp(max=1e2)
real = magnitude * torch.cos(phase)
imag = magnitude * torch.sin(phase)
(OUT / "vocos_real.bin").write_bytes(real.detach().cpu().numpy().astype("<f4").tobytes())
(OUT / "vocos_imag.bin").write_bytes(imag.detach().cpu().numpy().astype("<f4").tobytes())
complex_spectrum = torch.complex(real, imag)
istft = torch.istft(
    complex_spectrum,
    n_fft=640,
    hop_length=160,
    win_length=640,
    window=vocos.head.istft.window,
    center=True,
).detach().cpu().numpy().astype("<f4")
(OUT / "vocos_istft_center_python.bin").write_bytes(istft.tobytes())
for name, value in {
    "embed": embed,
    "normed": normed,
    "block0": block0,
    "backbone": backbone,
    "spectrum": spectrum,
}.items():
    (OUT / f"vocos_{name}_python.bin").write_bytes(value.cpu().numpy().astype("<f4").tobytes())
for name, value in {
    "embed": embed,
    "normed": normed,
    "block0": block0,
    "backbone": backbone,
    "spectrum": spectrum,
}.items():
    flat = value.detach().flatten()[:12].tolist()
    print(name, flat)
print({
    "mel_shape": list(mel_numpy.shape),
    "wav_shape": list(wav.shape),
    "wav_frames": wav.size,
})
