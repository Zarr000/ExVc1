# ExVc1 Asset Manifest

All paths are relative to `D:\ExVoice Development\ExVc1`.

## Asset directories

- `assets/upstream-models/`: present and populated with 10 files.
- `assets/onnx/`: present and populated with 14 files.
- `assets/manifest.json`: present.
- `assets/upstream-model/` (singular): not present. The actual directory is `assets/upstream-models/`.

## `assets/upstream-models/`

| Relative path | Type | Size | SHA-256 | Purpose | Source-only ZIP |
|---|---|---:|---|---|---|
| `assets/upstream-models/fastu2pp_80ms.pt` | `.pt` | 246,292,087 | `4338739BD13E0F7718276373E9547CE1F9AA02EC0867452860DF9E837F90E4D2` | 80 ms Fast-U2++ ASR | Exclude large runtime weight |
| `assets/upstream-models/fastu2pp_160ms.pt` | `.pt` | 246,275,643 | `9A372C1B7178F564A15DA1CD36901D7D0C9081A2FABF53CB6CC0D971DECA4928` | 160 ms Fast-U2++ ASR | Exclude large runtime weight |
| `assets/upstream-models/meanvc2_40ms_40ms.safetensors` | `.safetensors` | 70,839,448 | `01CAAFEC9A3991A5514DF9412952D24AE3370406358A01E20E03DF41F2F5D515` | 40 ms official VC checkpoint | Exclude |
| `assets/upstream-models/meanvc2_120ms_40ms.safetensors` | `.safetensors` | 70,839,448 | `04EA21A4FB55400469E6004AE842C3E7F059F759E92946FB95123418CAD5D818` | 120 ms official VC checkpoint | Exclude |
| `assets/upstream-models/vocos.pt` | `.pt` | 33,223,674 | `DF1F2BA9F7AC35C96832579421EE1ED913A68C3A1D2F8A6536739F902F194A93` | Official Vocos TorchScript checkpoint | Exclude large runtime weight |
| `assets/upstream-models/vocos.safetensors` | `.safetensors` | 33,187,400 | `BFA29A16768D3FBAD1E55614DE059909A063787F88C575EAB5124CCDFF850758` | Converted Vocos tensor weights | Exclude unless a specific Rust validation package is needed |
| `assets/upstream-models/wavlm_large_cfg.pt` | `.pt` | 1,856 | `ED15677754276446564788C48060A6ECCCFAA6286A06EBCCF50850FE2D95C1B4` | Reconstructed WavLM-Large configuration | Metadata only; include if reproducible |
| `assets/upstream-models/wavlm_large_finetune.pth` | `.pth` | 1,301,926,579 | `51F07E3B94D9E0262A6A675EF5A087BE3DD09E8C62E9D886827F44F82FE7F94B` | Fine-tuned WavLM/ECAPA speaker checkpoint | Exclude |
| `assets/upstream-models/wavlm-large-pytorch_model.bin` | `.bin` | 1,261,990,257 | `FDEE460E529396DDB2F8C8E8CE0AD74CFB747B726BC6F612E666C7C1E1963C9D` | Microsoft WavLM-Large base weight | Exclude |
| `assets/upstream-models/.gitkeep` | placeholder | 0 | `E3B0C44298FC1C149AFBF4C8996FB92427AE41E4649B934CA495991B7852B855` | Keeps asset directory in source control | Optional |

## `assets/onnx/`

| Relative path | Type | Size | SHA-256 | Purpose | Source-only ZIP |
|---|---|---:|---|---|---|
| `assets/onnx/fastu2pp_80ms.onnx` | `.onnx` | 75,785,394 | `FCBF858FC235CAEDEDE0625B53B1813AA7F872AFFDB8A3BBA5BA542F74AB77A1` | 80 ms ASR ONNX runtime | Exclude large ONNX |
| `assets/onnx/fastu2pp_160ms.onnx` | `.onnx` | 75,785,394 | `FCBF858FC235CAEDEDE0625B53B1813AA7F872AFFDB8A3BBA5BA542F74AB77A1` | 160 ms ASR ONNX runtime | Exclude large ONNX |
| `assets/onnx/dit_40ms_no_cache.onnx` | `.onnx` | 71,271,543 | `FA771675E7FBC65DC7AA16F123D92F38660F5DDB2E413DC92DEDE7DA0682850C` | 40 ms DiT no-cache graph | Exclude large ONNX |
| `assets/onnx/dit_120ms_no_cache.onnx` | `.onnx` | 71,271,543 | `4D204E1F168D4C58C09851035DBF3681165EC7182AE3AD583AA646C3C715043B` | 120 ms DiT no-cache graph | Exclude large ONNX |
| `assets/onnx/dit_40ms_cache.onnx` | `.onnx` | 71,263,265 | `FE426B9A147E05D8B66C9CC7AA268E1E713DBA66967196697ACD40C123F848FD` | 40 ms DiT KV-cache graph | Exclude large ONNX |
| `assets/onnx/ecapa_only.onnx` | `.onnx` | 33,763,609 | `4C8F80F5C77C7006BF0CB8D9172C9B25F827E4CDD4600CED3B01003AB0DCAA7A` | ECAPA partition only | Exclude large ONNX |
| `assets/onnx/dit_40ms_x.bin` | `.bin` | 2,560 | `59053CEFF5CF69AC2059467A3C140726F10BF90997C11F28D121E0E0E128F6AF` | 40 ms DiT input fixture | Include if fixtures are retained |
| `assets/onnx/dit_40ms_cond.bin` | `.bin` | 8,192 | `A9F4DBEE204F70544FD5189FC2CE28B7BADCC65DB4FF68A0BFE39D292969EDEC` | 40 ms DiT conditioning fixture | Include if fixtures are retained |
| `assets/onnx/dit_40ms_spks.bin` | `.bin` | 1,024 | `0FFBBCA02B49E34F6F3D3A6716D431BCCB96C7A4E8E68292D01F06194AC89E5F` | 40 ms speaker fixture | Include if fixtures are retained |
| `assets/onnx/dit_40ms_velocity.bin` | `.bin` | 2,560 | `E26DA79F017841BA0FDB2EBB520B046E46C813687EF18D65DA5BA7DF29FBC146` | 40 ms Python reference velocity | Include if fixtures are retained |
| `assets/onnx/dit_120ms_x.bin` | `.bin` | 5,120 | `5C78F554A33F270C0CCF630F4F80FB88701FBC7D068B30CE0268E5827CF396BA` | 120 ms DiT input fixture | Include if fixtures are retained |
| `assets/onnx/dit_120ms_cond.bin` | `.bin` | 16,384 | `2A1BF378CD691F1DC7040BB9DADEA19935CD5475978B169E78AC74D03068CEFE` | 120 ms conditioning fixture | Include if fixtures are retained |
| `assets/onnx/dit_120ms_spks.bin` | `.bin` | 1,024 | `7080C9C25DAAF53F51AB977C8ADB0E849C3D6B2A9B4387DD554E31470149CB76` | 120 ms speaker fixture | Include if fixtures are retained |
| `assets/onnx/dit_120ms_velocity.bin` | `.bin` | 5,120 | `17C95C8AAC56F57B5667CC83B79C6704FC8185FB63B3CB677D123721757FE610` | 120 ms Python reference velocity | Include if fixtures are retained |

No ONNX external-data `.data`/`.bin` relationships were discovered for the ASR, DiT, or ECAPA `.onnx` files. The DiT `.bin` files are independent parity fixtures, not ONNX external tensor data.

## Asset manifest

`assets/manifest.json` records selected assets, sizes, and SHA-256 values. It contains 14 manifest entries. Several ONNX and fixture files discovered on disk are not separately listed; they should be reconciled in a later manifest revision.
