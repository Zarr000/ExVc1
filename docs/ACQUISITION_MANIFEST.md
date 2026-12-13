# Acquisition Manifest

## Official source

| Item | Origin | Commit | Status |
|---|---|---|---|
| MeanVC2 source | https://github.com/ASLP-lab/MeanVC2 | `13acf84c1bf135ea5edad9c245b345289b06b33e` | Cloned cleanly into `upstream/MeanVC2/` |

## Official Hugging Face assets

| File | Purpose | Size bytes | SHA-256 |
|---|---|---:|---|
| `fastu2pp_80ms.pt` | 80 ms ASR checkpoint | 246292087 | `4338739BD13E0F7718276373E9547CE1F9AA02EC0867452860DF9E837F90E4D2` |
| `fastu2pp_160ms.pt` | 160 ms ASR checkpoint | 246275643 | `9A372C1B7178F564A15DA1CD36901D7D0C9081A2FABF53CB6CC0D971DECA4928` |
| `meanvc2_120ms_40ms.safetensors` | Quality-oriented VC checkpoint | 70839448 | `04EA21A4FB55400469E6004AE842C3E7F059F759E92946FB95123418CAD5D818` |
| `meanvc2_40ms_40ms.safetensors` | Lower-latency VC checkpoint | 70839448 | `01CAAFEC9A3991A5514DF9412952D24AE3370406358A01E20E03DF41F2F5D515` |
| `vocos.pt` | Vocos vocoder checkpoint | 33223674 | `DF1F2BA9F7AC35C96832579421EE1ED913A68C3A1D2F8A6536739F902F194A93` |

The hashes match the Hugging Face API LFS object IDs.

## External speaker assets

| File | Origin | Status |
|---|---|---|
| `WavLM-Large.pt` | Microsoft UniLM GitHub release (`https://github.com/microsoft/UniLM/releases`); exact asset URL from upstream `initialization.py`: `https://github.com/microsoft/unilm/releases/download/wavlm/WavLM-Large.pt` | Acquired; 1261965425 bytes; SHA-256 `6FB4B3C3E6AA567F0A997B30855859CB81528EE8078802AF439F7B2DA0BF100F`; source config extracted for ExVc1. |
| `wavlm-large-pytorch_model.bin` | https://huggingface.co/microsoft/wavlm-large | Downloaded; size 1261990257 bytes; SHA-256 `FDEE460E529396DDB2F8C8E8CE0AD74CFB747B726BC6F612E666C7C1E1963C9D`; Hugging Face format, not the original `WavLM-Large.pt` that upstream `initialization.py` expects; not listed in `assets/manifest.json` |
| `wavlm_large_finetune.pth` | Google Drive link in upstream `initialization.py` | Downloaded; size 1301926579 bytes; SHA-256 `51F07E3B94D9E0262A6A675EF5A087BE3DD09E8C62E9D886827F44F82FE7F94B` |
| `wavlm_large_cfg.pt` | Runtime speaker config extracted from the original Microsoft checkpoint's embedded `cfg` | 1908 bytes; SHA-256 `B17F783CA70A14F4AECC1AAEFE4280BB63362EDCD42A891F47D6A99619253AB7` |

The original Microsoft `WavLM-Large.pt` checkpoint was acquired and its embedded `cfg` was extracted. The extracted config is now the active `wavlm_large_cfg.pt`. It differs from the earlier hand-reconstructed config (`extractor_mode`, `feature_grad_mult`, `mask_prob`, and `normalize`). The original config's fine-tuned ECAPA load report has 0 missing keys and 1 unexpected key (`loss_calculator.projection.weight`); that key is not part of the upstream inference `ECAPA_TDNN` module. This establishes config provenance and checkpoint-key compatibility, not end-to-end speaker-embedding parity or redistribution permission.
