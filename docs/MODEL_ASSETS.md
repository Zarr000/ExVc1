# Model Assets

## Complete official Hugging Face assets

The following assets were downloaded from `ASLP-lab/MeanVC2`:

- `fastu2pp_80ms.pt`
- `fastu2pp_160ms.pt`
- `meanvc2_120ms_40ms.safetensors`
- `meanvc2_40ms_40ms.safetensors`
- `vocos.pt`

Both official VC checkpoints are retained for controlled benchmark comparison. No canonical checkpoint is selected yet.

## Speaker assets

- `WavLM-Large.pt` was acquired from the Microsoft WavLM release. Its embedded `cfg` is the authority for the ExVc1 WavLM configuration; recorded SHA-256 and size are in `docs/ACQUISITION_MANIFEST.md`.
- `wavlm_large_cfg.pt` is now an exact copy of the config extracted from `WavLM-Large.pt`; it replaces the earlier hand-reconstructed config. The original config loads `wavlm_large_finetune.pth` with 0 missing keys and 1 unexpected key (`loss_calculator.projection.weight`). The inference `ECAPA_TDNN` class does not define or use that training-related key.
- `wavlm_large_finetune.pth` is the fine-tuned WavLM/ECAPA checkpoint acquired from the Google Drive link recorded in upstream `initialization.py`. Its provenance and redistribution terms remain under review.
- `wavlm-large-pytorch_model.bin` is a separate Hugging Face-format mirror. It was not substituted for the original Fairseq checkpoint.

The config/key inspection does not establish speaker-embedding parity on real speech. That remains a separate validation task. Model-weight redistribution and third-party licensing also remain unresolved.
