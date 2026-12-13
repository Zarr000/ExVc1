# License Audit

## MeanVC2

The upstream README identifies MeanVC2 as Apache License 2.0, and the Hugging Face model metadata also reports `license: apache-2.0`.

The upstream GitHub checkout inspected during acquisition does not contain a `LICENSE` or `COPYING` file. This is an unresolved repository-packaging issue, not a basis for changing the stated upstream license.

Preserve:

- ASLP-lab attribution
- MeanVC2 repository attribution
- Apache License 2.0 notice
- Third-party dependency licenses
- Any modification and substantial-change record

Do not relicense third-party model weights or imply endorsement.

## External assets

- WavLM-Large: acquired from Microsoft's official UniLM GitHub release
  (`https://github.com/microsoft/UniLM/releases`; the exact asset URL recorded by upstream
  `initialization.py` is
  `https://github.com/microsoft/unilm/releases/download/wavlm/WavLM-Large.pt`). Review its model card
  and dependency terms before redistribution. This is not a Hugging Face download; the separate
  `wavlm-large-pytorch_model.bin` mirror was not used.
- ECAPA-TDNN fine-tuned weight: acquired from the Google Drive link in upstream `initialization.py` (see `docs/ACQUISITION_MANIFEST.md`). Its provenance, training-data terms and redistribution terms remain unresolved.
- Hugging Face MeanVC2 assets: license metadata is Apache 2.0, but exact weight-license terms require final verification against upstream notices.

## Responsibility and status

Zarr Team coordinates the project-level licensing and redistribution audit. This document makes no legal conclusions.

**Public distribution remains blocked** until the relevant licenses, notices and model-asset terms have been reviewed. Do not assume that any upstream code, model weight or third-party component can be redistributed.

Third-party components named in the upstream README acknowledgements or source headers, each needing its own licence and notice review: F5-TTS (DiT/CFM backbone), Vocos, WavLM (Microsoft unilm), ECAPA-TDNN (`lawlict/ECAPA-TDNN`; upstream `ecapa_tdnn.py` files state the code is borrowed from it), WeNet (ASR encoder; `run_rt.py` notes the Fast-U2++ JIT model is adapted from the WeNet version), and s3prl. The upstream checkout contains no LICENSE, COPYING or NOTICE file.

Voice data is governed separately by `docs/REAL_SPEECH_DATA_POLICY.md`.
