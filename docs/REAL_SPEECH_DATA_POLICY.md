# Real-Speech Data and Consent Requirements

**Status: no real-speech evaluation dataset has been selected. Real-speech parity and listening
evaluation are explicitly PENDING.** Until the conditions below are met and recorded, all
fixtures use the synthetic signals in `tests/fixtures/` (sine-based; no human voice).

This document lists requirements to satisfy. It is not a legal opinion. Zarr Team coordinates the
project-level licensing and redistribution audit.

## Hard rules

1. Do not use any voice recording without authorization for this specific purpose.
2. Do not use unauthorized recordings as a conversion *source* or as a *target/reference* voice.
3. Do not place personal voice recordings, or embeddings derived from them, in the source handoff
   archive or the repository. Real recordings and derived fixtures live outside the repository,
   referenced by hash only.
4. Do not facilitate unauthorized voice cloning: every target voice used in an evaluation must
   have documented consent from the speaker.

## Required before any real-speech use (checklist)

For each dataset or recording set, record the answers in a `docs/datasets/<name>.md` file (to be
created when a dataset is chosen):

- [ ] Name, publisher, version, retrieval URL and date, and file hashes.
- [ ] Licence text reviewed by the Zarr Team licensing coordinator. Confirm explicitly whether it
      permits: (a) use in automated tests and benchmarks, (b) voice-conversion and speaker-
      embedding experiments, (c) storing derived data (mels, embeddings, converted audio), and
      (d) any redistribution (the default assumption is: none).
- [ ] Speaker consent: how consent was obtained (original dataset terms, or a signed consent for
      Zarr Team use), its scope (conversion as source, as target, publication of results), and how
      to withdraw it.
- [ ] Speaker ages: no recordings of minors unless the dataset's terms and applicable law are
      reviewed and approved in writing.
- [ ] Storage location, access list and retention/deletion plan, outside the repository.
- [ ] Whether results (audio samples, plots) may be shared outside Zarr Team.
- [ ] How converted audio is labelled so it cannot be mistaken for the real speaker.

## Selection criteria to decide later (not decisions)

Licence clarity for the intended use; speaker consent documentation; language and recording
conditions that match the target use (voice chat, gaming headsets); enough speakers for a
source/target matrix; small enough to store on test machines.

## What is allowed now

* Synthetic fixtures in `tests/fixtures/` and generated Gaussian speaker embeddings
  (`--spk-synthetic-seed`), clearly labelled synthetic in every manifest.
* Component probes with random inputs.

These can establish determinism, shapes, state handling and regression guards. They cannot
establish speech quality or speaker similarity, and real-speech parity claims must not be made
from them.
