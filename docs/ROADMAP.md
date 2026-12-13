# ExVc1 Roadmap

- [x] M0 environment/repository audit
- [x] M1 official source and asset acquisition
- [x] M2 Python reference baseline (offline profile only; the streaming reference profile was established in R0, see docs/REFERENCE_PROFILES.md)
- [~] M3 architecture audit and initial portability matrix (partial)
- [x] M4 Rust foundation
- [~] M5 neural component port
- [ ] M6 full Rust inference CLI (blocked by WavLM export and cache/feature integration)
- [ ] M7 controlled quality improvements
- [ ] M8 low-end optimization
- [ ] M9 verified release candidate

## R1 streaming integration

- [x] WS1 native Kaldi-compatible Fbank (`exvc1-audio`)
- [x] WS2 stateful sliding-window ASR (`exvc1-asr`)
- [x] WS3 BN interpolation (`exvc1-asr`)
- [x] WS4B DiT BN lookahead buffer (`exvc1-decoder`)
- [x] Runtime integration: `VcSession` owns Fbank -> ASR -> interpolation -> BN buffer ->
  DiT for one stream, with explicit file-mode EOF and no realtime flush
- [x] Model-backed integration tests for both presets against `streaming_v1`
- [~] Full engine: WavLM/ECAPA, vocoder, audio I/O, KV-cache parity, and complete
  voice conversion remain open

R1 closes the component-to-condition gap and validates the conditions exactly on the
recorded `bn_up` fixtures. The DiT no-cache path is validated for the first window only;
later windows are not upstream-equivalent because the Rust path has no KV cache. See
`docs/R1_INTEGRATION.md`.

## Reference-establishment batch

- [~] R0 reference re-baselining and reproducibility: **CONDITIONALLY CLOSED**. Mechanical
  reproducibility and tooling have passed: 33 fixtures match disk, 24/24 Python tooling tests pass,
  the upstream contract is OK, six ONNX graphs are inspected with zero contract mismatches, both
  presets reproduce byte-identically, and Rust fmt/tests/Clippy pass on Windows. Formal closure
  still requires documentation reconciliation, a decision on Git initialization and golden-fixture
  tracking, and a reviewable commit trail. See `docs/R0_CLOSEOUT.md`.
- R1 implementation streams have started and the runtime integration boundary is
  complete; the remaining engine work is listed above and in `docs/R1_INTEGRATION.md`.
