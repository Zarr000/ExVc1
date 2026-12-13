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

## Reference-establishment batch

- [~] R0 reference re-baselining and reproducibility: **CONDITIONALLY CLOSED**. Mechanical
  reproducibility and tooling have passed: 33 fixtures match disk, 22/22 Python tooling tests pass,
  the upstream contract is OK, six ONNX graphs are inspected with zero contract mismatches, both
  presets reproduce byte-identically, and Rust fmt/tests/Clippy pass on Windows. Formal closure
  still requires documentation reconciliation, a decision on Git initialization and golden-fixture
  tracking, and a reviewable commit trail. See `docs/R0_CLOSEOUT.md`.
- Later implementation batches have not started and require explicit approval after R0 review.
