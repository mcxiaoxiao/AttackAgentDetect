# Changelog

## 0.2.1

- Make Jensen–Shannon divergence summation deterministic across Python hash seeds. This can change the last floating-point bits of S4 and raw matrix hashes.
- Add a cross-process reproducibility regression test.

## 0.2.0

- Expose the 33-measurement B/S/T catalog with the default 14-measurement bst-3 profile and preserved bst-1/bst-2 mappings.
- Export scalar windows, signatures, coverage and summaries as strict JSON with null for missing measurements.
- Add two-feature, six-feature and full trainable compact LR pair scorers with training-fitted vocabularies, scaling and shared availability rules.
- Add `extract`, `dimensions`, `--version` and `python -m attackagent` command-line entry points.
- Validate window settings, aligned inputs, timing values, pair indices and training labels.
- Normalize legacy public cosine scores to [0, 1], correcting overlap counts in previous development builds.
- Add release tests, Python and OS CI, build validation, examples and publishing documentation.
