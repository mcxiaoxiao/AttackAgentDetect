# Candidate 2: exploratory results

The representation fixes S to within-window 2- and 3-event fragment-reuse statistics and places feature blocks in B,T,S order. This was chosen after inspecting these datasets and earlier experiments, so it is exploratory. Two independent validation sets were not available.

Task-macro AIT Hit@1: E 49.50, E+B 48.87, E+S 45.65, E+T 46.50, E+B+S 48.45, E+B+T 52.07, E+S+T 47.90, E+B+S+T 53.06. Full versus no S: +0.99 percentage points (paired task-bootstrap 95% interval -0.17 to +2.20); full versus no T: +4.61 (0.77 to 8.37). Candidate reuse was selected after viewing this data; these intervals are descriptive and do not correct for prior model selection or all candidate-task dependencies. Neither separate S nor separate T improves Hit@1 over E.

AIT no-match acceptance is 32.59% for full, 27.78% without S, 26.44% without T. The corresponding FMR values are 9.06%, 7.55%, 6.41%; BA values 60.74%, 60.84%, 59.86%. Under previously computed gallery-guarded thresholds for identical model scores and candidate rows, full no-match is 30.12%, versus 25.39% without S. Thus the candidate improves full-model ranking but does not uniformly improve rejection errors; calibration generalization is unresolved.

CTH Hit@1 is E 44.40, E+B 52.26, E+S 47.90, E+B+S 54.23. Candidate identities, same-mode labels and E baseline scores/decisions matched candidate 1 exactly in both datasets; all factorial arms share the same candidates. Existing fingerprint unit functions and candidate-2 S-subset/missing-timing invariants passed; pytest itself is unavailable in the project venv. Same scores for the candidate-2 full profile and prior gallery-guarded S_reuse arm were verified across all candidates and fallback flags.

Candidate 1 predictions and figure remain in `research/results/bst_redesign_20261123/`. New prediction rows, task metrics, paired block-removal calculations, and cross-mode ranks are in `research/results/bst_redesign_20261123_candidate2/`. The same-command previous mode classification experiments and task-only controls were not rerun with this candidate. No generalization claim can be made without a new independent, matched-observation cohort.
