# Candidate-2 length and overlap controls

These controls were rerun after the B/S candidate-2 update, using its frozen task folds, gallery generator, 100 draws, XGBoost scorer, and nested training-fold thresholds. This avoids carrying forward the older same-mode S-gallery controls as if they used the current S definition. Outputs are in `research/results/bst_redesign_20261123_controls/`.

## Results

Task-macro percentages:

| Release | Arm | Hit@1 | BA | FMR | FSR | No-match |
|---|---|---:|---:|---:|---:|---:|
| CTH (17 tasks, 85 traces) | E | 44.40 | 52.04 | 6.47 | 89.46 | 18.45 |
|  | E+B+S | 54.23 | 58.20 | 9.39 | 74.21 | 26.42 |
|  | E+length+presence | 48.71 | 57.47 | 3.88 | 81.18 | 14.40 |
|  | E+length+presence+B+S | 53.56 | 55.94 | 9.20 | 78.92 | 24.67 |
|  | E+B-without-command-overlap+S | 47.89 | 56.43 | 10.50 | 76.65 | 26.75 |
| AIT (12 tasks, 109 traces) | E | 49.50 | 57.05 | 5.69 | 80.22 | 21.90 |
|  | E+B+S+T | 53.06 | 60.74 | 9.06 | 69.46 | 32.59 |
|  | E+length+presence | 50.10 | 61.22 | 7.57 | 69.98 | 27.21 |
|  | E+length+presence+B+S+T | 54.10 | 62.00 | 8.92 | 67.09 | 33.09 |
|  | E+B-without-command-overlap+S+T | 50.13 | 58.27 | 6.97 | 76.48 | 25.78 |

The current CTH length/presence-only control does not dominate E+B+S across the five reported metrics: it lowers FMR and no-match acceptance, while E+B+S has higher Hit@1 and lower FSR. On AIT, the arm without the B command-overlap term is only 0.63 points above E in Hit@1; the full E+B+S+T is 3.56 points above E. This is consistent with command overlap carrying a substantial share of the ranking gain, but is not an isolated causal estimate because the arms differ in more than one input column.

## Scope

All splits and galleries are task-held-out within the same releases. The features can reflect task workflow and collection interface; these results do not establish source-independent behavior recognition. The controls are exploratory and were selected after earlier cohort analyses. Point estimates in the main table intentionally omit intervals, following the manuscript's table-format instruction; task-cluster intervals remain in the metrics JSON and experiment outputs.
