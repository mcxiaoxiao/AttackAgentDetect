# Strengthened baseline and gallery threshold: exploratory comparison

The common baseline E+C combines command and action-bigram TF–IDF similarities with log-length difference/mean and fixed command-presence Jaccard. Every augmented arm includes these same baseline inputs, the same task folds, gallery draws, classifier, and training-pair weights. B/S/T features use the candidate-2 compact implementation (S is fragment reuse); CTH has no T. E+C and augmented arms use thresholds selected from inner training-task galleries, subject to pair FMR and no-match constraints relative to E+C's inner operating point, then minimize FSR. The nested arm selects the eligible feature combination by inner Hit@1 and uses that arm on the outer fold. Missing-block pairs fall back to E+C; whole-gallery fallback applies to ranking.

Task-macro percentages, 100 matched-gallery draws per query:

| Dataset | Arm | Hit@1 | BA | FMR | FSR | No-match |
|---|---|---:|---:|---:|---:|---:|
| CTH | E+C | 48.71 | 57.47 | 3.88 | 81.18 | 14.40 |
| CTH | E+C+S | 49.58 | 53.93 | 2.78 | 89.35 | 10.44 |
| CTH | Nested selection | 52.91 | 55.71 | 8.59 | 79.99 | 22.79 |
| CTH | E+C+B+S | 53.25 | 54.58 | 8.51 | 82.34 | 22.34 |
| AIT | E+C | 50.10 | 61.22 | 7.57 | 69.98 | 27.21 |
| AIT | E+C+S+T | 53.92 | 61.54 | 6.99 | 69.93 | 26.91 |
| AIT | Nested selection | 52.82 | 61.08 | 6.94 | 70.90 | 26.28 |
| AIT | E+C+B+S+T | 54.10 | 61.90 | 8.46 | 67.75 | 31.58 |

All cohorts and related feature arms were examined during development. The AIT S+T row is highlighted retrospectively and is not an independently selected result; the nested selection is training-fold-selected but still evaluated on previously inspected development cohorts. Outer-fold error constraints can fail despite meeting inner constraints. The strong baseline already includes length and command-presence features, so additional B/S/T results are conditional on that evidence. Scores for baseline and full profile matched earlier control predictions exactly for non-fallback pairs, and fallback masks matched; fallback decisions now use the strengthened baseline, so final metrics can differ. Complete factorial results, task-level metrics, thresholds and predictions are in each dataset directory. `provenance.json` records the wrapper and feature implementation hashes.
