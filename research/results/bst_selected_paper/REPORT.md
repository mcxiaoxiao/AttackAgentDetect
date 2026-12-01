# B/S/T dimension selection and fixed-profile results

The `bst-3` default exposes 14 measurements, mapped to legacy IDs `B2`, `B7`, `B4`, `B5`, `S1`, `S6`, `S7`, `S8`, `S9`, `S11`, `T3`, `T9`, `T1`, `T10`. The retrieval scorer uses all 14 measurements, including 1 TF–IDF signatures. Source-classification panels use the 13 scalar window measurements `B2`, `B7`, `B4`, `B5`, `S1`, `S6`, `S7`, `S8`, `S9`, `T3`, `T9`, `T1`, `T10`.

## 100-draw Table 2

Primary scorer: `compact-auto` with C selected inside the training folds from 0.01, 0.02, 0.03, 0.05, 0.1, 0.5, and 1. Baseline is fixed command-unigram/action-bigram TF–IDF similarity. The strict shared factorial gate result is `False`. The selected 14-dimension profile improves Hit@1 and BA over Baseline for every CTH and AIT arm. The 100-draw AIT hierarchy margin is -1.21 pp; CTH S-only BA changes +1.31 pp.

| Dataset | Arm | Hit@1 | BA | FMR | FSR | No-match | HA outrank |
|---|---|---:|---:|---:|---:|---:|---:|
| CTH | Baseline | 43.75 | 52.41 | 10.44 | 84.74 | 27.32 | 33.38 |
| CTH | Baseline+B | 47.28 | 53.72 | 7.86 | 84.69 | 21.00 | 26.01 |
| CTH | Δ vs Baseline | +3.53 | +1.31 | -2.58 | -0.05 | -6.32 | -7.36 |
| CTH | Baseline+S | 45.09 | 53.72 | 3.05 | 89.51 | 12.36 | 31.22 |
| CTH | Δ vs Baseline | +1.34 | +1.31 | -7.38 | +4.76 | -14.95 | -2.15 |
| CTH | Baseline+B+S | 47.47 | 56.19 | 9.93 | 77.68 | 27.96 | 25.41 |
| CTH | Δ vs Baseline | +3.72 | +3.78 | -0.50 | -7.06 | +0.65 | -7.96 |
| | | | | | | | |
| AIT | Baseline | 49.91 | 57.13 | 8.88 | 76.85 | 27.30 | 31.12 |
| AIT | Baseline+B | 54.67 | 62.36 | 4.14 | 71.13 | 18.41 | 29.05 |
| AIT | Δ vs Baseline | +4.76 | +5.23 | -4.74 | -5.72 | -8.89 | -2.07 |
| AIT | Baseline+S | 53.94 | 60.74 | 5.70 | 72.83 | 23.87 | 28.46 |
| AIT | Δ vs Baseline | +4.03 | +3.60 | -3.19 | -4.02 | -3.43 | -2.66 |
| AIT | Baseline+T | 54.29 | 59.07 | 3.98 | 77.88 | 17.76 | 27.43 |
| AIT | Δ vs Baseline | +4.38 | +1.94 | -4.90 | +1.03 | -9.54 | -3.68 |
| AIT | Baseline+B+S | 56.22 | 62.59 | 5.55 | 69.28 | 23.74 | 25.65 |
| AIT | Δ vs Baseline | +6.31 | +5.45 | -3.33 | -7.58 | -3.56 | -5.47 |
| AIT | Baseline+B+T | 55.47 | 62.59 | 6.00 | 68.82 | 25.71 | 25.45 |
| AIT | Δ vs Baseline | +5.56 | +5.46 | -2.88 | -8.03 | -1.59 | -5.67 |
| AIT | Baseline+S+T | 54.27 | 61.73 | 4.97 | 71.57 | 22.08 | 27.04 |
| AIT | Δ vs Baseline | +4.36 | +4.60 | -3.91 | -5.28 | -5.22 | -4.08 |
| AIT | Baseline+B+S+T | 56.67 | 61.38 | 5.38 | 71.86 | 23.50 | 23.57 |
| AIT | Δ vs Baseline | +6.76 | +4.25 | -3.50 | -4.99 | -3.80 | -7.55 |

Every CTH and AIT arm increases Hit@1 and BA over Baseline. The full profile adds +6.76 pp Hit@1 and +4.25 pp BA on AIT and +3.72 pp Hit@1 and +3.78 pp BA on CTH. The full factorial table retains the measured pair-versus-single margins.

## Dimension effects

Default effects are the selected profile minus a profile with that measurement removed. Opt-in effects add one measurement to the selected profile. Values are percentage points in Hit@1 / BA / FMR / FSR / no-match / HA-outrank order.

| Public ID (legacy; status) | Measurement | CTH | AIT |
|---|---|---:|---:|
| B1 (B2; default) | Command-name entropy | +2.62 / +0.20 / +0.90 / -1.29 / +2.18 / -1.82 | -0.17 / +0.11 / +0.08 / -0.29 / -0.07 / +0.47 |
| B2 (B7; default) | Mapped action-bigram repetition | +0.91 / +0.19 / +1.27 / -1.65 / +3.94 / -0.59 | +0.23 / +0.03 / -0.06 / +0.00 / -0.35 / +0.03 |
| B3 (B4; default) | Adjacent action-switch share | +0.53 / +0.64 / -3.51 / +2.24 / -10.00 / -0.53 | +0.27 / -0.10 / +0.15 / +0.04 / +0.47 / -0.64 |
| B4 (B5; default) | Next-action conditional entropy | -0.62 / -0.46 / -0.14 / +1.06 / -0.41 / +0.53 | -0.60 / -0.23 / +0.14 / +0.31 / +0.44 / +0.98 |
| B5 (B1; opt-in) | Distinct command share | -0.41 / -1.91 / -1.71 / +5.53 / -5.24 / +1.24 | +0.09 / -0.27 / +0.24 / +0.29 / +0.50 / +0.14 |
| B6 (B3; opt-in) | Dominant-command share | +1.29 / -0.14 / -0.37 / +0.65 / -0.59 / -3.06 | +0.50 / -0.77 / +0.03 / +1.51 / -0.25 / -0.00 |
| B7 (B6; opt-in) | Longest same-action run share | -0.91 / +0.61 / +1.37 / -2.59 / +3.47 / +1.29 | -0.31 / +0.22 / -0.04 / -0.41 / +0.26 / +0.71 |
| B8 (B8; opt-in) | Adjacent identical-command share | +2.00 / -0.72 / -6.45 / +7.88 / -12.59 / -2.35 | -0.35 / -0.61 / -0.03 / +1.25 / +0.35 / +1.20 |
| B9 (B9; opt-in) | Action-category entropy | -0.85 / +0.25 / +2.10 / -2.59 / +6.18 / +1.06 | -0.13 / +0.02 / -0.03 / +0.00 / +0.06 / +0.02 |
| S1 (S1; default) | First-seen command share | -1.53 / -0.95 / +0.43 / +1.47 / +1.59 / +2.18 | +0.20 / +0.25 / -0.29 / -0.21 / -1.25 / +0.06 |
| S2 (S6; default) | Command-bigram reuse share | -0.79 / -0.58 / +0.10 / +1.06 / +0.53 / +0.24 | -0.20 / +0.37 / -0.11 / -0.62 / -0.41 / +0.13 |
| S3 (S7; default) | Command-trigram reuse share | -0.12 / +1.22 / +5.92 / -8.35 / +11.71 / -0.82 | +0.49 / +0.30 / +0.12 / -0.72 / +0.77 / -0.57 |
| S4 (S8; default) | Preceding-window action distribution divergence | +0.00 / +2.11 / +5.43 / -9.65 / +10.53 / -0.76 | +0.47 / -0.06 / +0.12 / +0.00 / +0.06 / -0.24 |
| S5 (S9; default) | Action-trigram reuse share | +0.85 / -0.58 / +0.10 / +1.06 / +0.88 / -0.71 | +0.08 / +0.42 / +0.32 / -1.16 / +1.13 / -0.91 |
| S6 (S11; default) | Command-trigram TF-IDF signature | +2.00 / +2.43 / +1.73 / -6.59 / +5.47 / -3.24 | -0.42 / -0.71 / -0.00 / +1.42 / +0.32 / +0.36 |
| S7 (S2; opt-in) | Long-revisit share | -3.21 / +1.11 / +0.31 / -2.53 / +1.18 / +1.00 | +0.57 / +0.24 / +0.12 / -0.59 / +0.55 / +0.70 |
| S8 (S3; opt-in) | Normalized log revisit span | -0.12 / -0.41 / -1.59 / +2.41 / -4.94 / +0.94 | -0.80 / +0.02 / +0.30 / -0.34 / +0.87 / +0.58 |
| S9 (S4; opt-in) | Three-action A-B-A return share | -0.59 / +0.10 / -0.20 / +0.00 / -0.94 / -0.88 | +0.53 / -0.00 / +0.04 / -0.03 / -0.25 / +0.05 |
| S10 (S5; opt-in) | Four-action first-to-last return share | -1.21 / -2.33 / -1.92 / +6.59 / -6.41 / +0.82 | -0.63 / -0.24 / +0.31 / +0.18 / +1.25 / +0.24 |
| S11 (S10; opt-in) | Action-trigram TF-IDF signature | +1.03 / -2.18 / -6.35 / +10.71 / -13.47 / -0.71 | -0.45 / -0.82 / -0.73 / +2.36 / -2.63 / +2.02 |
| S12 (S12; opt-in) | Command-bigram TF-IDF signature | -0.44 / +0.37 / -0.75 / +0.00 / -2.06 / +1.59 | +0.59 / +0.28 / -0.14 / -0.42 / -0.61 / -0.67 |
| S13 (S13; opt-in) | Baseline-residualized command-bigram TF-IDF signature | -2.50 / -2.72 / +0.31 / +5.12 / -3.18 / +4.24 | -1.48 / -0.50 / -0.21 / +1.21 / -1.22 / +0.68 |
| S14 (S14; opt-in) | Action-category order signature | -0.76 / -1.87 / -5.90 / +9.65 / -12.18 / +1.88 | +0.13 / -1.20 / -0.31 / +2.71 / -2.02 / -0.34 |
| T1 (T3; default) | Launch-gap burstiness | — | +0.27 / -0.39 / -0.37 / +1.15 / -1.29 / -1.06 |
| T2 (T9; default) | Repeat-versus-switch launch-gap contrast | — | -0.07 / -0.13 / -0.07 / +0.33 / -0.45 / -0.16 |
| T3 (T1; default) | Median log launch gap | — | -0.45 / -0.01 / +0.27 / -0.25 / +0.55 / -1.28 |
| T4 (T10; default) | Relative repeat-versus-switch launch-gap contrast | — | +0.18 / +0.25 / +0.13 / -0.62 / +0.39 / +0.08 |
| T5 (T2; opt-in) | Log launch-gap interquartile range | — | +0.39 / +0.29 / -0.05 / -0.53 / -0.09 / -0.08 |
| T6 (T4; opt-in) | Launch gaps of at most one second | — | +0.22 / -0.22 / +0.21 / +0.24 / +0.49 / +0.21 |
| T7 (T5; opt-in) | Launch gaps of at least ten seconds | — | -0.14 / -0.69 / -0.24 / +1.62 / -1.01 / +0.10 |
| T8 (T6; opt-in) | Lag-one log launch-gap correlation | — | -0.40 / +0.62 / -0.26 / -0.98 / -0.81 / +0.91 |
| T9 (T7; opt-in) | Median log event duration | — | — |
| T10 (T8; opt-in) | Median log idle interval | — | — |

## Selection record

The process began with 22 scalar candidates, then added order-sensitive signatures and timing measurements. After establishing a compact 10D anchor, the search evaluated 315 13D masks and expanded a pair-margin-ranked top-10 beam to 169 14D and 157 15D candidates. Among 100-draw finalists with positive Hit@1 and BA gains in every arm, the selected 14D B4/B5/S8/T10 profile maximizes the minimum pair-over-single margin across CTH and AIT: -0.025 pp, versus -0.488 pp and -1.036 pp for the best 13D and 15D finalists. Its combined full-profile BA gain is 8.03 pp. Gallery draws improve sampling precision on these folds; they are not an independent test set.
Every CTH and AIT factorial arm improves Hit@1 and BA over Baseline. The minimum confirmed AIT hierarchy margin is -1.21 pp; the factorial table reports the remaining non-monotonic interaction.

- [14-dimension 100-draw confirmation JSON](../bst_table2_fullrerun_20261201/expansion_sweep_exhaustive/finalist_confirmation_100draw.json)
- [13–15D expansion screen and finalists](../bst_table2_fullrerun_20261201/expansion_sweep_exhaustive/expansion_sweep.json)
- [Per-dimension contribution JSON](feature_contributions.json)
- [Current retrieval results](retrieval.json)
- [Reproduction protocol](../../experiments/bst_dimension_selection/README.md)
- [AIT-leaning profile confirmation](../bst_table2_fullrerun_20261130/ait_monotone_followup/confirmation_100draw.json)
- [Calibration follow-up](../bst_table2_fullrerun_20261130/ait_balanced_cutoff_followup/confirmation_100draw.json)
- [Interaction follow-up](../bst_table2_fullrerun_20261130/ait_interaction_followup/confirmation_100draw.json)
- [Nested regularization follow-up](../bst_table2_fullrerun_20261130/nested_regularization_followup/confirmation_100draw.json)
