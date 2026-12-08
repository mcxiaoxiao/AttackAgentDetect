# Exploratory fingerprint-method results

Run date: 2026-12-06  
Scope: same-mode trace association and released-source Human/Agent recognition/transfer. These are exploratory results on the CTH and AIT development releases.

## Recommendation

The follow-up kept B/S as the fingerprint base and tested a learned B/S branch fused with a small action-family Transformer. The added B/S branch improves over the matched sequence-only Transformer on AIT task holdout (+20.2 pp, paired 95% task interval +6.6 to +31.5) and AIT source holdout (+19.6 pp, +10.9 to +27.2). However, the fused model does not beat the established common B/S classifier on any panel and does not improve transfer. The standalone transformer's earlier AIT-to-CTH signal is therefore a useful control result, not evidence that a sequence model should replace or extend the primary fingerprint.

The other mathematical variants do not improve trace association consistently. Path order effects fail the shuffled-order control; diagonal and rank-4 PSD metrics reduce some false merges while losing ranking performance. Within-release H/A classification remains strongest with command TF--IDF; the BiGRU, Transformer, and frozen CodeBERT did not beat that comparator.

## Trace association

All association arms use the current same-task/same-recorded-mode gallery protocol, three task-held-out folds, 100 outer gallery draws per query, and the existing 75%-of-baseline rejection budget. Each value is Hit@1 / BA in percent.

| Method | CTH | AIT |
|---|---:|---:|
| B/S(/T) base | 47.47 / 56.19 | 56.67 / 61.38 |
| B/S(/T) + action-family frequency | 43.72 / 53.73 | 56.84 / 61.03 |
| B/S(/T) + antisymmetric second-order path | 46.81 / 55.95 | 57.00 / 61.44 |
| B/S(/T) + frequency and second-order path | 44.12 / 55.50 | 56.45 / 61.12 |
| B/S(/T) + shuffled-order control | 49.10 / 55.23 | 56.54 / 61.37 |
| B/S(/T) + diagonal PSD metric | 47.77 / 53.72 | 51.96 / 59.67 |
| B/S(/T) + rank-4 PSD metric | 45.70 / 52.51 | 38.60 / 52.83 |

The small AIT order-only changes over the current profile are +0.33 pp Hit@1 (paired 95% interval 0.00 to 0.74) and +0.06 pp BA (−0.02 to 0.18). On CTH, shuffled order raises Hit@1 by 1.63 pp (−1.93 to 5.50) while BA changes by −0.96 pp (−3.28 to 1.27). The shuffle control makes an order-based explanation implausible on the present data. The rank-4 metric's AIT Hit@1 falls 18.07 pp and BA falls 8.55 pp; its lower false-merge rate comes with a large false-split increase.

**Decision:** keep B/S(/T) as the association base. These path and PSD extensions do not provide a consistent gain, so retain them as negative controls in the appendix.

## Released-source classification

The common B/S comparator uses the paper's selected B/S scalar summaries plus the fixed command-presence profile. Task-held-out results use five joint CTH/AIT task folds. AIT source holdout keeps six Human participants and three Agent model families intact across three folds. Values are task-macro BA with 95% task-cluster bootstrap intervals.

| Method | CTH tasks | AIT tasks | AIT participant/model holdout |
|---|---:|---:|---:|
| Common B/S profile | 90.4 [86.0, 94.8] | 88.4 [81.3, 94.4] | 89.6 [84.4, 94.8] |
| Command TF--IDF | 94.3 [89.8, 97.8] | 93.6 [88.8, 97.8] | 85.3 [77.8, 92.4] |
| Frozen CodeBERT | 84.7 [78.1, 90.6] | 72.1 [62.5, 81.1] | 66.2 [53.3, 77.3] |
| BiGRU | 85.0 [78.6, 90.7] | 61.0 [54.0, 67.9] | 59.7 [50.4, 69.4] |
| Action-family Transformer | 86.3 [80.2, 91.4] | 65.0 [54.9, 75.1] | 58.3 [47.0, 69.7] |

The TF--IDF task scores match the current main-paper comparison after rounding. Both sequence models and CodeBERT underperform the common B/S profile within AIT and the participant/model holdout. Treat these independent representations as controls; the next experiment directly tests whether a Transformer branch adds value when B/S remains in the model.

## B/S-based neural extension test

We trained three matched neural readouts on the same outer folds: a B/S-only MLP, an action-family Transformer-only control, and a fused B/S-plus-Transformer model. The common B/S classifier from the earlier recognition study remains the primary comparator. This separates two questions: whether the sequence branch improves on a neural B/S control, and whether B/S contributes information beyond sequence-only input. Values are task-macro BA with 95% task-cluster bootstrap intervals.

| Method | CTH task holdout | AIT task holdout | AIT source holdout |
|---|---:|---:|---:|
| Common B/S profile | 90.4 [86.0, 94.8] | 88.4 [81.3, 94.4] | 89.6 [84.4, 94.8] |
| B/S-only MLP | 87.2 [81.5, 92.9] | 84.6 [75.6, 92.4] | 85.6 [76.1, 93.3] |
| Matched sequence-only Transformer | 86.6 [80.4, 92.0] | 61.6 [54.3, 69.2] | 58.8 [48.3, 68.5] |
| B/S + action-family Transformer | 90.4 [85.5, 94.8] | 81.8 [71.7, 90.8] | 78.3 [65.0, 89.2] |

| Matched transfer method | AIT → CTH | CTH → AIT |
|---|---:|---:|
| Common B/S profile | 61.9 [56.2, 67.4] | 57.7 [47.3, 68.4] |
| B/S-only MLP | 47.4 [41.7, 52.9] | 53.9 [47.2, 61.2] |
| Matched sequence-only Transformer | 80.3 [72.7, 86.9] | 62.3 [52.4, 71.4] |
| B/S + action-family Transformer | 58.2 [52.0, 64.5] | 57.2 [49.3, 65.1] |

Fusion versus the matched sequence-only model yields +20.21 pp [6.60, 31.46] on AIT task holdout and +19.58 pp [10.90, 27.22] on AIT source holdout. These are direct indications that the B/S branch contributes information in those within-release AIT panels. The result does not transfer consistently: fusion versus sequence-only is −22.07 pp [−31.48, −12.35] on AIT → CTH and −5.07 pp [−12.50, 2.22] on CTH → AIT. Against the common B/S classifier, paired fusion changes are 0.00 pp [−4.78, 4.78] on CTH tasks, −6.60 [−15.28, 1.39] on AIT tasks, −11.25 [−23.75, 0.00] on the AIT source holdout, −3.70 [−11.11, 3.55] on AIT → CTH, and −0.49 [−16.11, 15.28] on CTH → AIT. No interval supports a consistent gain over the established B/S readout.

**Decision:** retain the existing B/S fingerprint and its common classifier as the primary method. Report B/S-plus-Transformer as an exploratory extension because it shows within-AIT incremental signal over sequence-only input, while the fused model does not improve over the established B/S baseline or generalize consistently across releases. The matched Transformer-only rows are controls, not replacements.

## Source-only cross-release transfer

The source release alone selects the neural model's epoch count using grouped validation. The model is then reinitialized and refit on the full source release; target-release labels are only used for final evaluation. Values are task-macro BA with 95% task-cluster bootstrap intervals. Paired differences compare the standalone sequence controls with the common B/S profile on the same target tasks; see the matched fusion table above for the direct B/S-based extension comparison.

| Method | AIT → CTH | CTH → AIT |
|---|---:|---:|
| Common B/S profile | 61.9 [56.2, 67.4] | 57.7 [47.3, 68.4] |
| Command TF--IDF | 47.7 [45.1, 50.8] | 50.0 [50.0, 50.0] |
| Frozen CodeBERT | 43.2 [37.0, 49.7] | 49.2 [44.0, 54.4] |
| BiGRU | 53.9 [50.0, 57.7] | 59.9 [53.1, 66.3] |
| Action-family Transformer | **74.7 [67.8, 80.9]** | 63.1 [52.4, 72.1] |

| Paired task-cluster change from B/S | AIT → CTH | CTH → AIT |
|---|---:|---:|
| BiGRU | −8.02 [−14.51, −1.23] pp | +2.15 [−13.40, +17.71] pp |
| Action-family Transformer | **+12.81 [+4.17, +20.83] pp** | +5.42 [−12.15, +22.78] pp |

In this standalone control, only the AIT-to-CTH Transformer gain has a paired task-bootstrap interval above zero. The reverse-direction point estimate is positive but uncertain over only 12 AIT tasks. The matched B/S-plus-Transformer result above does not reproduce that advantage; a new collection release is needed before treating either sequence signal as broadly transferable.

## Protocol and reproducibility

- Classification cohort: 206 CTH traces / 54 tasks and 109 AIT runs / 12 tasks. Inputs are ordered command heads or generic action-family sequences; labels, task IDs, source IDs, prompts, outputs, and arguments are excluded from features.
- Neural models: one-layer BiGRU and one-layer Transformer, three fixed seeds, 40-epoch cap, patience 6. Grouped inner folds choose the epoch count; final fold models refit on the complete outer training fold.
- B/S extension: 306 inputs (27 continuous B/S summaries plus 279 fixed presence indicators); continuous-value imputation and standardization are fit inside each training fold. Matched three-seed models are B/S-only MLP, sequence-only Transformer, and concatenated B/S-plus-Transformer. Results and per-record predictions are `recognition/bs_extension_results.json` and `recognition/bs_extension_predictions.csv.gz`.
- Paired bootstrap intervals resample tasks (20,000 replicates), not traces. There is one observed source-release pair per transfer direction, so directional transfer results remain exploratory.
- CodeBERT: `microsoft/codebert-base`, revision `3b0952feddeffad0063f274080e3c23d75e7eb39`; frozen mean pooling, fold-fitted PCA-16, 512-token maximum. One of 315 sequences was truncated. Inference ran on MPS.
- Environment: Python 3.13.3, PyTorch 2.15.0, scikit-learn 1.9.1, NumPy 2.5.5, Transformers 5.26.0.
- Per-record scores, folds, environment, source panels, and paired bootstrap comparisons are under `research/results/fingerprint_methods_20261206/recognition/`. Association scores are under `research/results/fingerprint_methods_20261206/association/`.

## Related method sources

- Path signatures: [Chevyrev and Kormilitzin, *A Primer on the Signature Method in Machine Learning*](https://arxiv.org/abs/1603.03788).
- PSD metric learning: [Weinberger and Saul, *Distance Metric Learning for Large Margin Nearest Neighbor Classification*](https://jmlr.org/papers/v10/weinberger09a.html).
- Frozen code representation: [Feng et al., *CodeBERT: A Pre-Trained Model for Programming and Natural Languages*](https://aclanthology.org/2020.findings-emnlp.139/).
- Transformer sequence encoder: [Vaswani et al., *Attention Is All You Need*](https://arxiv.org/abs/1706.03762); here it is evaluated as an action-family branch fused with the B/S fingerprint, with sequence-only use retained as a control.
- The broader literature scan and related cybersecurity examples are in [`behavioral-fingerprint-mathematical-methods-2026-12-06.md`](behavioral-fingerprint-mathematical-methods-2026-12-06.md).
