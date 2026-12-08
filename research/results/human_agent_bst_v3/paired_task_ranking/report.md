# Same-task H/A pairwise ranking

**Run:** 2026-11-23. **Status:** post-hoc exploratory. The CTH/AIT cohorts and prior classification and transfer results were already inspected. This is not independent confirmation.

## Task-held-out ablation

Every evaluation pair contains one Human and one Agent trace from the same held-out task. The model is trained on task-matched pairs from other tasks. We report mean pairwise ranking accuracy per task, then macro-average across tasks; ties count as 0.5. The chance reference is 50%. Five outer task folds are used, with three inner task folds selecting logistic regularization separately for each arm. Thresholding is not used.

| Split | Compact B/S | Command repertoire | B/S + repertoire | B/S + categories | Expanded B/S |
|---|---:|---:|---:|---:|---:|
| CTH, 54 tasks / 206 traces | 86.7 [78.1, 94.1] | 96.8 [93.4, 99.4] | 97.5 [93.2, 100.0] | 84.9 [75.9, 92.9] | 97.5 [93.2, 100.0] |
| AIT, 12 tasks / 109 traces | 77.5 [68.1, 85.7] | 98.8 [97.4, 100.0] | 98.3 [96.2, 100.0] | 84.7 [75.7, 92.4] | 97.1 [94.9, 99.0] |

Values are task-macro pairwise accuracy in percent with 95% task-bootstrap intervals. Paired expanded B/S minus compact B/S task-level differences are +10.8 points [4.0, 18.8] for CTH and +19.6 [12.7, 27.3] for AIT. Categories alone do not improve the compact arm. The command repertoire is highly informative on both releases; the combined fingerprint preserves nearly the same ranking accuracy. This does not establish that command identity is actor-intrinsic.

On AIT, adding timing raises compact B/S from 77.5% to compact B/S/T 88.2% [80.3, 95.3]. Expanded B/S/T reaches 97.4% [94.3, 100.0], a paired +9.1 points [4.2, 15.0] over compact B/S/T. CTH does not have validated comparable command-level times.

## Strict cross-dataset ranking

The ranker and regularization are selected using source-side task folds only. Target labels are used only to form Human/Agent comparisons and evaluate their ordering. T is omitted in both directions.

| Train → test | Compact B/S | Command repertoire | B/S + repertoire | B/S + categories | Expanded B/S |
|---|---:|---:|---:|---:|---:|
| AIT → CTH, 54 target tasks | 71.3 [62.0, 79.9] | 67.1 [56.8, 76.5] | 61.7 [51.2, 71.9] | 65.1 [54.6, 75.6] | 65.1 [54.9, 75.0] |
| CTH → AIT, 12 target tasks | 56.1 [43.6, 69.4] | 51.6 [39.8, 62.8] | 58.1 [49.5, 66.1] | 50.6 [38.6, 61.9] | 56.4 [49.8, 62.7] |

The within-release task-matched result does not transfer reliably across the two collection systems. Expanded B/S does not beat compact B/S in either transfer direction, and CTH-to-AIT remains near chance. This is the central limitation of the new ranking analysis.

## Scope

Same-task pairing controls task identity in the comparison, but CTH Human input and Agent tool-call records still use different interfaces, and AIT is a different event source. A high within-release result supports recovery of the released mode label for matched-task traces under these views; it does not show interface-invariant recognition, actor identity, or generalization to an unseen dataset. The stronger follow-up remains prospective matched Human/Agent telemetry with joint task, participant, and Agent-family holdouts.

Reproduce with `research/experiments/human_agent_bst_v3/paired_task_ranking/run.py`; feature/split protocol is in the sibling `PROTOCOL.md`. Per-trace fold predictions, per-task scores, selected regularization, input hashes, and aggregate metrics are stored beside this report. Figure source is `build_figure.py`; the generated paper figure is `research/paper/figures/ha-recognition-paired-ranking-v1.pdf`.
