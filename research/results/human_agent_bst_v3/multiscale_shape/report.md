# Multi-scale B/S/T shape experiment — results

**Status:** exploratory development; CTH, AIT, and prior transfer results were inspected before this protocol. Not independent confirmation.

Cohorts: CTH 206 traces (73 Human/133 Agent; 54 both-role tasks); AIT 109 runs (61/48; 12 tasks). Threshold 0.5. Models and preprocessing were selected/fitted within grouped folds. CTH uses B/S; AIT uses B/S and, in the timed sensitivity, B/S/T. Shell initialization events are retained. The fixed command-presence vector is integrated into B in the repertoire arms; it is not a separate predictor outside B.

## Pooled training, task-held-out estimates

Each outer model is trained on the combined CTH+AIT training partitions and evaluated on held-out tasks from both releases; the table reports metrics separately by release. Cells are task-macro balanced accuracy in percent (task-bootstrap 95% CI), followed by AUROC.

| Fixed feature arm | CTH task holdout | AIT task holdout | AIT timed task holdout |
|---|---:|---:|---:|
| Compact B/S | 73.3 (66.0–80.1); AUROC 0.805 | 59.1 (51.0–68.8); AUROC 0.628 | 83.4 (76.7–90.3); AUROC 0.847 |
| Multi-scale shape B/S | 74.5 (68.5–80.4); AUROC 0.826 | 57.7 (50.2–67.4); AUROC 0.586 | 76.1 (65.8–86.5); AUROC 0.818 |
| Compact B + command presence | 90.1 (85.5–94.3); AUROC 0.941 | 89.8 (83.6–95.1); AUROC 0.968 | 91.0 (87.2–94.8); AUROC 0.967 |
| Compact B + command presence + generic actions | 90.1 (85.5–94.3); AUROC 0.940 | 87.0 (79.4–93.8); AUROC 0.971 | 89.6 (85.4–93.8); AUROC 0.970 |
| Multi-scale B + command presence + generic actions | 86.3 (80.7–91.4); AUROC 0.952 | 81.3 (72.0–90.3); AUROC 0.904 | 85.5 (75.8–94.1); AUROC 0.895 |

## Source-group holdout sensitivity

| Fixed feature arm | CTH task-grouped (3 folds) | AIT participant/model-family grouped |
|---|---:|---:|
| Compact B/S | 70.7 (63.6–77.5); AUROC 0.785 | 47.2 (35.4–59.0); AUROC 0.473 |
| Multi-scale shape B/S | 75.5 (68.5–81.9); AUROC 0.820 | 39.9 (33.5–47.2); AUROC 0.336 |
| Compact B + command presence | 89.0 (84.3–93.5); AUROC 0.928 | 82.2 (75.6–88.5); AUROC 0.942 |
| Compact B + command presence + generic actions | 88.0 (82.6–92.9); AUROC 0.903 | 86.1 (78.1–93.1); AUROC 0.892 |
| Multi-scale B + command presence + generic actions | 83.6 (77.8–89.2); AUROC 0.927 | 67.6 (56.6–77.4); AUROC 0.784 |

## Strict cross-dataset transfer

Each arm selected settings on source-only grouped folds, fit on all source records, then evaluated once on the other dataset at threshold 0.5. For CTH, no validated Human source ID is available, so source-mode folds are grouped by task and do not constitute source-held-out Human evaluation.

| Fixed feature arm | AIT → CTH BA (95% task CI) | CTH → AIT BA (95% task CI) |
|---|---:|---:|
| Compact B/S | 44.8 (38.9–50.3) | 56.5 (48.8–63.3) |
| Multi-scale shape B/S | 54.8 (50.2–59.6) | 52.2 (44.4–60.9) |
| Compact B + command presence | 62.5 (58.2–67.1) | 59.1 (49.0–68.9) |
| Compact B + command presence + generic actions | 57.4 (53.9–61.0) | 58.8 (44.4–71.9) |
| Multi-scale B + command presence + generic actions | 54.0 (50.6–57.4) | 58.2 (48.5–67.6) |

## Readout

- Adding multi-scale shape statistics alone did not improve AIT: task-held-out B/S fell from 59.1% to 57.7%; AIT participant/model-family holdout fell from 47.2% to 39.9%. CTH is grouped by task because comparable Human source IDs are unavailable; its 3-fold task-group estimate rose from 70.7% to 75.5%, while task-held-out gains were small (73.3% to 74.5%).
- The fixed command-presence component inside B yielded strong within-release task-held-out results (90.1% CTH; 89.8% AIT) and AIT participant/model-family holdout of 82.2%. Adding generic action-family summaries or multi-scale shape did not consistently improve these results.
- AIT timed task holdout reached 91.0% with compact B/S/T plus command presence; the expanded multi-scale timed arm reached 85.5%.
- Strict transfer remained limited: the command-presence arm reached 62.5% AIT→CTH and 59.1% CTH→AIT. The within-release gains therefore do not show source-independent recognition.
- Interpretation remains limited by the CTH/AIT collection-view mismatch and prior inspection of both datasets. A matched Human/Agent collection with one instrumentation pipeline and locked task and actor/model-family holdouts remains necessary.

Machine-readable metrics and out-of-fold predictions are in this directory. The run script and protocol are `research/experiments/human_agent_bst_v3/multiscale_shape.py` and `multiscale_shape_protocol.md`.
