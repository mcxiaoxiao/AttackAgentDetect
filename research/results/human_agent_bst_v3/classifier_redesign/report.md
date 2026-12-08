# CTH-to-AIT fingerprint classifier redesign

2026-11-26. Exploratory post-hoc development; both datasets and earlier transfer results had already been inspected. See [protocol](../../../experiments/human_agent_bst_v3/classifier_redesign/protocol.md), [implementation](../../../experiments/human_agent_bst_v3/classifier_redesign/run.py), and full [metrics](metrics.json).

## Result

The redesign adds trace-relative novelty, repetition, action-change, and multiscale shape features to the existing B/S representations. Five-fold CTH task-grouped validation selected the relative B/S feature block with class-balanced logistic regression (C=0.1), achieving 82.0% source task-macro BA on 25 eligible CTH validation tasks. On the frozen 109-run AIT cohort, task-macro BA was 53.4% (task bootstrap 95% CI 47.2–61.0), pooled BA 52.6%, and AUROC 0.492. The confusion matrix was 7/61 Human correctly classified as Human and 45/48 Agent correctly identified; Human FPR was 88.5% and Agent FNR was 6.3%.

This redesign is not a replacement for the source-selected B/S-plus-action-category model, which scores 59.9% on the same target cohort. The latter remains the Table 3 CTH→AIT estimate because that classifier was selected from the established feature/model grid using only grouped CTH validation. Neither result is independent confirmation, and the 59.9% estimate remains below the 66.0% direct B/S-summary control.

## Interpretation

The large gap between grouped CTH validation (82.0%) and AIT transfer (53.4%), together with near-chance pooled AUROC, shows that within-CTH task discrimination does not carry over reliably to AIT for this representation. No target labels, thresholds, cohort changes, or target-derived statistics were used to select the redesign; the AIT labels enter only in its final scoring step. Earlier transfer work had already inspected this target, so this result is exploratory and must not be used to revise the candidate set.
