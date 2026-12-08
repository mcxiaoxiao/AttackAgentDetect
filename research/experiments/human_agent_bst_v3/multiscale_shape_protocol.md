# Multi-scale B/S/T shape readout

**Status:** exploratory development after CTH, AIT, and prior feature/transfer results have been inspected. This is not independent confirmation.

## Cohorts and event policy

Reuse the frozen v3 cohorts and adapters: 206 CTH CTF/security traces (73 Human, 133 Agent; 54 both-role tasks) and 109 AIT troubleshooting runs (61 Human, 48 Agent; 12 both-role tasks). Keep the existing event views, including shell initialization, and cap traces at 128 events. CTH unknown command heads must be restored and source-checked as in `pooled/run.py`. Do not use task, label, dataset, collector, participant, model, path, or session metadata as predictors.

## Feature candidates

* **Compact B/S:** existing 8-event-window means, standard deviations, and normalized-position slopes.
* **Multi-scale shape B/S:** compute B and S matrices at window sizes 4, 8, and 16 (minimum 2 events per retained window). For every feature column and scale, concatenate mean, standard deviation, slope, median, IQR, last-minus-first, median absolute adjacent change, SD of adjacent changes, and positive/negative adjacent-change fractions. Undefined values remain missing.
* **Compact repertoire B:** compact B/S plus the fixed 279-slot command-presence profile integrated in B.
* **Compact expanded B:** compact B/S plus that profile and the seven generic action-family frequencies/transitions used in the earlier nested run. Explicit Agent API/tool categories and unknowns are excluded from this auxiliary summary, but stay in the core trace.
* **Expanded multi-scale B:** multi-scale shape B/S plus the same fixed presence and generic action-family features, all treated as part of B. These arms make the old expanded fingerprint and new temporal shape directly comparable.
* **AIT timing readout:** compare compact B/S/T, multi-scale shape B/S/T, compact repertoire B/S/T, compact expanded B/S/T, and expanded multi-scale B/S/T. T1--T6 use the same window scales; T7--T8 remain unavailable. No synthetic CTH timing is added.

No explicit tool/API-name feature or task/actor/collector field is added outside the fixed B presence profile. Window and trace length are not independent classifier inputs.

## Selection and evaluation

Use class-balanced logistic regression (C in {0.1, 1}) and ExtraTrees (300 trees, depth in {3, 5}, minimum leaf size 3). Imputation, scaling, and model fitting occur only inside training folds; fixed binary B-presence slots remain unscaled. Thresholds stay at 0.5.

Report every fixed feature arm under nested 5-fold task holdout and 3-fold source holdout; select classifier settings separately inside each arm. Group by dataset-qualified task for CTH and by Human participant / Agent model family for AIT; CTH has no confirmed Human participant ID and is grouped by task. Inner folds mirror the outer grouping using only outer-training records. Report task-macro BA, AUROC, Human FPR, Agent FNR, and task-bootstrap intervals separately for CTH and AIT. Also report an AIT-only task-held-out T sensitivity.

For strict AIT-to-CTH and CTH-to-AIT transfer, select model settings for each fixed arm using source-only grouped folds, fit on all source records, and score each arm on the target once at 0.5. Since both corpora and earlier transfer results have already informed development, these remain exploratory. No target score may be used to revise this feature set.

## Interpretation

These experiments can determine whether multi-scale B/S shape helps the existing released-label classification tasks and whether the fixed command-presence B profile adds to it. They cannot establish source-independent actor recognition or remove collection-interface confounding. A successful external claim still requires the planned matched Human/Agent collection with one collector and frozen joint task/participant/model-family holdouts.
