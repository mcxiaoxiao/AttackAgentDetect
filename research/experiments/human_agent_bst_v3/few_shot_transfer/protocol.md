# Few-shot cross-dataset H/A adaptation

**Status:** exploratory, post-hoc sensitivity. Existing CTH/AIT source-transfer results and feature arms were inspected before this analysis; it is not a confirmatory test.

## Question

Can a small labeled support set from a new collection system adapt the source-selected B/S fingerprint to that system, while preserving the task-disjoint evaluation? This is a few-shot adaptation question, not zero-shot generalization.

## Protocol

- Use the same 206 CTH traces from 54 role-matched tasks and 109 AIT runs from 12 role-matched tasks as in the pooled experiment. Keep shell initialization events and the original event views.
- In each direction, select the fingerprint arm and classifier from the source-only choices already frozen in `research/results/human_agent_bst_v3/pooled/results.json`. Do not select features, hyperparameters, or thresholds on target labels.
- For each target support size, sample whole target tasks for adaptation and evaluate on all remaining target tasks. No task appears in both support and evaluation within a split. At K=0, evaluate the source-only classifier on the complete target set.
- Evaluate the source-selected repertoire-aware arm and the source-selected compact B/S control. The repertoire-aware arm uses the fixed command profile within B; the CTH-to-AIT source selection also includes generic action-family summaries. This remains source-sensitive, so a gain here is not by itself evidence of source-independent behavior.
- Include a threshold-only calibration control for the source-selected repertoire-aware classifier. Fit the model on source data only, choose a threshold from the labeled support tasks by task-macro BA over score midpoints, then apply it to the disjoint target tasks. Ties choose the threshold nearest 0.5. The refit arms keep the threshold at 0.5.
- For K>0, refit the already selected classifier on source traces plus the labeled support tasks. Give the source and target domains equal total sample weight, and balance Human/Agent within each domain. Keep the refit decision threshold at 0.5.
- Repeat nonzero support splits 100 times. Report the mean task-macro balanced accuracy and the 10th–90th percentile of split-level scores. These percentiles describe split sensitivity, not confidence intervals; repeated splits overlap and are not independent.

## Support sizes and interpretation

- AIT→CTH: K ∈ {0, 1, 2, 4, 8} target tasks.
- CTH→AIT: K ∈ {0, 1, 2, 3} target tasks. Twelve AIT tasks do not support a larger holdout without leaving too few evaluation tasks.

Any increase over K=0 supports only adaptation with labeled target tasks. It does not replace the planned frozen matched-telemetry study or establish zero-shot transfer. Report every K and both feature arms, including negative or non-monotonic results.
