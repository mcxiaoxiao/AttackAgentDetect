# Same-task Human/Agent ranking by B/S/T

**Date:** 2026-11-23. **Status:** post-hoc exploratory analysis. CTH, AIT, prior classifier results, and related feature families have already been inspected. This experiment cannot serve as independent confirmation.

## Question

Do B/S(/T) measurements rank Agent traces above Human traces when every test comparison is made within the same held-out task? This controls task identity by construction and avoids selecting a per-trace threshold. It does not control collection interface or label provenance, and it is not source-independent attribution.

## Cohorts and inputs

- CTH: all eligible Human and Agent CTF/security records in source-qualified task groups that contain both labels; retain the established CTH event view, including startup events. Recover command heads from the pinned raw members and verify the stored-vocabulary projection. Use B/S only because CTH has no validated comparable command-level timestamps.
- AIT: all eligible Human and Agent troubleshooting runs; retain the established login-attributable audit-event view. Keep the first 128 events and use event timing only for the T arm.
- Minimum two events; windows of 8 events. A task is eligible only when it has at least one trace from each class. No task, source, participant, model, collector, or label metadata enters the feature vectors.

## Predeclared feature arms

Use the frozen local B/S implementation and its fixed command repertoire profile, with the same trace-level feature extraction as the pooled classifier:

1. `compact_BS`: within-trace B/S summary statistics only.
2. `command_repertoire`: fixed command-presence profile only.
3. `BS_plus_repertoire`: compact B/S plus command presence.
4. `BS_plus_categories`: compact B/S plus generic action-family frequencies/transitions; omit the explicit Agent API/tool family.
5. `expanded_BS`: compact B/S, generic action-family features, and command presence.
6. AIT-only `compact_BST` and `expanded_BST`: the corresponding B/S arms plus measured launch-gap T features.

Command presence is treated as an expanded B component in the method ablation, while its single-block control is shown separately. No test-task labels or features are used to fit the representation or estimator.

## Pairwise training and evaluation

- Outer evaluation: five folds grouped by source-qualified task, separately within CTH and AIT. A task never appears in both train and test.
- Inner selection: three grouped task folds within each outer training set select only logistic regularization `C ∈ {0.1, 1, 10}` for each feature arm, using mean per-task pairwise ranking accuracy. Ties resolve to the smaller C.
- Fit median imputation and standardization on training traces only. For every training task, form all Agent-minus-Human feature differences and their sign reversals; weight each task equally and each within-task pair equally. Fit a no-intercept, class-balanced logistic ranker.
- At test time, compare every Agent trace with every Human trace from the same held-out task. A pair is correct when the fitted score of the Agent trace exceeds that of the Human trace; exact ties receive 0.5. Average comparisons within task, then average task scores. No class cutoff or per-trace threshold is used.
- Report task-cluster bootstrap 95% intervals (10,000 draws, seed 20261123), number of tasks and traces, per-task scores, selected C by outer fold, and paired task-bootstrap deltas from `compact_BS`.

## Secondary strict dataset-transfer ranking

For the five common B/S arms, repeat source-only grouped selection and train once on each complete source dataset, then evaluate ranking on every same-task Human/Agent pair in the other dataset. Select C from task-grouped source-only folds (three for AIT source, five for CTH source); do not use target features for normalization, adaptation, or target labels for model selection. The target labels are used only to define the Human/Agent pairs and score them. Omit T in both directions because it is not available in CTH. Report target task-macro pairwise accuracy and task-bootstrap intervals. This is still retrospective development because both target cohorts and the preceding transfer results have been repeatedly inspected.

## Interpretation limits

The pairwise endpoint removes additive task-level differences only under the ranking setup. Human and Agent telemetry remain collected through different interfaces in CTH, and AIT has a different event source. A strong result would support same-task mode ordering for these released records, not collection-invariant attribution. All cohorts have been repeatedly inspected; preserve every arm and interpret the result as exploratory. If expanded B/S/T does not improve on compact B/S, report that outcome without selecting another endpoint.
