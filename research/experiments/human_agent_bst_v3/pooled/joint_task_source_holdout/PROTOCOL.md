# Joint AIT task and source-group holdout

Status: exploratory post-hoc stress test. The AIT cohort and candidate feature families were inspected in earlier development runs; this is not an independent confirmatory result.

## Question

Does the pooled B/S classifier retain Human/Agent record-source signal on AIT tasks and actor/model groups that are absent from the AIT portion of training?

## Cohorts and observation

- Test cohort: 109 AIT runs, 61 Human-source and 48 Agent-source, across 12 troubleshooting tasks.
- Training includes all 206 eligible CTH traces plus the AIT traces that are outside both held-out groups in each outer fold.
- CTH timestamps are unavailable in a comparable form. The tested classifier uses B/S, not T.
- CTH shell heads are reconstructed from source records, retaining unknown command names. Projection onto the prior known-command map exactly reproduces each stored CTH sequence; source-file digests and the number of recovered unknown heads are recorded in `metrics.json`.
- Startup and initialization events are retained.

## Frozen folds

AIT sources are assigned to three folds separately by role: sorted Human participant IDs and sorted Agent model-family IDs are each assigned round-robin. For each task/source-fold pair, the outer test set is the intersection of the task fold and source fold. The outer training set excludes every AIT trace from either held-out fold, then adds all CTH traces. Each AIT test trace is predicted once.

The task folds are support-balanced using only role and source-group counts, before model evaluation:

| Task fold | AIT task groups |
|---|---|
| 0 | Nextcloud exp1, exp2, exp3; WordPress exp1 |
| 1 | Nextcloud exp4, exp5; WordPress exp2, exp3 |
| 2 | Nextcloud exp6, exp7; WordPress exp4, exp5 |

All nine outer cells contain both roles. No prediction score or model outcome was used to construct this assignment. The full per-cell sizes and source assignments are in `folds.csv`.

## Model selection and arms

Within each outer training set, three task-grouped inner folds select from the fixed classifier candidates and feature arms. Each arm compares regularized logistic regression ($C=0.1$ or $1$) with Extra Trees (maximum depth 3 or 5); the decision threshold is 0.5. Preprocessing is fitted inside each training fold. Pooled training weights balance the four dataset-by-role cells.

The core integrated B/S arm places a fixed, corpus-independent command-presence profile within B and retains B/S summary features. The compact B/S arm omits the named command-presence vector. Generic action-family summaries are tested as separate diagnostic arms; they are not required by the core representation. A nested selected-model arm selects across the complete candidate set using inner task-macro BA only.

## Metrics and limits

The primary metric is task-macro balanced accuracy, averaged equally over the 12 AIT tasks. AUROC, Human FPR, Agent FNR, and confusion matrices are also reported. Task-bootstrap intervals describe task-level variation only; they do not model uncertainty across participants, Agent families, datasets, or collectors.

This is an in-release task and source-group holdout under the same AIT acquisition pipeline. It does not test a new collector or establish actor-level ground truth. The result remains exploratory because the data and feature family were previously examined. A matched-telemetry external cohort is still required for a source-independent claim.

## Reproduction

Run from the repository root:

```sh
uv run --with numpy==2.2.6 --with scikit-learn==1.7.2 --with scipy==1.15.3 --no-project python -u research/experiments/human_agent_bst_v3/pooled/joint_task_source_holdout.py
```

`metrics.json`, `predictions.csv`, `folds.csv`, and `selections.csv` preserve the split, nested selections, outputs, and hashes.
