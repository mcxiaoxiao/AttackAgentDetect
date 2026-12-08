# Mixed-role same-mode exploratory experiment

The primary target is the `mode` label: positive iff task and recorded mode both match. Thus every HA pair, including a same-task cross-mode pair, is negative in training, inner-fold calibration, and outer evaluation. The `task` label is retained as a separately named historical comparator; its scores and thresholds must not be mixed into current same-mode tables. Current TeX tables use only `mode` rows. The original full feature-arm sweep used XGBoost for AIT; the 2026-11-27 follow-up adds RBF-SVM and decision-tree results for the E versus full B/S/T comparison. The XGBoost table is built by `build_table.py`; the complete CTH learner comparison and AIT XGBoost feature-arm table are built by `build_all_learner_table.py`.

CTH and AIT use existing task-held-out three-fold assignments. One hundred seeded allocations per query select four candidate types, then construct an additional no-match gallery when a second same-mode different-task candidate is available. Each matched gallery contains one same-task/same-mode positive, one same-task/cross-mode negative, one different-task/same-mode negative, and one different-task/cross-mode negative. Every arm scores identical candidates.

E contains command and action-bigram TF-IDF cosine. B/S/T concatenate absolute differences between training-fitted standardized window summaries and category vectors. B also includes fixed-tool presence Jaccard. W substitutes B without that Jaccard. C adds trace-length difference, mean length, and Jaccard to E. T is measured only for AIT. Windows use eight events, minimum two for CTH and four for AIT, with 128-event cap. The CTH three learners are fixed-depth-3 XGBoost and tree and C=1 RBF-SVM. The original AIT feature-arm sweep uses XGBoost, followed by the three-learner matched E/full B/S/T comparison below. Train pairs exhaustively cover the outer-training tasks and use equal label and observed HH/HA/AA-cell mass.

Each arm uses inner task-fold scores for a threshold maximizing recall at FMR <= 10%. A missing block falls back to E for the pair decision, and any missing block causes whole-gallery E fallback for ranking. Thresholds and decisions are retained per prediction. The no-match gallery replaces the same-mode positive and is evaluated for the mode target.

`analyze.py` reports task-macro paired differences and percentile intervals from 10,000 task bootstrap draws. Candidate tasks recur across query groups, so these intervals do not capture all dependence. These cohorts and feature designs have already been explored; this is a retrospective evaluation, rather than independent confirmation. CTH role and collection interface covary. AIT is troubleshooting data. Same-task labels are task proxies.

## AIT algorithm follow-up

The AIT follow-up reuses the released 12-task/109-run cohort, existing task folds, gallery seed, 100 candidate draws, pair construction, and training-side threshold rule. It evaluates only the same-mode target and compares E with the full E+B/S/T arm for depth-3 XGBoost, the depth-3 decision tree, and C=1 RBF-SVM. This focused follow-up adds algorithms without changing the original frozen all-arm predictions. Results are summarized by task, with paired 95% intervals bootstrapped over the 12 task groups.

From the repository root, reproduce its predictions and summary with:

~~~bash
export DYLD_LIBRARY_PATH="$PWD/.venv/lib"
./.venv/bin/python research/experiments/same_mode_bst/run.py \
  --dataset ait \
  --out research/results/same_mode_bst_algorithm_comparison_20261127 \
  --repetitions 100 --compare-learners --algorithm-comparison-only
./.venv/bin/python research/experiments/same_mode_bst/summarize_algorithm_comparison.py
~~~

## Nested-selection and threshold checks

`fold_selected.py` selects among E and available B/S/T blocks using inner task-held-out gallery Hit@1. It also emits a separate guarded-threshold arm: the cutoff is selected from inner out-of-fold predictions to keep pair FMR at or below 10% and no-match-gallery acceptance no higher than E on the same inner galleries, while minimizing inner FSR. The cutoff changes link decisions, not candidate ranking. A fold with no feasible cutoff records an infinite threshold. `grouped_regularized.py` is a compact logistic distance diagnostic selected on the same inner galleries. See `fold_selected_protocol.md` and `grouped_regularized_protocol.md` for the complete protocols.

From the repository root, these commands rerun the 100-draw batches and rebuild their summaries and paper tables. They overwrite files in the named result directories.

```bash
PYTHON=./.venv/bin/python
export DYLD_LIBRARY_PATH="$PWD/.venv/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"

for DATASET in cth ait; do
  "$PYTHON" research/experiments/same_mode_bst/run.py \
    --dataset "$DATASET" --out research/results/same_mode_bst --repetitions 100
  "$PYTHON" research/experiments/same_mode_bst/fold_selected.py \
    --dataset "$DATASET" --out research/results/same_mode_bst_fold_selected --repetitions 100
  "$PYTHON" research/experiments/same_mode_bst/grouped_regularized.py \
    --dataset "$DATASET" --out research/results/same_mode_bst_grouped --repetitions 100
  "$PYTHON" research/experiments/same_mode_bst/fold_selected.py \
    --dataset "$DATASET" --out research/results/same_mode_bst_guarded --repetitions 100
done

for DATASET in cth ait; do
  "$PYTHON" research/experiments/same_mode_bst/analyze.py \
    --input "research/results/same_mode_bst/${DATASET}_predictions.csv.gz" \
    --output "research/results/same_mode_bst/${DATASET}_metrics.json"
  "$PYTHON" research/experiments/same_mode_bst/analyze.py \
    --input "research/results/same_mode_bst_fold_selected/${DATASET}_predictions.csv.gz" \
    --output "research/results/same_mode_bst_fold_selected/${DATASET}_metrics.json"
  "$PYTHON" research/experiments/same_mode_bst/analyze.py \
    --input "research/results/same_mode_bst_grouped/${DATASET}_predictions.csv.gz" \
    --output "research/results/same_mode_bst_grouped/${DATASET}_metrics.json"
  "$PYTHON" research/experiments/same_mode_bst/analyze.py \
    --input "research/results/same_mode_bst_guarded/${DATASET}_predictions.csv.gz" \
    --output "research/results/same_mode_bst_guarded/${DATASET}_metrics.json"
done

"$PYTHON" research/experiments/same_mode_bst/summarize_guarded.py
"$PYTHON" research/experiments/same_mode_bst/verify_guarded.py
"$PYTHON" research/experiments/same_mode_bst/audit_duplicates.py
"$PYTHON" research/experiments/same_mode_bst/build_table.py
"$PYTHON" research/experiments/same_mode_bst/build_selected_table.py
"$PYTHON" research/experiments/association_fingerprint_v3/plot_exact_mixture.py
"$PYTHON" research/experiments/behavioral_fingerprint_v2/build_method_detail_figure.py
```

The task folds, seed, and frozen cohorts are defined in the runners. Do not interpret the repeated gallery draws as independent test samples; report task-level summaries and retain the paired interval details in the supplementary results.

Figure 1 uses the stable three-stage `fingerprint-v3-overview.png` from the earlier manuscript. Figure 2 is the single CTH mixture plot, with task-cluster intervals and shared colors/markers generated by `association_fingerprint_v3/plot_exact_mixture.py`; the duplicate appendix copy was removed. Figure 3 expands the primary pairwise path: its visual artwork is `fingerprint-method-detail-artwork-v1.png`, with exact labels composed by `behavioral_fingerprint_v2/build_method_detail_figure.py`. The newer architecture redraw and task-pair artwork remain archived but are not used in the Introduction.
