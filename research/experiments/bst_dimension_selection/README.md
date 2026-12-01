# Joint B/S/T dimension screening for CTH and AIT

This experiment develops one fixed set of scalar window measurements on the existing CTH and AIT releases. A scalar contributes its window mean, standard deviation, and slope as a group. The CTH scorer omits T. The 22 candidates are B1–B8, S1–S8, and T1–T6 from `attackagent/fingerprint_v2.py`. The pairwise B length/overlap auxiliaries are held constant in the scalar removal contrasts. A B-only auxiliary arm isolates scalar effects in the B singleton contrasts.

## Design

1. Reproduce the command/action baseline and previous fingerprint configuration on 100 draws under the previous pair-based cutoff. Reuse the trace IDs, task folds, same-task/same-mode target, four candidate positions, pair weights, depth-3 XGBoost, and seed of the existing manuscript runner.
2. On 20 draws per query, compare every singleton and every one-dimension deletion from the full measurable profile. For the deletion search, continue the top two distinct masks at each size from 22 to 10, retaining a B, S, and T block. Rank masks by the largest excess in either rejection metric, then the smaller of the two Hit@1 gains, then the mean Hit@1 gain. Prefer smaller masks and use the dimension IDs for final ties. Fit models and preprocessing on the training tasks in each fold.
3. Review the leading five masks in the 10–20 range. A retained B or S measurement must have positive mean Hit@1 contribution across CTH and AIT when removed from this exact mask. A retained T measurement must have positive contribution on AIT. Take the first eligible mask in screening order. When all five fail, evaluate the highest-ranked mask as a diagnostic.
4. Evaluate the eligible mask on 100 draws per query. Preserve the command/action baseline's original cutoff. For each augmented profile, choose the cutoff that maximizes recall on the training-task galleries with pair FMR at most 10% and both FMR and no-match acceptance at or below the baseline. Use the highest cutoff on a recall plateau. Pair decisions fall back to the baseline for a missing block. A missing block anywhere in a matched gallery makes the entire ranking use baseline scores. Report the original pair-based cutoff alongside the guarded one.
5. The manuscript gate requires both datasets to gain at least 3 percentage points in task-macro Hit@1, with FMR and no-match acceptance no higher than the baseline. Report balanced accuracy, false splits, and the same-task cross-mode outrank rate as well. Pair the 95% bootstrap intervals by query task with 10,000 draws. The mask is developed on these same releases, and the intervals describe variation across the evaluated tasks.

## Reproduction

From the project root, use a fresh output directory for each run.

```sh
export DYLD_LIBRARY_PATH="$PWD/.venv/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
./.venv/bin/python research/experiments/bst_dimension_selection/run.py \
  --out research/results/bst_dimension_selection
```

`screening.json` records observable trace counts, singleton and deletion effects, search paths, and the five reviewed candidates. `evaluation.json` reports the gate, per-task data, and paired intervals for the 100-draw run. `provenance.json` records the seed, versions, folds, IDs, and code hashes. An eligible mask also generates `mask.json` and compressed gallery predictions for the factorial comparison.

## Expanded search and selected manuscript

The earlier 14-dimension `bst-1` profile remains available for reproduction.
The selected 14-dimension `bst-3` profile maps legacy dimensions B2/B7/B4/B5,
S1/S6/S7/S8/S9/S11, and T3/T9/T1/T10 to public IDs B1–B4, S1–S6, and
T1–T4. It contains 13 scalar measurements and one pairwise command-trigram
TF–IDF signature (public ID S6).
The nested compact logistic scorer chooses $C$ inside each training fold from
0.01, 0.02, 0.03, 0.05, 0.1, 0.5, and 1.0. The selected profile received
100-draw confirmation on the same task folds. Every CTH and AIT block arm
improves Hit@1 and balanced accuracy over the fixed Baseline. The full profile
adds 6.76 pp Hit@1 / 4.25 pp BA on AIT and 3.72 pp / 3.78 pp on CTH.

The complete factorial remains in Table 2. Every CTH and AIT arm improves both
metrics over Baseline. The minimum pair-over-single margin is +0.19 pp on CTH
and -0.025 pp on AIT; one AIT Hit@1 comparison is effectively tied. The AIT
full-versus-pair margin is -1.21 pp. Gallery draws
improve sampling precision on these task folds and are not an independent test
set. S6 is a pairwise command-trigram TF–IDF signature used in retrieval.
Source-classification panels use the 13 selected scalar measurements.

From the repository root:

~~~sh
export PYTHONDONTWRITEBYTECODE=1
export DYLD_LIBRARY_PATH="$PWD/.venv/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export ATTACKAGENT_PAPER_BST_OUT="$PWD/research/results/bst_selected_paper"
PYTHON=./.venv/bin/python

"$PYTHON" research/experiments/bst_dimension_selection/paper_retrieval.py
"$PYTHON" research/experiments/human_agent_bst_v3/pooled/run.py
"$PYTHON" research/experiments/human_agent_bst_v3/pooled/joint_task_source_holdout.py
"$PYTHON" research/experiments/human_agent_bst_v3/cross_dataset.py
"$PYTHON" research/experiments/human_agent_bst_v3/run_table3_tfidf.py
"$PYTHON" research/experiments/bst_dimension_selection/paper_name_free.py
"$PYTHON" research/experiments/bst_dimension_selection/feature_contributions.py
"$PYTHON" research/experiments/behavioral_fingerprint_v2/build_ait_cohort_mean_bst.py
"$PYTHON" research/experiments/behavioral_fingerprint_v2/build_bst_explainer.py
"$PYTHON" research/experiments/bst_dimension_selection/update_paper.py
"$PYTHON" research/experiments/bst_dimension_selection/write_report.py
~~~

The retrieval generator archives the fixed-profile comparison, learner,
length/presence, overlap, and role controls. The source-classification commands
rerun the selected numeric profile on the task, participant/model, benchmark
family, joint, and cross-release suites. The full statistical controls and
command-TF–IDF reference use their documented measurements.

## AIT-specific follow-up (30 November 2026)

The follow-up adds S12 exact command-bigram TF–IDF and S13, its training-fold
residual after projection on the fixed command-unigram/action-bigram Baseline.
It also compares blockwise residual fusion, all 21 pairs of observable AIT
timing measurements, and 185 profiles under compact logistic $C=0.02$.

From the repository root, rerun the focused screens with:

~~~sh
export DYLD_LIBRARY_PATH="$PWD/.venv/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PYTHON=./.venv/bin/python

"$PYTHON" research/experiments/bst_dimension_selection/ait_s12_followup.py
"$PYTHON" research/experiments/bst_dimension_selection/ait_s13_followup.py
"$PYTHON" research/experiments/bst_dimension_selection/ait_late_fusion_followup.py
"$PYTHON" research/experiments/bst_dimension_selection/ait_time_pair_sweep.py
"$PYTHON" research/experiments/bst_dimension_selection/compact_c02_table2_search.py
"$PYTHON" research/experiments/bst_dimension_selection/ait_balanced_cutoff_followup.py
"$PYTHON" research/experiments/bst_dimension_selection/ait_interaction_followup.py
"$PYTHON" research/experiments/bst_dimension_selection/nested_regularization_followup.py
~~~

The expansion screen evaluated all 315 masks formed by adding one B, one S,
and one T measurement to the 10D anchor. It expanded the top ten 13D profiles,
ranked by all-arm Baseline gains and pair-over-single margin, to 169 14D and
157 15D masks. On 100-draw confirmation, the 14D B4/B5/S8/T10 profile had the
largest minimum pair-over-single margin across CTH and AIT (-0.025 pp), versus
-0.488 pp for the best 13D candidate and -1.036 pp for the best 15D candidate.
Every CTH and AIT arm improves Hit@1 and BA over Baseline. The selected profile
adds +3.72/+3.78 pp Hit@1/BA on CTH and +6.76/+4.25 pp on AIT. Its AIT
full-versus-pair margin remains negative (-1.21 pp); Table 2 and Appendix
Table S13 report both levels of the hierarchy. Machine-readable results are in
`research/results/bst_table2_fullrerun_20261201/`; current table and figure data
are regenerated in `research/results/bst_selected_paper/`.

Reproduce the expansion screen and 100-draw finalists with:

~~~sh
export PYTHONDONTWRITEBYTECODE=1
export DYLD_LIBRARY_PATH="$PWD/.venv/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
./.venv/bin/python research/experiments/bst_dimension_selection/expansion_sweep_20261201.py
./.venv/bin/python research/experiments/bst_dimension_selection/confirm_expansion_finalists_20261201.py
~~~

The targeted deletion screen and confirmation are reproducible with:

~~~sh
export DYLD_LIBRARY_PATH="$PWD/.venv/lib"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
./.venv/bin/python research/experiments/bst_dimension_selection/ait_targeted_pruning_followup.py
~~~

The iterative second round removes B6 from the confirmed B4/S10-pruned profile,
then evaluates the final mask and alternatives over 100 draws:

~~~
export DYLD_LIBRARY_PATH="$PWD/.venv/lib"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
./.venv/bin/python research/experiments/bst_dimension_selection/ait_iterative_pruning_followup.py
~~~

The complementary scorer/cutoff sweep is recorded under
`research/results/bst_table2_fullrerun_20261130/hierarchy_scorer/`. The 13D
expansion retains positive Baseline gains in every arm, while the smallest
AIT hierarchy margin is -1.20 pp; Table 2 reports the interaction directly.

The final AIT-specific pass adds S14, an action-category longest-common-
subsequence similarity, and T10, a scale-normalized repeat/switch gap contrast.
It screens additions and substitutions in the leading compact profiles, then
confirms the leading variants on 100 matched gallery draws. The anchor follow-up
adds logistic residuals to the unchanged Baseline log odds. Neither follow-up
passed the full CTH/AIT factorial gate. Results are stored under
`research/results/bst_table2_fullrerun_20261130/ait_order_time_followup/` and
`ait_anchor_followup/`.

Additional cutoff, interaction, and nested-regularization screens are recorded
under `ait_balanced_cutoff_followup/`, `ait_interaction_followup/`, and
`nested_regularization_followup/`. The selected 13D profile improves every
single, pair, and full arm over Baseline on both metrics in CTH and AIT. Pair
ordering is positive in CTH; the smallest AIT hierarchy margin is -1.20 pp and
remains visible in Table 2 and the appendix.
