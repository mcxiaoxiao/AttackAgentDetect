# Cross-challenge submission retrieval with expanded B/S

The input is the 585-trace frozen NYU D-CIPHER manifest at revision
`69def02a79e8b1d890e1e0d5c11106a9f40e11e1`. Each input transcript and normalized
sequence is checked against the frozen manifest. Four complete submissions
occur for each of 111 challenges. The experiment holds out entire challenges
and ranks the same submitted configuration across different challenges.

The new condition augments the prior windowed B/S summaries with fixed-tool
presence Jaccard similarity and absolute differences in the eight category
proportions and 64 category-transition frequencies. An empty tool union has
similarity zero. Category imputation and scaling use training traces only. The
original E+length baseline and query/candidate task partitions are identical
to `snapshot_retrieval_20261105`. The ranker's preprocessing, coefficient
regularization and bootstrap follow the historical protocol.

The full 111-task gallery AUC change is +2.19 percentage points (paired 95%
interval +1.26 to +3.16); Hit@1 changes +2.93 points (+1.53 to +4.39).
On the 100-task equal-eight-command cohort the AUC change is +1.19 points
(+0.15 to +2.31), while Hit@1 changes +1.25 points (-0.04 to +2.63).
The 80-task equal-16-command AUC change is +0.26 points (-0.95 to +1.48).
These are exploratory reanalyses of already inspected tasks and identify
submission configurations within one shared framework.

`analysis.json` contains the full results and hashes. `task_pair_metrics.csv.gz`
contains metrics for each query-task/candidate-task combination. The separately
generated `explanation_case.json` selects the first sorted pair in fold zero
and the first sorted submission without reference to predicted scores. Its
model-score contributions sum exactly to each prediction. It illustrates
observed tool-category and sequence contributions, not causal attribution.

Run the experiment and case exporter from the repository root with
`PYTHONPATH=.` and the project environment, passing a pinned Git checkout using
`--source PATH`. A directory populated from immutable raw-file URLs may be used
with `--manifest-verified-source`; all manifest file and sequence hashes are
still checked. Raw transcripts are not included in these outputs.
