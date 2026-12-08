# TraceML cross-modal H/A diagnostic

**Status:** exploratory external diagnostic, not an independent confirmatory test. The TraceML release, paired competitions, and class counts were inspected before this evaluation. The experiment was designed to test whether order-aware behavioral summaries transfer across held-out Kaggle competitions while controlling the obvious trajectory-length shortcut.

## Data and provenance

- Dataset: [TraceML](https://huggingface.co/datasets/jerryyan/TraceML), paired action split, CC-BY-4.0 dataset card.
- Primary paper: Yan et al., *TraceML: What Auto-Research Agents Miss in Long-Horizon ML Development*, arXiv:2608.26086, version 4 (2026-11-06).
- Downloaded file: `research/data/external/traceml-2026/action-paired.parquet`.
- HF revision pinned for reproducibility: `76f52023eb3778c7ee393eadd154a6f4de4b0fce`.
- SHA-256: `d23a471ab1dcfbda16836827a763f829c9de12071b32bfcc88f69d4411a8d2e4`.
- Rows with `edge_kind != version` are omitted because the prediction unit is a sequence of adjacent-version changes.
- A trajectory is one `key_id`, sorted by `v_new`. The endpoint is the release's `is_agent` source label.
- Four trajectories with at least one null `coarse_actions` value are excluded in full; this avoids using label-annotation missingness, which occurs only in Human records, as a predictor. Empty action lists are retained as observed empty annotations.

The paired release has seven competitions and two Agent scaffolds (11 Codex trajectories, 189 MLEvolve branches) alongside 430 Human trajectories. After the annotation-completeness exclusion, the experiment retains 626 trajectories (426 Human, 200 Agent). Several competition-by-role cells are small, and the Agent sequence-length distribution is much shorter than the Human distribution. These are structural limitations, not reasons to rebalance the reported test outcomes after evaluation.

## Primary split and endpoint

The unit is the trajectory. Outer evaluation is leave-one-competition-out (seven folds); no trajectory from the held-out competition enters model fitting. Every held-out competition contains both record-source labels after the annotation audit. The classifier is fixed logistic regression (`C=1`, class-balanced, standard scaling fit on training folds, threshold `0.5`). There is no hyperparameter, threshold, feature, or decision-rule selection on held-out labels.

The primary summary is the unweighted mean of balanced accuracy across the seven held-out competitions. We also retain each competition's metrics and class support, the mean competition-level AUROC, and class-specific error rates. We do not report a pooled cross-fold AUROC because scores come from seven independently fitted models. Given only seven outer groups and overlapping training sets, the results are descriptive and no competition-bootstrap confidence interval is claimed.

## Feature arms

The released ten-label action taxonomy is fixed before fitting. It contains `augmentation`, `data`, `ensemble`, `features`, `housekeeping`, `inference`, `infra`, `model`, `training`, and `validation`.

- **Length:** log number of version transitions; explicit shortcut control.
- **B composition:** action-tag presence and normalized action-tag frequencies across the trajectory; activity volume is ablated.
- **B:** B composition plus log version count, placing action mix and activity volume in the local-behavior block.
- **S:** normalized tag-to-tag transitions between immediately adjacent version rows, plus the late-minus-early action-profile shift and adjacent-profile overlap summaries.
- **B composition+S:** volume-ablated sequence control.
- **B/S:** concatenation of B and S; the full integrated fingerprint.

No model/scaffold, competition, track, user/group, ID, goal/diff prose, score, submission, or timestamp field is a predictor. TraceML timestamps are absent for Agent records, so T is not evaluated. The action tags are model-generated code-change annotations; they are not raw host-process events and must not be described as a direct replication of the host B/S/T fingerprint.

## Length-controlled sensitivity

The sensitivity retains trajectories with at least four version transitions and computes B/S from only their first four version transitions. Four transitions give every retained trajectory the same event budget and preserve both roles in all seven competition folds; the choice was made after inspecting release support, so this sensitivity is exploratory. It tests whether a B/S effect survives a fixed event budget, not whether a four-step classifier is a practical deployment model.

## Agent-scaffold holdout sensitivity

The public release contains only two Agent scaffolds and has no Human participant identifiers. We therefore run a separate conditional scaffold sensitivity: hold out all Agent trajectories from one scaffold, train on the other scaffold plus 80% of Human trajectories, and test on the held-out Agent trajectories plus a deterministic 20% key-hash Human subset from competitions where the held-out scaffold appears. The classifier and threshold are unchanged. Competitions overlap by design in this sensitivity, so it does not estimate joint task/scaffold transfer. The 11/189 Agent counts are highly imbalanced; per-scaffold results are descriptive and the smaller group has very limited precision. `group` is used only to define this split, never as a feature.

## Interpretation boundary

This dataset is useful as a cross-modal test of local action profiles and sequence organization under held-out tasks. Its records come from Kaggle ML-development workflows, with a different event ontology and release-specific role labels. Agent scaffold, human/agent collection path, trajectory length, and missing Agent timing remain potential confounds. A positive outcome would support only transfer of annotated action-trajectory patterns across these competitions; it would not establish interface-invariant or actor-intrinsic Human/Agent identification for shell/process telemetry. A negative result would be evidence against that broad claim, not a reason to omit the diagnostic.

## Reproduction

```sh
HTTPS_PROXY=http://127.0.0.1:7890 HTTP_PROXY=http://127.0.0.1:7890 \
  uv run --python 3.13 --with numpy==2.2.6 --with pandas==2.2.3 \
  --with pyarrow==22.0.0 --with scikit-learn==1.7.2 \
  --with matplotlib==3.10.8 --no-project python \
  research/experiments/human_agent_bst_v3/traceml_external/run.py
```

The run writes `metrics.json`, `competition_metrics.csv`, `oof_predictions.csv`, a report, and vector/raster figures to `research/results/human_agent_bst_v3/traceml_external/`.
