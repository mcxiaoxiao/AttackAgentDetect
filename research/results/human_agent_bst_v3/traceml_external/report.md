# TraceML external H/A check

**Status:** exploratory, post hoc, and cross-modal. This is not a host-process B/S/T replication or independent confirmation: the public dataset and its seven paired competitions were inspected before evaluation.

## Data and protocol

The paired action release contains 630 trajectories before annotation filtering. We excluded 4 trajectories with at least one missing coarse action annotation ({'0': 4}); the eligible set has 626 trajectories (426 Human, 200 Agent) across 7 competitions.

The prediction unit is a trajectory (`key_id`). The outer split leaves one entire competition out at a time. Every competition contains both labels after the annotation audit. A fixed logistic regression (C=1, class-balanced, 0.5 cutoff) is fit on the other competitions; no target labels tune the model or threshold. We report the mean of the seven competition-level balanced accuracies and the full per-competition range. The split count is only seven, so this is a descriptive transfer check.

B combines presence and normalized frequency of the ten released coarse action tags with log version count (activity volume); B_composition ablates volume. S uses adjacent-version tag transitions and first/second-half action-profile shift. B/S is the full integrated fingerprint; B_composition+S is its volume-ablated control. A length-only arm is the shortcut control. Source, scaffold, competition, track, group, model, IDs, prose summaries, goals, and outcome/score fields are not predictors. TraceML has no Agent-side timestamps, so T is unavailable and excluded.

The fixed-prefix sensitivity uses the first 4 version transitions and includes only trajectories with at least that many versions. It asks whether performance remains when trajectories contribute equal numbers of version steps. Prefix coverage by competition and role: `{"amex-default-prediction": {"human": 45, "agent": 1}, "commonlitreadabilityprize": {"human": 101, "agent": 7}, "equity-post-hct-survival-predictions": {"human": 98, "agent": 5}, "google-quest-challenge": {"human": 37, "agent": 71}, "hms-harmful-brain-activity-classification": {"human": 58, "agent": 1}, "learning-agency-lab-automated-essay-scoring-2": {"human": 60, "agent": 30}, "ranzcr-clip-catheter-line-classification": {"human": 26, "agent": 5}}`.

The coarse action tags are released annotations of code changes, not raw host-process events. Human traces have timestamps while Agent traces do not, and full-trajectory lengths differ substantially. The external result therefore tests whether a B/S-like action representation transfers across competitions in this different modality; it cannot establish host-level actor attribution.

## Results

| Range | Arm | Competition-macro BA (min–max) | Competition-macro AUROC | Macro Human FPR | Macro Agent FNR | Trajectories H/A |
|---|---|---:|---:|---:|---:|---:|
| full trajectory | length | 86.0% (66.0–95.4) | 0.904 | 6.7% | 21.3% | 426/200 |
| full trajectory | B_composition | 88.7% (80.6–95.4) | 0.958 | 10.6% | 12.0% | 426/200 |
| full trajectory | B | 91.9% (84.9–97.6) | 0.979 | 5.7% | 10.5% | 426/200 |
| full trajectory | S | 95.5% (91.1–98.5) | 0.983 | 4.8% | 4.2% | 426/200 |
| full trajectory | B_composition+S | 95.8% (90.6–98.5) | 0.985 | 4.3% | 4.2% | 426/200 |
| full trajectory | B/S | 96.5% (91.6–99.0) | 0.988 | 4.0% | 2.9% | 426/200 |
| fixed 4-version prefix | length | 50.0% (50.0–50.0) | 0.500 | 71.4% | 28.6% | 425/120 |
| fixed 4-version prefix | B_composition | 81.1% (45.7–100.0) | 0.921 | 11.7% | 26.2% | 425/120 |
| fixed 4-version prefix | B | 81.1% (45.7–100.0) | 0.921 | 11.7% | 26.2% | 425/120 |
| fixed 4-version prefix | S | 76.9% (44.0–95.6) | 0.867 | 10.5% | 35.7% | 425/120 |
| fixed 4-version prefix | B_composition+S | 77.3% (44.0–96.7) | 0.886 | 10.0% | 35.4% | 425/120 |
| fixed 4-version prefix | B/S | 77.3% (44.0–96.7) | 0.886 | 10.0% | 35.4% | 425/120 |

On full trajectories, integrated B/S reaches 96.5% competition-macro BA, compared with 91.9% for B and 95.8% for volume-ablated B_composition+S. Under the fixed four-transition prefix, B/S reaches 77.3%, below B at 81.1%; the sequence gain is therefore not invariant to the available trace length.

## Agent-scaffold holdout sensitivity

To separate task transfer from transfer to an unseen Agent implementation, each scaffold is held out in turn. The classifier is trained on Human records (with a deterministic 20% per-competition key-hash holdout) and the other Agent scaffold; test Agent records all come from the held-out scaffold. Human test records are drawn from the same competitions as the held-out Agent records. This condition reuses competitions and is not a participant holdout; no Human participant IDs are supplied.

| Held-out Agent scaffold | Arm | Test H/A | Competition-macro BA | Human FPR | Agent FNR |
|---|---|---:|---:|---:|---:|
| codex | length | 80/11 | 66.3% | 0.8% | 66.7% |
| codex | B_composition | 80/11 | 70.7% | 8.6% | 50.0% |
| codex | B | 80/11 | 61.5% | 3.2% | 73.8% |
| codex | S | 80/11 | 75.4% | 3.9% | 45.2% |
| codex | B_composition+S | 80/11 | 75.4% | 3.9% | 45.2% |
| codex | B/S | 80/11 | 68.3% | 3.9% | 59.5% |
| mlevolve | length | 80/189 | 71.8% | 54.0% | 2.4% |
| mlevolve | B_composition | 80/189 | 61.5% | 8.0% | 68.9% |
| mlevolve | B | 80/189 | 62.8% | 8.8% | 65.5% |
| mlevolve | S | 80/189 | 62.8% | 8.2% | 66.2% |
| mlevolve | B_composition+S | 80/189 | 68.3% | 7.5% | 55.8% |
| mlevolve | B/S | 80/189 | 68.3% | 7.5% | 55.8% |

The Codex holdout has only 11 Agent trajectories; the MLEvolve holdout has 189. These results are highly asymmetric in support and conditional on the benchmark tasks. They are a stress test of scaffold transfer, not a general model-family estimate.

Per-competition results are in `competition_metrics.csv`; the out-of-fold scores are in `oof_predictions.csv`. The figure shows individual competition scores so that low-support folds remain visible.

## Reproduction

From the repository root:

```sh
HTTPS_PROXY=http://127.0.0.1:7890 HTTP_PROXY=http://127.0.0.1:7890 \
  uv run --python 3.13 --with numpy==2.2.6 --with pandas==2.2.3 \
  --with pyarrow==22.0.0 --with scikit-learn==1.7.2 \
  --with matplotlib==3.10.8 --no-project python \
  research/experiments/human_agent_bst_v3/traceml_external/run.py
```

Dataset provenance, revision, hashes, and intended interpretation are documented in `research/experiments/human_agent_bst_v3/traceml_external/protocol.md`.
