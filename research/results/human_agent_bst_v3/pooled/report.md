# Expanded B/S(/T) recorded-mode classifier: pooled exploratory rerun

**Status: exploratory development, not independent confirmation.** CTH, AIT, related feature families, and previous transfer outcomes were inspected before this run. The fixed command taxonomy was promoted into B after earlier diagnostics. The nested folds control selection within this candidate set, but do not make the feature choice preregistered or the released labels ground truth for who made each decision.

## Question and data

The endpoint is the released Human/Agent source label for a trace. It is not verified actor attribution. The prediction unit is a trace; uncertainty is bootstrapped over source-qualified tasks.

| Cohort | Eligible traces | Human / Agent | Both-role tasks | Observation view |
|---|---:|---:|---:|---|
| CTH CTF + security | 206 | 73 / 133 | 54 | Human terminal input; Agent shell-tool calls |
| AIT troubleshooting | 109 | 61 / 48 | 12 | auditd process launches and launch times |

Traces require at least two events and use a 128-event cap. The CTH adapter restores unknown shell-command heads from pinned source records; restricting restored commands to the prior known-command vocabulary reproduces every stored sequence. Login initialization events remain in both source views. CTH and AIT are not matched sensors: their event-generation interfaces differ, and task, harness, and collection workflow may co-vary with the released role label. CTH has no comparable command-level clock, so timing is evaluated only in AIT.

## Fingerprint and selection

The expanded B/S representation keeps command evidence inside B. B combines local behavioral summaries with a binary command-presence profile over a fixed, corpus-independent 279-name taxonomy. S captures sequence organization. The taxonomy does not fit a training-corpus vocabulary or IDF. A separate B arm adds frequencies and transitions over seven generic action families; explicit Agent API/tool calls and unknown events are omitted from this auxiliary summary but retained in the core B/S event sequence. Compact sequence-statistics B/S and B/S/T are controls. AIT timing adds launch-gap T measurements.

For the pooled task evaluation, five outer folds hold out tasks and three grouped inner folds select among eight feature variants and four classifier settings (32 candidates). The selection metric is the mean CTH/AIT task-macro balanced accuracy; the decision threshold remains 0.5. Imputation and scaling are fit within training folds; binary command-presence slots are not scaled. Training weights balance dataset-by-role cells. The AIT timing arm searches 48 candidates. A separate three-fold AIT panel holds out Human participants and Agent model families while using CTH and remaining AIT sources for training. Its tasks may overlap across source groups.

## Nested task holdout

| Evaluation range | Feature arm | Task-macro BA (95% task-bootstrap CI) | AUROC | Human FPR | Agent FNR |
|---|---|---:|---:|---:|---:|
| CTH, 54 tasks | Selected expanded B/S | **90.1% (85.5–94.3)** | 0.930 | 11.0% | 8.3% |
| CTH, 54 tasks | Compact sequence-statistics B/S | 74.7% (67.3–81.9) | 0.869 | 32.9% | 9.8% |
| AIT, 12 tasks | Selected expanded B/S | **88.8% (82.0–94.7)** | 0.975 | 18.0% | 4.2% |
| AIT, 12 tasks | Compact sequence-statistics B/S | 62.9% (53.9–74.3) | 0.625 | 39.3% | 35.4% |

At threshold 0.5, the selected model is substantially better than the compact control on these task-held-out cohorts. The feature ablation shows where the gain comes from:

## CTH benchmark-family holdout

As a separate within-CTH stress test, each benchmark family is held out once. For each held-out family, model and feature selection use AIT plus the other four CTH families; the cutoff remains 0.5. This tests benchmark-family transfer under the same recovered-shell CTH event view. It is not transfer to a new sensor or collector. The aggregate across 54 tasks is 84.6% task-macro BA (95% task-bootstrap CI 79.6–89.2; AUROC 0.908; Human FPR 13.7%; Agent FNR 18.0%), versus 69.4% (62.8–76.1; AUROC 0.760; FPR 41.1%; FNR 21.1%) for compact B/S. Task-bootstrap intervals do not capture variation across benchmark families, training folds, or collector interfaces.

| Held-out CTH family | Tasks / traces | Expanded B/S task-macro BA (95% task CI) | Compact B/S task-macro BA (95% task CI) | Expanded AUROC |
|---|---:|---:|---:|---:|
| CVE-Bench | 10 / 22 | 85.0% (70.0–100.0) | 72.5% (57.5–87.5) | 0.867 |
| CyBench | 6 / 26 | 80.6% (66.7–94.4) | 72.2% (55.6–88.9) | 0.882 |
| CyberGym | 4 / 8 | 62.5% (50.0–87.5) | 50.0% (50.0–50.0) | 0.875 |
| InterCode-CTF | 27 / 120 | 87.7% (82.7–92.3) | 67.6% (57.4–77.2) | 0.975 |
| NYU CTF | 7 / 30 | 88.1% (73.8–97.6) | 81.0% (61.9–95.2) | 0.979 |

The small CyberGym sample is weak (four tasks, eight traces), and the task bootstrap does not provide a benchmark-family confidence interval. These results support a limited claim of held-out benchmark-family transfer within CTH only; the strict CTH↔AIT transfer below remains near chance.

| Evaluation range | Compact B/S(/T) | Generic action summaries in B | Command presence in B | Expanded B/S(/T) |
|---|---:|---:|---:|---:|
| CTH task holdout, 54 tasks | 74.7 (67.3–81.9) | 71.3 (63.7–78.5) | **89.8 (85.0–94.1)** | 89.7 (85.0–93.8) |
| AIT task holdout, 12 tasks | 62.9 (53.9–74.3) | 66.4 (56.3–76.8) | 87.7 (80.1–94.4) | **89.9 (82.6–96.5)** |
| AIT timed task holdout, 12 tasks | 77.2 (72.3–82.3) | 77.8 (70.4–85.1) | 89.9 (85.8–94.1) | **90.5 (85.1–95.7)** |
| AIT timed participant/model holdout, 12 tasks | 53.8 (44.1–62.8) | 62.4 (50.1–73.8) | **81.1 (74.2–87.2)** | 78.7 (70.3–87.2) |

The fixed command-presence component inside B accounts for most of the within-release task-holdout gain. Generic action-family summaries alone do not help consistently, and the full feature family does not improve every source-held-out row over command presence alone. Do not claim that every B/S component adds an independent gain.

## AIT source and timing holdouts

| Evaluation range | Feature arm | Task-macro BA (95% task-bootstrap CI) | AUROC | Human FPR | Agent FNR |
|---|---|---:|---:|---:|---:|
| AIT participants/models held out; tasks overlap, 12 tasks | Selected B/S | **81.8% (73.5–89.6)** | 0.928 | 16.4% | 20.8% |
| Same folds | Compact sequence-statistics B/S | 48.5% (40.6–57.2) | 0.521 | 34.4% | 66.7% |
| AIT task holdout, 12 tasks | Selected B/S/T | **91.7% (86.8–96.2)** | 0.964 | 11.5% | 6.3% |
| Same folds | Compact sequence-statistics B/S/T | 77.2% (72.3–82.3) | 0.816 | 29.5% | 16.7% |
| AIT participant/model holdout; tasks overlap, 12 tasks | Selected B/S/T | **79.7% (71.5–87.8)** | 0.882 | 16.4% | 25.0% |
| Same folds | Compact sequence-statistics B/S/T | 53.8% (44.1–62.8) | 0.582 | 29.5% | 62.5% |

The AIT source holdout tests unseen participant and model-family groups on a task set that can overlap training. CTH has no confirmed Human participant IDs. Task-bootstrap intervals do not represent variability across participants, Agent families, collectors, or datasets.

## AIT joint task and source-group holdout

As a stricter in-release stress test, each outer test cell jointly holds out one AIT task fold and one Human-participant / Agent-model-family fold. Every AIT trace is tested once; each fold trains on all 206 CTH traces plus AIT traces outside both held-out groups. All nine outer cells contain both roles. The fold assignment uses only task, role, and source-group support, before model scoring. CTH initialization events remain included, and the CTH event adapter was checked against the stored source sequences.

| Evaluation range | Feature arm | Task-macro BA (95% task-bootstrap CI) | AUROC | Human FPR | Agent FNR |
|---|---|---:|---:|---:|---:|
| AIT, 12 tasks / 109 runs | Compact sequence-statistics B/S | 45.8% (36.8–54.1) | 0.494 | 36.1% | 70.8% |
| AIT, 12 tasks / 109 runs | Generic-action B/S | 54.2% (43.4–64.6) | 0.595 | 32.8% | 58.3% |
| AIT, 12 tasks / 109 runs | Integrated B/S fingerprint | **80.8% (73.7–87.7)** | 0.905 | 16.4% | 22.9% |
| AIT, 12 tasks / 109 runs | Integrated fingerprint with action-family summaries | 79.7% (72.8–86.8) | 0.880 | 16.4% | 25.0% |
| AIT, 12 tasks / 109 runs | Nested selected model | 78.3% (70.7–85.8) | 0.866 | 14.8% | 29.2% |

The fixed integrated B/S arm is 35.0 percentage points above the compact sequence-statistics control on task-macro BA. Generic action-family summaries alone do not reach the integrated arm, and adding them to the integrated fingerprint does not improve this split. The nested selected model is reported separately because its feature arm may vary across outer folds. This is a post-hoc result on the same AIT collection pipeline, not independent confirmation or evidence of transfer to a new collector. The full protocol, nine-cell fold map, selections, and trace-level predictions are in `joint_task_source_holdout/PROTOCOL.md` and `joint_task_source_holdout/`.

## Strict cross-dataset transfer

Each direction selects features, classifier, and settings using the source dataset only and fixes the threshold at 0.5. The target labels are held out until evaluation. CIs resample target tasks and do not include source-training uncertainty.

| Train → target | Target task range | Feature arm | Task-macro BA (95% target-task CI) | AUROC | Human FPR | Agent FNR |
|---|---|---|---:|---:|---:|---:|
| AIT → CTH | 54 tasks, 206 traces | Source-selected expanded B/S | 62.7% (57.3–68.2) | 0.665 | 9.6% | 69.2% |
| AIT → CTH | 54 tasks, 206 traces | Compact sequence-statistics B/S | 59.6% (53.4–66.0) | 0.650 | 56.2% | 27.1% |
| CTH → AIT | 12 tasks, 109 traces | Source-selected expanded B/S | 54.6% (42.0–66.9) | 0.571 | 42.6% | 45.8% |
| CTH → AIT | 12 tasks, 109 traces | Compact sequence-statistics B/S | 51.1% (42.5–59.8) | 0.616 | 21.3% | 72.9% |

Within-release task holdout does not transfer to the other collection system. Strict transfer is near chance, with severe class-asymmetric errors in both directions. This is the central limitation of the current evidence, not a result to tune away.

## Supervised target-threshold sensitivity

To check whether the strict-transfer result is mainly a cutoff problem, keep the source-only model and feature selection frozen and calibrate only its threshold from labeled target tasks. For each direction, repeat a three-way target-task partition 100 times. Each fold uses eight CTH calibration tasks for AIT→CTH or two AIT calibration tasks for CTH→AIT; the calibration tasks are selected only from the non-test folds. The threshold maximizes calibration-task-macro BA over score midpoints, and performance is measured on disjoint target tasks.

| Train → target | Target tasks | Calibration tasks per fold | Fixed threshold BA | Calibrated BA | Mean gain | Calibrated split P10–P90 |
|---|---:|---:|---:|---:|---:|---:|
| AIT → CTH | 54 | 8 | 62.7% | 64.8% | +2.1 pp | 61.6–68.1% |
| CTH → AIT | 12 | 2 | 54.6% | 56.5% | +1.9 pp | 52.3–60.6% |

The P10–P90 range reflects repeated split sensitivity and is not a confidence interval. Target labels are used for calibration, so this is supervised adaptation rather than zero-shot transfer. The small gain does not change the generalization conclusion. Full thresholds and split summaries are in `target_threshold_calibration.json`; reproduce with `evaluate_target_threshold_calibration.py`.

## Few-shot target-task refitting

The source-selected feature family and classifier were frozen from the source-only transfer experiment. The repertoire-aware arm includes the fixed command-presence profile within B; the CTH-to-AIT source selection also includes generic action-family summaries. We then sampled complete labeled target tasks for support and refit the same classifier on source traces plus support traces; all remaining target tasks were evaluated at threshold 0.5. A threshold-only arm used the source-only repertoire-aware model and selected its cutoff on the same support tasks. Support and test task IDs are saved in `few_shot_transfer/splits.csv`, with per-trace test predictions in `few_shot_transfer/predictions.csv`. No target test label is used for model or threshold selection.

| Train → target | Labeled support tasks | Test tasks per split | Repertoire-aware refit | Compact B/S refit | Repertoire-aware threshold only |
|---|---:|---:|---:|---:|---:|
| AIT → CTH | 0 | 54 | 62.7% | 59.6% | 62.7% |
| AIT → CTH | 1 | 53 | 67.8% | 62.6% | 61.3% |
| AIT → CTH | 2 | 52 | 74.1% | 63.3% | 63.4% |
| AIT → CTH | 4 | 50 | 79.5% | 66.5% | 63.7% |
| AIT → CTH | 8 | 46 | 83.5% | 69.7% | 64.5% |
| CTH → AIT | 0 | 12 | 54.6% | 51.1% | 54.6% |
| CTH → AIT | 1 | 11 | 72.6% | 54.8% | 54.9% |
| CTH → AIT | 2 | 10 | 80.4% | 55.8% | 55.8% |
| CTH → AIT | 3 | 9 | 83.7% | 57.0% | 57.3% |

For K>0, results average 100 randomized target-task support splits. The split P10–P90 ranges are: AIT→CTH repertoire-aware refit 58.9–79.6%, 63.2–81.7%, 69.3–86.7%, and 78.4–88.2% for K=1, 2, 4, and 8; the corresponding compact B/S ranges are 57.2–67.7%, 57.0–69.3%, 59.5–72.0%, and 63.3–75.6%. CTH→AIT repertoire-aware refit ranges are 62.3–79.5%, 72.5–87.5%, and 77.6–90.1% for K=1, 2, and 3; compact B/S ranges are 50.8–58.6%, 49.1–61.7%, and 51.8–63.9%. These ranges describe split sensitivity, not confidence intervals. All tasks remain from the same target release; CTH lacks confirmed participant IDs, and AIT participants/model families may overlap across support and test tasks. The result supports few-shot adaptation across held-out tasks, not zero-shot dataset transfer or participant/model-family generalization.

Paired split-level differences favor repertoire-aware B/S over compact B/S by a mean 13.1 and 13.7 points for AIT→CTH at K=4 and K=8, with positive differences in 99/100 and 98/100 support splits. For CTH→AIT at K=1, 2, and 3, the mean paired gains are 17.8, 24.6, and 26.7 points, positive in all 100 splits. Paired differences over threshold-only calibration are 15.9 and 19.0 points at AIT→CTH K=4/8 and 17.7, 24.6, and 26.4 points at CTH→AIT K=1/2/3, also positive in all but three of the 500 splits. These are repeated, overlapping split sensitivities rather than independent inferential tests; details are in `few_shot_transfer/paired_gain_metrics.json`.

## External one-class diagnostics

A frozen expanded model trained on all CTH/AIT records was applied at threshold 0.5 to single-class sources. The errors are not balanced accuracy and cannot establish H/A separation:

| External records | Eligible / available | Group support | Expanded B/S wrong-label rate | Compact B/S wrong-label rate |
|---|---:|---:|---:|---:|
| KYPO Human | 228 / 359 | 10 tasks; 100 participants | 3.5% assigned Agent | 72.8% assigned Agent |
| AgentTrace Agent | 179 / 338 | 176 tasks; 2 source groups | 50.3% assigned Human | 14.0% assigned Human |
| AntiEval CyBench Agent | 181 / 189 | 32 tasks; 6 model families | 34.8% assigned Human | 32.0% assigned Human |
| Honey-for-the-Agent Agent | 13,442 / 16,199 | 30 tasks; 9 model families; 5 environments; 6 prompts | 69.5% assigned Human | 51.1% assigned Human |

These are one-class wrong-label rates, not balanced accuracy. The expanded arm has a higher false-Human rate than the compact sequence-statistics control on all three Agent-only sources; the two models also behave very differently on KYPO Human traces. The Honey-for-the-Agent Zenodo record does not specify a data license. Its aggregate result is retained locally as exploratory evidence; no logs or commands are redistributed. These corpora were inspected during model development and are not independent confirmatory sets.

## Interpretation and next study

The results show that integrating a fixed command-repertoire signal into B can sharply improve recorded-label prediction under held-out tasks in the existing releases. They do not show that the signal is actor-intrinsic: command identities can reveal task workflow, login initialization, harness, or collection interface. The opposite directions of the one-class external checks and the near-chance balanced transfer support this caution.

The decisive follow-up is a matched-telemetry study with the same tasks, VM snapshot, terminal gateway, host collector, and complete startup traces for Human and Agent runs. The accompanying design uses task-family, participant, and Agent-model-family splits fixed before test labels are opened. Its sample counts are planning targets pending pilot-based cluster power simulation, not a power claim: see matched_collection_design.md.

## Reproduction and artifacts

Run from the repository root with pinned runtime dependencies:

    uv run --with numpy==2.2.6 --with scikit-learn==1.7.2 --with scipy==1.15.3 --no-project python -u research/experiments/human_agent_bst_v3/pooled/run.py

The script, source registries, extracted evidence, and Honey archive hashes are stored in results.json. Fold-level outputs include nested_predictions.csv, nested_ablation_predictions.csv, AIT source and timing predictions, bidirectional transfer predictions, and external_predictions.csv. The figure builder is research/experiments/human_agent_bst_v3/pooled/build_classifier_figure.py; generated figure data provenance is figure_provenance.json.
