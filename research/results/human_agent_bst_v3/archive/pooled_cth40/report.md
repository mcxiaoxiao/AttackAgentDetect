# H/A recognition from B/S fingerprints: pooled exploratory rerun

**Status: exploratory model development, not independent confirmation.** AIT, CTH, related feature families, and previous transfer outcomes were inspected before this run. The command repertoire was included within the expanded B block based on prior exploratory diagnostics. Nested folds control candidate selection within this search, but these scores are not a pristine test of a previously frozen feature set.

## Question and data

Can a classifier using B/S fingerprints distinguish the recorded Human/Agent interaction mode on tasks withheld from fitting, and does it transfer to unseen AIT participants and model families?

The cohort contains 176 CTH traces (57 Human, 119 Agent; 40 both-role tasks) and 109 AIT runs (61 Human, 48 Agent; 12 both-role tasks). A trace is the prediction unit. The CTH adapter restores unknown shell-command heads from pinned raw records and checks that restricting them to the old known-command vocabulary exactly reproduces every stored sequence. Initialization events remain included. AIT retains its existing login-attributable audit-event view.

These are not matched sensors: CTH Human records come from terminal input, CTH Agent records from shell tool calls, and AIT records from auditd process launches. There is no common collection interface across labels and datasets. CTH has no comparable command-level timestamps, so timing is tested only in a separate AIT-only arm.

## Fingerprint and selection

The expanded B block includes a binary command-presence profile over a fixed 279-command taxonomy; S captures sequence organization, and T is included in the AIT-only timing arm. The profile is computed independently for each trace, without corpus-fitted vocabulary or IDF. A generic action-category summary supplies frequencies and transitions for seven broad action families. Compact sequence-statistics B/S and B/S/T variants are evaluated on the same folds as controls.

For pooled task evaluation, the 32-candidate search combines eight feature arms with logistic regression (`C` 0.1 or 1) and shallow ExtraTrees (maximum depth 3 or 5; 120 trees; minimum leaf size 3). Three grouped inner folds select the candidate by mean CTH/AIT task-macro balanced accuracy. Five outer folds hold out source-qualified tasks. The threshold stays at 0.5. The AIT-only timing search uses the same procedure with 48 candidates. Continuous core features are imputed and scaled within training folds; binary presence slots remain unscaled. Training weights balance dataset×role cells in pooled fits and role cells in AIT-only fits.

## Results

### Pooled B/S task holdout

| Evaluation | Feature arm | Runs; both-role tasks | Task-macro BA (task-bootstrap 95% CI) | AUROC | Human FPR | Agent FNR |
|---|---|---:|---:|---:|---:|---:|
| CTH, task held out | Selected expanded B/S fingerprint | 176; 40 | **90.8% (85.8–95.2)** | 0.954 | 8.8% | 8.4% |
| CTH, task held out | Compact sequence-statistics B/S | 176; 40 | 82.7% (75.4–89.6) | 0.928 | 17.5% | 10.9% |
| AIT, task held out | Selected expanded B/S fingerprint | 109; 12 | **91.2% (84.1–96.9)** | 0.979 | 9.8% | 8.3% |
| AIT, task held out | Compact sequence-statistics B/S | 109; 12 | 62.2% (54.5–71.9) | 0.636 | 37.7% | 37.5% |

The high task-held-out results use the command-identity/repertoire component. The pure B/S sequence control is materially weaker on AIT. The gains therefore support a stronger **B-enriched fingerprint** result, not a claim that aggregate sequence statistics alone solve H/A recognition.

### AIT source holdout

Each outer fold holds out two Human participants and one Agent model family. CTH is training support; AIT tasks can occur in both training and test through different sources. This tests source-ID transfer on the observed task set, not joint transfer to unseen tasks and sources.

| Evaluation | Feature arm | Runs; held-out source groups | Task-macro BA (task-bootstrap 95% CI) | AUROC | Human FPR | Agent FNR |
|---|---|---:|---:|---:|---:|---:|
| AIT sources held out | Selected expanded B/S fingerprint | 109; 6 Human participants + 3 model families | **83.7% (79.2–88.2)** | 0.925 | 21.3% | 12.5% |
| AIT sources held out | Compact sequence-statistics B/S | 109; 6 Human participants + 3 model families | 46.6% (35.1–58.1) | 0.534 | 34.4% | 70.8% |

The source-holdout point estimate is promising, but the task-only bootstrap interval does not capture uncertainty across participants or model families. There are only three Agent families, and this evaluation does not hold out AIT task families.

### AIT-only timing arm

AIT provides launch timestamps from one audit-event view, so the expanded B/S/T fingerprint can be compared with its compact statistics control on the same runs.

| Evaluation | Feature arm | Task-macro BA (task-bootstrap 95% CI) | AUROC | Human FPR | Agent FNR |
|---|---|---:|---:|---:|---:|
| AIT task held out | Selected expanded B/S/T fingerprint | **91.7% (86.8–96.2)** | 0.964 | 11.5% | 6.3% |
| AIT task held out | Compact sequence-statistics B/S/T | 77.2% (72.3–82.3) | 0.816 | 29.5% | 16.7% |
| AIT sources held out; tasks may overlap | Selected expanded B/S/T fingerprint | **79.7% (71.5–87.8)** | 0.882 | 16.4% | 25.0% |
| AIT sources held out; tasks may overlap | Compact sequence-statistics B/S/T | 53.8% (44.1–62.8) | 0.582 | 29.5% | 62.5% |

Timing improves the compact sequence-statistics control on task holdout, while the expanded fingerprint remains strongest in the AIT search. These are AIT-internal results and do not demonstrate transfer across collection systems.

## Transfer diagnostics and limits

A source-group-selected model was applied at threshold 0.5 to previously inspected one-class corpora. On KYPO Human it assigned the wrong Agent label to 3.9% of 228 eligible traces (63.5% coverage of 359 available traces; 100 participant groups). On AgentTrace Agent it assigned the wrong Human label to 40.8% of 179 eligible traces (53.0% coverage of 338 available traces; two model families). These are one-class diagnostics, not a paired test or balanced accuracy; the second result shows substantial transfer failure under a different corpus. Both sources were inspected before this rerun.

Command repertoire within B can expose stable behavior across held-out sources, but command names may also reflect task, shell startup, collection interface, or dataset-specific conventions. Initialization was not filtered, by design. A model that separates these existing cohorts does not establish general Human/Agent attribution or show that the same distinction survives a matched collector.

## Next experiment

Use the existing [`matched_collection_design.md`](../../experiments/human_agent_bst_v3/pooled/matched_collection_design.md) as the controlled-study starting point: same tasks, VM snapshots, terminal gateway, host collector, and full startup traces for both roles. Freeze feature schema, candidate set, threshold, and a joint holdout of task families, participants, and Agent model families before collecting the test split. The present high scores justify prioritizing this experiment; they do not substitute for it.

Reproduction: run `research/experiments/human_agent_bst_v3/pooled/run.py` with the project `.venv`. Fold predictions, selected models, class/task/source support, one-class diagnostics, and dependency hashes are stored in `results.json` and the adjacent CSV/JSON files.
