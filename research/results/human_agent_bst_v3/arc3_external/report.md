# ARC3 paired Human/Agent action-sequence evaluation

**Status:** exploratory post-hoc external-domain evaluation. It is not independent confirmation and is not a direct transfer of the host-log classifier.

Pinned dataset revision: `39166af` (CC BY 4.0). Parsed 394 trajectories from 394 action files; excluded 0 records and observed 0 malformed action entries.

The classifier uses only numeric action IDs. It excludes game, participant, model/configuration, outcome, duration, action coordinates, text, reasoning, and environment frames. B combines fixed action presence/frequency with log action count (activity volume); B_composition ablates volume; S is the fixed 8×8 transition profile; T is unavailable because comparable agent timestamps are absent.

## all outcomes

### leave one game out

| Arm | Task-macro BA | Task-bootstrap 95% CI | Task-macro AUROC | H FPR | A FNR | Games |
|---|---:|---:|---:|---:|---:|---:|
| length | 68.9 | [63.6, 74.4] | 90.8 | 30.3 | 32.0 | 25 |
| B_composition | 68.6 | [65.0, 72.4] | 79.1 | 19.9 | 42.8 | 25 |
| B | 71.4 | [67.5, 75.7] | 90.8 | 23.9 | 33.2 | 25 |
| S | 61.4 | [56.8, 66.4] | 74.2 | 26.7 | 50.4 | 25 |
| B_composition+S | 71.2 | [65.9, 76.3] | 85.5 | 25.2 | 32.4 | 25 |
| B/S | 74.2 | [69.0, 79.1] | 92.1 | 22.8 | 28.8 | 25 |

Paired task-bootstrap differences (percentage points):
- B/S_minus_B: 2.7 (95% paired task-bootstrap interval [-0.8, 6.2]; 25 games).
- B/S_minus_B_composition+S: 3.0 (95% paired task-bootstrap interval [0.0, 5.9]; 25 games).
- B_minus_length: 2.6 (95% paired task-bootstrap interval [-2.3, 6.8]; 25 games).
- B/S_minus_length: 5.3 (95% paired task-bootstrap interval [-0.6, 10.7]; 25 games).

### source group holdout

| Arm | Task-macro BA | Task-bootstrap 95% CI | Task-macro AUROC | H FPR | A FNR | Games |
|---|---:|---:|---:|---:|---:|---:|
| length | 69.4 | [63.8, 75.1] | 90.4 | 29.7 | 31.6 | 25 |
| B_composition | 69.4 | [65.7, 73.3] | 74.3 | 17.9 | 43.2 | 25 |
| B | 72.4 | [68.5, 76.5] | 89.6 | 21.6 | 33.6 | 25 |
| S | 64.2 | [59.0, 69.5] | 76.7 | 23.6 | 48.0 | 25 |
| B_composition+S | 71.7 | [66.9, 76.4] | 84.4 | 22.6 | 34.0 | 25 |
| B/S | 76.8 | [72.2, 81.1] | 92.1 | 16.8 | 29.6 | 25 |

Paired task-bootstrap differences (percentage points):
- B/S_minus_B: 4.4 (95% paired task-bootstrap interval [0.4, 8.3]; 25 games).
- B/S_minus_B_composition+S: 5.1 (95% paired task-bootstrap interval [1.4, 9.1]; 25 games).
- B_minus_length: 3.0 (95% paired task-bootstrap interval [-1.6, 7.0]; 25 games).
- B/S_minus_length: 7.4 (95% paired task-bootstrap interval [1.0, 13.5]; 25 games).

### joint game source holdout

| Arm | Task-macro BA | Task-bootstrap 95% CI | Task-macro AUROC | H FPR | A FNR | Games |
|---|---:|---:|---:|---:|---:|---:|
| length | 69.4 | [63.8, 75.1] | 90.7 | 29.7 | 31.6 | 25 |
| B_composition | 68.6 | [65.1, 72.3] | 74.0 | 20.0 | 42.8 | 25 |
| B | 72.0 | [68.2, 76.1] | 89.4 | 23.1 | 32.8 | 25 |
| S | 60.7 | [56.4, 65.1] | 72.2 | 25.0 | 53.6 | 25 |
| B_composition+S | 69.8 | [64.8, 74.8] | 81.9 | 27.1 | 33.2 | 25 |
| B/S | 74.6 | [69.7, 79.3] | 90.0 | 22.4 | 28.4 | 25 |

Paired task-bootstrap differences (percentage points):
- B/S_minus_B: 2.6 (95% paired task-bootstrap interval [-0.9, 5.9]; 25 games).
- B/S_minus_B_composition+S: 4.8 (95% paired task-bootstrap interval [1.8, 7.9]; 25 games).
- B_minus_length: 2.7 (95% paired task-bootstrap interval [-2.1, 6.9]; 25 games).
- B/S_minus_length: 5.3 (95% paired task-bootstrap interval [-0.8, 10.9]; 25 games).

## WIN only

### leave one game out

| Arm | Task-macro BA | Task-bootstrap 95% CI | Task-macro AUROC | H FPR | A FNR | Games |
|---|---:|---:|---:|---:|---:|---:|
| length | 71.4 | [64.5, 78.6] | 94.4 | 29.7 | 27.5 | 25 |
| B_composition | 70.9 | [66.1, 75.6] | 78.4 | 13.3 | 45.0 | 25 |
| B | 75.6 | [70.1, 80.8] | 91.3 | 18.3 | 30.5 | 25 |
| S | 64.0 | [57.7, 70.6] | 79.1 | 49.6 | 22.3 | 25 |
| B_composition+S | 70.3 | [62.7, 77.5] | 80.6 | 28.2 | 31.1 | 25 |
| B/S | 76.1 | [69.9, 82.0] | 87.7 | 20.7 | 27.1 | 25 |

Paired task-bootstrap differences (percentage points):
- B/S_minus_B: 0.6 (95% paired task-bootstrap interval [-4.5, 5.6]; 25 games).
- B/S_minus_B_composition+S: 5.8 (95% paired task-bootstrap interval [2.2, 9.8]; 25 games).
- B_minus_length: 4.1 (95% paired task-bootstrap interval [-2.5, 10.7]; 25 games).
- B/S_minus_length: 4.7 (95% paired task-bootstrap interval [-2.0, 11.5]; 25 games).

### source group holdout

| Arm | Task-macro BA | Task-bootstrap 95% CI | Task-macro AUROC | H FPR | A FNR | Games |
|---|---:|---:|---:|---:|---:|---:|
| length | 72.0 | [65.1, 79.2] | 93.6 | 28.5 | 27.5 | 25 |
| B_composition | 70.6 | [66.0, 75.3] | 69.8 | 13.7 | 45.0 | 25 |
| B | 75.6 | [70.9, 80.4] | 87.5 | 17.2 | 31.6 | 25 |
| S | 67.2 | [60.5, 73.9] | 81.9 | 42.5 | 23.1 | 25 |
| B_composition+S | 76.0 | [71.2, 80.9] | 82.4 | 18.2 | 29.7 | 25 |
| B/S | 79.0 | [73.6, 84.2] | 90.2 | 15.6 | 26.4 | 25 |

Paired task-bootstrap differences (percentage points):
- B/S_minus_B: 3.4 (95% paired task-bootstrap interval [-0.6, 7.7]; 25 games).
- B/S_minus_B_composition+S: 3.0 (95% paired task-bootstrap interval [-0.2, 6.3]; 25 games).
- B_minus_length: 3.6 (95% paired task-bootstrap interval [-3.0, 9.7]; 25 games).
- B/S_minus_length: 7.0 (95% paired task-bootstrap interval [0.6, 13.2]; 25 games).

### joint game source holdout

| Arm | Task-macro BA | Task-bootstrap 95% CI | Task-macro AUROC | H FPR | A FNR | Games |
|---|---:|---:|---:|---:|---:|---:|
| length | 71.0 | [64.1, 78.3] | 93.9 | 29.7 | 28.3 | 25 |
| B_composition | 70.0 | [65.2, 74.8] | 70.0 | 15.1 | 45.0 | 25 |
| B | 74.0 | [68.9, 79.2] | 86.9 | 19.1 | 32.8 | 25 |
| S | 64.0 | [57.1, 70.8] | 77.2 | 46.3 | 25.8 | 25 |
| B_composition+S | 71.1 | [64.0, 77.5] | 79.2 | 25.4 | 32.5 | 25 |
| B/S | 76.1 | [69.8, 82.1] | 86.3 | 20.4 | 27.4 | 25 |

Paired task-bootstrap differences (percentage points):
- B/S_minus_B: 2.1 (95% paired task-bootstrap interval [-2.6, 7.1]; 25 games).
- B/S_minus_B_composition+S: 5.0 (95% paired task-bootstrap interval [2.3, 7.9]; 25 games).
- B_minus_length: 3.0 (95% paired task-bootstrap interval [-3.4, 9.2]; 25 games).
- B/S_minus_length: 5.1 (95% paired task-bootstrap interval [-2.1, 12.2]; 25 games).

## Interpretation

The strict joint split creates 125 game-by-source-fold test cells (2–6 trajectories each; 88 cells contain both labels). Predictions are aggregated by game before task-macro scoring. Joint-holdout B/S is 74.6% versus 72.0% for B; the paired task-bootstrap gain is 2.6 points with interval [-0.9, 5.9]. B/S exceeds the volume-ablated B-composition+S arm by 4.8 points (paired interval [1.8, 7.9]).
Leave-one-game-out withholds tasks while participant and Agent configuration identities may recur; source-group holdout withholds participants/configurations while games overlap. The joint split removes both overlaps. None removes the different Human UI and Agent replay collection pipelines. The WIN-only sensitivity reduces outcome asymmetry because all released Human trajectories are successful, but it covers a selected subset of Agent runs. These results support an exploratory cross-game action-sequence result; they cannot establish source-independent recognition in host telemetry.

See `metrics.json` for per-game metrics, supports, hashes, and all fold results; `oof_predictions.csv.gz` contains all out-of-fold predictions.
