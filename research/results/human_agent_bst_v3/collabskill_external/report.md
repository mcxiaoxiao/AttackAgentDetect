# CollabSkill external message-sequence diagnostic

Dataset revision: `8c10dd89b4b83ec5a2662f76a70f70572b90a6d8` (CC BY 4.0). Valid paired-message sessions: 242; actor streams: 484; tasks: 132; participants: 84; Agent configurations: 5.

Features use only numerical message surface and order measurements. Role labels are targets only. The primary split holds out both tasks and participants; Agent configurations overlap. The secondary split holds out Agent configurations while reusing tasks and participants.

| Split | Arm | Task-macro BA | Task bootstrap 95% | AUROC | Human FPR | Agent FNR | Both-correct per session |
|---|---|---:|---:|---:|---:|---:|---:|
| task_participant_joint | length_only | 69.2 | [65.9, 72.6] | 0.732 | 25.6 | 35.5 | 38.4 |
| task_participant_joint | B | 74.6 | [70.3, 78.9] | 0.862 | 25.6 | 21.5 | 53.7 |
| task_participant_joint | S | 80.8 | [77.4, 84.2] | 0.860 | 19.0 | 19.8 | 62.0 |
| task_participant_joint | B_S | 83.7 | [80.1, 87.1] | 0.908 | 16.1 | 16.1 | 68.8 |
| agent_config_holdout | length_only | 67.7 | [64.4, 71.1] | 0.727 | 26.0 | 37.6 | 35.7 |
| agent_config_holdout | B | 77.1 | [72.8, 81.1] | 0.868 | 23.6 | 21.1 | 57.1 |
| agent_config_holdout | S | 77.3 | [73.2, 81.2] | 0.839 | 21.5 | 23.6 | 58.0 |
| agent_config_holdout | B_S | 82.6 | [78.9, 86.0] | 0.896 | 15.3 | 18.6 | 65.9 |

## Paired task-macro differences

Positive values favor integrated B+S. Intervals resample the same held-out tasks jointly for each arm pair.

| Split | Contrast | Difference (pp) | Paired task-bootstrap 95% |
|---|---|---:|---:|
| task_participant_joint | B_S_minus_length_only | 14.5 | [10.2, 18.7] |
| task_participant_joint | B_S_minus_B | 9.1 | [4.8, 13.3] |
| task_participant_joint | B_S_minus_S | 2.8 | [0.2, 5.6] |
| agent_config_holdout | B_S_minus_length_only | 14.8 | [10.6, 19.2] |
| agent_config_holdout | B_S_minus_B | 5.5 | [1.3, 9.6] |
| agent_config_holdout | B_S_minus_S | 5.3 | [1.5, 9.0] |

This is an exploratory cross-modal message-source test. It does not test terminal commands, process events, timing, or host-telemetry transfer.
