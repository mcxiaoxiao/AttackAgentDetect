# CollabSkill role-blind message-sequence diagnostic

**Status:** exploratory external-domain evaluation. The dataset structure and group support were inspected before analysis; this is a cross-modal diagnostic, not a host-telemetry replication or confirmatory result. The downloaded release is pinned to Hugging Face revision `8c10dd89b4b83ec5a2662f76a70f70572b90a6d8` (CC BY 4.0).

## Question and scope

Test whether a compact B/S-style profile of message activity and sequence can separate Human-authored `user` messages from Agent-authored `assistant` messages on held-out tasks and participants. The target is message-source recognition inside collaborative workplace sessions. It does not identify the decision-maker for every action and cannot validate command-level host-log classification.

## Unit and input policy

The unit is one actor's ordered message stream within one session. Retain only rows whose `type` is exactly `message` and whose `role` is `user` or `assistant`; keep a session only if both roles have at least one retained message. `role` supplies the target label only (`user` = Human; `assistant` = Agent). `type` is used only for the same label-independent row filter. Neither field enters the feature vector.

Features use numerical surface measurements only: message count; character and whitespace-token lengths; empty/short/long-message proportions; length-bin composition; basic formatting rates (code fences, list lines, URLs, punctuation); and order-sensitive changes in length/formatting between adjacent messages and across early/late positions. The B block describes activity volume and composition. S describes message-to-message organization. T is omitted because the released schema contains turn order but no event timestamps. No message text, token identities, lexical bag-of-words, n-grams, tool names/inputs, model or Agent names, session/task/user IDs, system prompts, task outcomes, ratings, or dataset-role metadata are predictors. Derived outputs contain aggregate features and hashed group IDs only; raw message text is never written to experiment outputs.

## Cohort and holdouts

The pinned release has 386 sessions; 61 logs are unavailable or invalid. Of the 325 valid logs, 242 sessions contain at least one retained `user` and `assistant` message. They cover 132 tasks, 84 participant IDs, and five Agent configurations. Each retained session contributes one Human and one Agent stream.

Primary split: independently assign task IDs and participant IDs to five deterministic folds using seed `20261124`. For each of the 25 task-fold × participant-fold cells, test on sessions in the intersection and train only on sessions outside both held-out groups. Sessions outside the test intersection that share either held-out group are excluded from that cell's training data. Every retained session receives one out-of-fold prediction. Agent configurations may overlap between train and test and are not classifier inputs.

Secondary split: leave out one Agent configuration at a time. This checks configuration transfer while allowing task and participant overlap, so it is reported separately and not described as strict joint generalization.

## Models, selection, and metrics

Compare a total-length control, B-only, S-only, and integrated B/S. For each arm and outer cell, select among standardized logistic regression (`C` in `{0.1, 1, 10}`) and balanced ExtraTrees (maximum depth `{3, 5}`, 120 trees, minimum leaf size 3) using only the outer-training set. Inner validation repeats the same crossed task/participant holdout with three folds per grouping. Ties prefer the simpler logistic model and then the smaller `C` / shallower tree.

Primary metric is task-macro balanced accuracy over out-of-fold actor streams. Also report AUROC, Human false-positive rate, Agent false-negative rate, per-task support, paired-session both-correct rate, and 95% task-bootstrap intervals. These intervals quantify task variation only; they do not include participant or Agent-configuration uncertainty. Report every feature arm and both splits, including negative results. Do not use this dataset to claim generalization to host processes or terminal telemetry.

## Reproduction

The raw release is stored locally under the git-ignored `research/data/external/collabskill-2026/`. To fetch the pinned snapshot and run with the project environment:

```bash
uv run --with huggingface_hub==0.36.0 --no-project python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='SALT-NLP/cogym-collabskill-trajectories', repo_type='dataset', revision='8c10dd89b4b83ec5a2662f76a70f70572b90a6d8', local_dir='research/data/external/collabskill-2026', allow_patterns=['README.md', 'interaction_logs/**', 'leaderboard_data/sessions.json', 'leaderboard_data/participants.json', 'leaderboard_data/tasks.json'])"
./.venv/bin/python research/experiments/human_agent_bst_v3/collabskill_external/run.py
```

The script records the source revision, selected-file hashes, protocol/code hashes, split support, model selections, and out-of-fold predictions without storing message text.
