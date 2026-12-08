# ARC3 paired Human/Agent action-sequence evaluation

**Status:** exploratory external-domain evaluation. The repository's AIT, CTH, TraceML, and earlier H/A results were already inspected when this protocol was written. This run is therefore not an independent preregistered confirmation.

## Question and scope

Does a fixed B/S representation of action composition and order distinguish released Human versus Agent trajectories on a new, same-game action dataset, when whole games are held out? A secondary split withholds Human participants and Agent model/harness configurations while allowing the same games in training. This tests whether the B/S idea carries to an interactive action domain beyond terminal telemetry. It is not a direct zero-shot transfer of a CTH/AIT host-log classifier and cannot establish host-level actor attribution.

## Data and inclusion

- Dataset: ARC3 Human Think-Aloud, Hugging Face dataset `hellohawaii/ARC3-human-think-aloud`, pinned to revision `39166af`; use its CC BY 4.0 action records and `index.json` only. Do not download audio, transcripts, reasoning text, image frames, annotations, or game assets.
- Unit: one released trajectory. Include records with a nonempty, well-formed action list and a released `kind` of `human` or `agent`. Keep all run outcomes in the all-runs analysis. Also report a prespecified `WIN`-only sensitivity because the Human release contains successful trajectories only, whereas Agent records include failed or unfinished runs.
- Human group: pseudonymous participant ID. Agent group: released model–harness configuration. Task group: game ID.
- Extract one token per recorded action from its numeric action ID. For click actions, keep only the action ID and omit coordinates. Do not use trajectory name, participant/model/harness ID, game ID, completion state, action count, duration, prose, frames, or annotations as predictors. Preserve reset/action IDs as recorded; do not remove an initial event.
- Do not pool these action tokens with terminal command names. No comparable Agent timestamps are supplied, so T is excluded.

## Frozen feature arms

The action alphabet is the released numeric API ID, mapped to eight fixed slots (0–7). Feature definitions are fixed before reading evaluation scores:

- **Length:** `log1p(number of actions)`; activity-volume shortcut control.
- **B composition:** eight action-presence indicators plus eight within-trace action-frequency proportions; volume is ablated.
- **B:** B composition plus `log1p(number of actions)`, treating local action mix and activity volume as one local-behavior block.
- **S:** 64 within-trace adjacent-action transition proportions, ordered by source and destination action ID.
- **B composition + S:** volume-ablated sequence control.
- **B/S:** concatenation of B and S; this is the full integrated fingerprint.

Fit a single L2 logistic regression (`C=1`, intercept, fixed 0.5 threshold). No hyperparameter or feature selection uses held-out data. Fit standardization on training records only. Training sample weights give each game equal total weight and balance Human/Agent within game. Score each test game with balanced accuracy, then average game scores equally. Also report AUROC and Human FPR / Agent FNR descriptively. For the feature ablation, report paired task-bootstrap differences for B/S versus B, B/S versus B-composition+S, and B/S versus length; every contrast uses the same outer-fold predictions and resamples games jointly.

## Splits

1. **Primary: leave-one-game-out.** Hold out one entire game at a time. Fit on the other 24 games. All eligible test games contain both labels in the released index. This tests task transfer with the same action API; participant and Agent configuration groups can appear on both sides.
2. **Secondary: participant/configuration holdout.** Assign the 64 Human participants and 10 Agent configurations deterministically to five disjoint folds using the recorded seed. In each fold, test only trajectories from held-out groups and train only on the remaining groups; games may overlap by design. Report the number of games with both labels in each test fold and macro-average only over those prespecified evaluable games.
3. **Strict crossed sensitivity: joint game and source-group holdout.** For every game and each of the five source-group folds, test only trajectories from that game and held-out Human participant / Agent configuration fold. Train on records from other games and other source folds, excluding both the test game and every group assigned to the test fold. This gives each eligible trajectory exactly one out-of-fold prediction while preventing its task and source group from appearing in training. Per-cell test support can be small, so aggregate predictions by game before computing task-macro metrics and report fold-level support; do not interpret individual game-fold cells as independent tasks.
4. Run all three splits on all eligible outcomes and on `WIN`-only records. Do not select the more favorable outcome subset as the sole result.

The source-group assignment uses the fixed random seed `20261124` in the released run. Do not try alternate seeds and report only the best-performing partition.

## Checks and interpretation

Record index and action-file SHA-256 hashes, per-game class support, action-list parse failures, and all out-of-fold scores. Confirm that each eligible trajectory receives exactly one out-of-fold prediction per arm and that action tokens contain no text, coordinates, model names, or game identifiers. Compare B/S with B, B-composition+S, B-composition, S, and the length-only control using identical outer folds.

The dataset pairs both roles on the same games, but human input is captured through the study UI and Agent actions originate in public model/harness replays. A positive result supports cross-game action-sequence recognition under this benchmark's interface; it does not show that the distinction is independent of source interface, participant population, or model collection. The action meanings for IDs 1–5 are game-specific, so leave-one-game-out is intentionally a difficult transfer test. Any result remains exploratory and must be reported regardless of direction.

## Reproduction

Run `run.py --seed 20261124` with Python 3.13, NumPy 2.2.6, pandas 2.2.3, and scikit-learn 1.7.2. It downloads only `index.json` and each indexed `actions.json` file at the pinned revision; raw files go to a user-specified cache directory and are not copied into the repository. Outputs are written to `research/results/human_agent_bst_v3/arc3_external/`.
