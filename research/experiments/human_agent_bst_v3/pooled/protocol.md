# Pooled CTH + AIT recorded-mode classifier

**Run date:** 2026-11-23. **Status:** exploratory model development. CTH, AIT, related feature families, and prior transfer outcomes were inspected before this run. Command repertoire is integrated into the B block after earlier diagnostics; the nested estimates are not an independent confirmatory test. Login initialization events are retained.

## Cohorts and event view

Use 206 CTH CTF/security traces (73 Human, 133 Agent; 54 source-qualified tasks with both roles) and 109 AIT troubleshooting runs (61 Human, 48 Agent; 12 tasks with both roles). Retain traces with at least two events and cap each trace at the first 128 events. The CTH adapter restores unknown command heads from pinned raw members; projecting recovered heads onto the prior known-command vocabulary reproduces every stored CTH sequence exactly. AIT uses its existing login-attributable audit-event view.

These sources do not provide matched telemetry. CTH Human records are terminal input, CTH Agent records are shell-tool calls, and AIT records are auditd process launches. No task, dataset, participant, model family, collector, or source path is an input feature. Initialization events remain included. CTH has no comparable command-level timestamp, so T is evaluated separately on AIT only.

## Fingerprint arms

The expanded B/S representation places a fixed binary presence profile over 279 command names inside B. The taxonomy is fixed independently of the training corpus and does not use a fitted vocabulary or IDF. B also contains the local activity summaries; S captures sequence structure. A generic action-family arm adds frequencies and transitions over seven broad categories. It omits the explicit Agent API/tool family and unknown events from that auxiliary summary, while retaining all events in the core B/S sequence. Compact sequence-statistics-only B/S and B/S/T are controls. The AIT timing arm adds the existing launch-gap T measurements.

The command presence profile is integrated into B throughout the experiment and report. The comparison arms are named by the contents of B; they are not framed as a separate “B/S plus X” method. Command identities may encode task workflow, shell startup, and collection interface. No startup filtering is applied.

## Nested task evaluation

The pooled candidate set has eight feature variants and four classifier settings: logistic regression with C in {0.1, 1} and shallow ExtraTrees with maximum depth in {3, 5}, 120 trees, and minimum leaf size 3. Five outer folds hold out tasks. Three inner grouped folds select the candidate by mean task-macro balanced accuracy across CTH and AIT. Keep the threshold fixed at 0.5. Training weights balance dataset-by-role cells. Continuous values are imputed and scaled within training folds; binary presence slots are left unscaled.

The AIT-only timing search uses 12 feature variants and the same four classifier settings (48 candidates), with five outer task folds and three inner folds. The timed participant/model evaluation uses three outer source folds and inner source-grouped selection.

## AIT participant/model holdout

Use three outer folds. Each holds out two Human participants and one Agent model family. Train on CTH plus the remaining AIT sources. CTH is task-held out because participant IDs are unavailable. AIT task families may overlap between training and test through different participant/model groups, so this is source-ID holdout, not a joint task-and-source holdout. Task-bootstrap intervals do not estimate participant, model-family, or dataset uncertainty.

## CTH benchmark-family holdout

As an additional stress test, leave one of the five CTH benchmark families out at a time. Train and select on AIT plus all other CTH families, then evaluate only the held-out CTH family at threshold 0.5. This asks whether task-held-out CTH performance survives a change in benchmark family under the CTH event view; it is not a new-collector or independent-dataset test. Report per-family results and the task-macro aggregate, with the small family task counts visible.

## Strict cross-dataset transfer

Run both directions. Select feature family and classifier using grouped folds from the source dataset only; hold all target data and labels out until final scoring. Use threshold 0.5. AIT-to-CTH source selection groups AIT Human participants and Agent model families. CTH-to-AIT source selection groups source-qualified CTH tasks. Report target-task-macro BA, target-task bootstrap interval, AUROC, Human FPR, and Agent FNR for the source-selected expanded arm and compact sequence-statistics control. The target-task interval does not include source-model training uncertainty.

As a separate exploratory sensitivity, evaluate supervised target-threshold calibration without refitting the source model or features. Repeat a three-way target-task partition 100 times; in each fold, sample eight target calibration tasks for AIT-to-CTH or two for CTH-to-AIT from the non-test folds, select the threshold by calibration-task-macro BA over score midpoints, and evaluate only the disjoint test-task fold. Summarize the split distribution as sensitivity, not a confidence interval. This condition uses target labels and is not zero-shot transfer.

## External one-class diagnostics

Freeze an all-CTH/AIT configuration using source-grouped inner selection before loading one-class external sources. Apply threshold 0.5 and report only class-specific wrong-label rates and coverage, never balanced accuracy. KYPO contributes Human-only traces; AgentTrace, AntiEval CyBench trajectories, and Honey-for-the-Agent contribute Agent-only traces. The Honey adapter reads only commands actually dispatched to the shell and omits prompts, banners, and model outputs. The source archive hash and group support are recorded in results.json. The Zenodo record did not specify a license; retain only aggregate local diagnostics and do not redistribute logs or command sequences.

## Outputs and interpretation

The run stores outer-fold predictions, feature-arm predictions, selected candidates, source-group definitions, metrics, external predictions, dependency hashes, and the Honey archive SHA-256 under research/results/human_agent_bst_v3/pooled/. The full report is report.md.

Within-release task-held-out BA is a development estimate for released source labels. The strict bidirectional transfer is near chance and is the main evidence against claiming source-independent H/A recognition from these data. The decisive follow-up is matched collection of Human and Agent sessions on the same tasks, environment, terminal gateway, host collector, and startup policy, with task-family, participant, and Agent-model-family holdouts fixed before opening the test set. See matched_collection_design.md.
