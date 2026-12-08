# Event-agnostic B/S/T fingerprint

**Purpose.** Re-evaluate recorded Human/Agent source-mode prediction with a fingerprint whose primary features do not encode command names, tool names, model names, task IDs, or collection-source IDs. B describes the distribution of event types within one trace; S describes their order and recurrence; T describes observed event timing. The event vocabulary may differ by adapter, but the same fixed numeric summaries are emitted. Every session event is retained under the source's existing event contract, including shell initialization events.

**Evidence status.** CTH, AIT, TraceML, and earlier H/A results have been inspected. This is a post-hoc development study, not an independent confirmatory test. Results estimate the released Human/Agent source label. CTH, AIT, and TraceML have different observation contracts; in particular, their labels do not establish who made each individual decision.

## Data and units

- **CTH:** use the both-role CTF/security task cohort, recover all shell command heads from the pinned raw archive member, and retain the existing minimum of two events and first-128-event cap. Human input, Agent shell calls, and process execution are not assumed to be equivalent. T is unavailable.
- **AIT:** use login-attributable auditd process launches, retain the existing first-128-event cap, and retain all events in that view. Human participants and Agent model families define source groups. T uses observed launch timestamps only.
- **TraceML:** use the released paired action trajectories, one trajectory per `key_id`, with events ordered by version transition. Each event token is its sorted coarse-action set; no text, score, model/scaffold, competition, or ID is a predictor. T is unavailable for Agent records.

The primary measurement is task-macro balanced accuracy: compute balanced accuracy within each held-out task/competition and average the task scores equally. AUROC and class-specific error rates are secondary. Trajectories, not events or event pairs, are the prediction units.

## Feature definition

- **B — behavior composition:** normalized event-type diversity, entropy, concentration, singleton share, dominant-event share, and frequency dispersion. All are computed inside a trace; the literal event names are discarded after equality relationships are formed.
- **S — sequence organization:** adjacent and lagged recurrence, first-seen/revisit rates, normalized return gaps, run persistence, repeated-transition and repeated-motif rates, transition entropy, and early-to-late distribution shift. Again, event names do not become cross-trace feature columns.
- **T — temporal rhythm:** robust summaries of observed inter-event gaps, short/long-gap rates, burstiness, gap-change dispersion, lag-one dependence, and temporal trend. T is evaluated only where source timestamps are observed and comparable; no timestamp is inferred or imputed from source identity.
- **Length control:** log event count is a separate shortcut control and is excluded from B/S/T.

The implementation uses one frozen numeric schema for all datasets. Undefined short-trace quantities remain missing and are imputed from training folds only. No user-requested shell-startup filtering is applied.

## Evaluation

1. Evaluate CTH and AIT with task-grouped outer folds; evaluate TraceML with leave-one-competition-out folds. Select each feature arm's classifier setting inside grouped training folds only. The candidate grid is class-weighted logistic regression (`C` in {0.01, 0.1, 1, 10}) and ExtraTrees (300 trees, depth in {3, 5}, minimum leaf size 3). Threshold is 0.5.
2. Report AIT participant/model-group holdout separately; tasks can overlap in this split, so it is not joint task-and-source holdout.
3. Run strict source-only transfer CTH→AIT and AIT→CTH, and cross-modal transfers between pooled CTH/AIT and TraceML. Feature/model selection uses source grouped folds only. Target labels are opened only for final scoring.
4. Compare length-only, B, S, B+S, and (on AIT) T and B+S+T. The main table reports point estimates only; task-group uncertainty is shown in the figure, not in body tables.
5. Preserve every outer prediction, split assignment, feature-arm result, source hash, and cohort audit. Do not tune the feature schema or threshold against target-domain scores. Any follow-up candidate is versioned as a separate exploratory experiment.

## Interpretation boundary

The study can show whether event-composition and sequence-dynamics features add value for the released source-mode label under held-out tasks and whether their utility transfers across the available event views. It cannot establish universal actor attribution, because the public collections do not provide one matched host-telemetry protocol with event-level decision-maker labels across independent Human and Agent sources. A positive result remains an estimate of these datasets; a negative result must remain visible. Confirmatory claims require a frozen, matched-telemetry collection with task, participant, and Agent-family holdouts.
