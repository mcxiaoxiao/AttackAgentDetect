# Matched Human/Agent telemetry study design

**Purpose:** collect data that can test whether B/S/T fingerprints distinguish Human-operated from Agent-operated command behavior when role is no longer confounded with task, host, or collection interface. The target is execution mode in the recorded task, not operator identity, malicious intent, or attribution to an individual.

## Core design

Use a blocked, matched-task design. For every task, collect Human and Agent sessions from identical VM snapshots with the same OS image, account privileges, terminal gateway, shell, installed tools, network policy, and host-side event collector. Randomize the order in which each task is run across conditions and collection blocks. Reset the VM to the same snapshot between sessions.

Capture both conditions at the guest/host process boundary with one versioned collector and one event schema. Primary records should contain event type, executable or action family, monotonic start time, optional completion time/status, session ID, and source reference. Preserve unknown commands and the entire session event stream, including shell initialization. Do not filter initial events. Record session phase and event coverage as audit metadata, but keep such metadata out of classifier inputs. This directly honors the decision to retain startup behavior while making its contribution inspectable.

Human participants and Agents use the same restricted terminal gateway. The Agent receives the same task statement and may issue only commands through that gateway; no hidden filesystem, browser, or direct API access. Human runs are direct terminal operation without an LLM assistant. This makes the label operationally clear: who issued the commands. Use isolated, resettable environments and tasks suitable for a controlled security lab.

## Provisional collection target

Use 30 distinct task families, balanced across difficulty and task type. If a family has multiple task variants, keep all its variants in the same split. Hold out entire challenge families rather than near-duplicate task instances.

| Split | Tasks | Human participants | Human sessions | Agent families | Agent sessions |
|---|---:|---:|---:|---:|---:|
| Development | 18 | 24, each completes 6 balanced tasks | 144 | 6 families, 3 seeds per task | 324 |
| Frozen test | 12 | 8 unseen participants, each completes 9 balanced tasks | 72 | 4 unseen families, 3 seeds per task | 144 |
| **Total** | **30** | **32** | **216** | **10** | **468** |

This is a planning target, not a power claim. Use the first small pipeline pilot to estimate participant-, model-family-, and task-level variability, then confirm or increase the target by simulation before collecting the frozen test. The participant and Agent-family counts matter more for source generalization than adding many repeated traces from the same person or model. Agent seeds are repeated runs nested within a model family, not independent model-family replicates.

Each development task receives eight Human sessions and 18 Agent sessions; each frozen-test task receives six Human sessions and 12 Agent sessions. All test tasks therefore have both labels. Assign Human task blocks so each task gets the planned number of participants and prior experience is balanced across tasks. Randomize task order within participant and collection day. Randomize Agent task/seed order within family and execution batch. Spread both labels, task types, and families across days and collector batches. Record the schedule seed and collector/environment versions.

### Test-task count sensitivity

The 12-task frozen test is provisional until the matched pilot estimates task-level dispersion. A rough planning bound for the declared go/no-go target is
\[
m \ge \left\lceil\left(\frac{1.96\,\sigma_{\text{task}}}{0.75-0.65}\right)^2\right\rceil,
\]
where \(m\) is the number of test task families and \(\sigma_{\text{task}}\) is the standard deviation of task-level balanced accuracy. This normal approximation only asks how many independent task families are needed for a one-sided lower 95\% bound to clear 0.65 when the true mean is 0.75; it is not a power calculation and omits participant/model-family correlation.

| Assumed task-level SD | Approximate test task families needed |
|---:|---:|
| 0.10 | 4 |
| 0.15 | 9 |
| 0.18 | 13 |
| 0.20 | 16 |
| 0.25 | 25 |

Thus 12 test families suffice under this rough bound only when the pilot task SD is below about 0.177. Before freezing the test count, use pilot-based simulations that resample task, Human participant, and Agent-family effects jointly; increase the frozen task count if the planned lower bound or class-error targets are not estimable. Keep the pilot tasks in development and do not expose frozen-test labels during these decisions.

## Feature contract to freeze before collection

Use the same B/S/T meaning in every collector adapter; the command and action vocabularies may differ, but each adapter must expose the same measurement roles.

- **B (activity scale and composition):** log event count and per-category event counts; per-category and per-executable/tool presence and frequency; local diversity, entropy, dominance, and repetition. Named command/tool identities are an explicit B subfamily. Report B without names as an ablation so gains from identity-level event vocabularies remain visible.
- **S (sequence organization):** adjacent-category transitions, revisit/return rates, repeated fragments, and window-to-window change. Normalize transition counts by eligible events; keep session boundaries intact.
- **T (timing):** inter-event gaps, dispersion, burstiness, and rhythm from the shared monotonic clock. Do not impute timing from command identity or use wall-clock values when event capture is not comparable.
- **Unknowns and startup:** retain every event, including initialization and unknowns, in every classification arm. Give unknown events an explicit bucket and record collector coverage and session phase only as audit metadata. If initialization contribution is inspected, report a feature-level diagnostic on the full trace; do not remove startup events or refit a filtered classifier.

Do not treat event volume as a fourth block: it belongs in B. The main ablation is B versus B/S versus B/S/T, with B-without-identities and block-deletion arms. A length-only control checks whether volume explains the result by itself. A fixed-event-budget sensitivity can test dependence on long traces, but it is secondary. Command TF–IDF is not required for the primary H/A claim.

## Analysis plan to freeze before opening the test set

1. **Primary endpoint:** task-macro balanced accuracy at a fixed 0.5 threshold on the untouched test set. Also report AUROC, Human false-positive rate, Agent false-negative rate, precision, and calibration. Compute uncertainty by resampling task families and report participant/model-family strata; never treat commands, windows, or Agent seeds as independent human/model replicates.
2. **Primary grouping:** no overlap in task family, Human participant, or Agent model family between development and frozen test. The test set is a joint holdout on all three. Inside development, perform nested selection with grouped folds that hold out task families and Human/model groups; fit imputation, scaling, feature selection, and any threshold calibration inside training folds only.
3. **Feature comparisons:** B-only, S-only, T-only, B/S, and B/S/T, with nested removal of the B, S, and T blocks. Within B, compare event composition/volume without named identities against the same B plus the frozen command/tool profile. A length-only control checks whether scale alone explains the result. Report every arm and its class errors; do not require command TF–IDF as a primary comparator.
4. **Input policy:** preserve all events in the primary session trace, including initialization. Do not use task ID, source, model family, collector version, or event-coverage metadata as predictors. Freeze the event ontology and unknown-event handling before examining test labels. Only use T where both Human and Agent timestamps come from the same monotonic clock and event boundary.
5. **Go/no-go target for a robust-classifier claim:** predeclare a frozen-test task-macro BA of at least 0.75, a task-cluster 95% lower bound above 0.65, Human FPR and Agent FNR each at or below 0.30, and no catastrophic failure across the four held-out Agent families. This is a target, not an assumed result. Confirm that the planned sample can estimate it with acceptable uncertainty using a pilot-based cluster simulation. If it is not met, report the limit and narrow the claim rather than tuning against the test set.

## Pilot and operational checklist

Start with four tasks, six Human participants, and two Agent families with two seeds each. Use this pilot to validate collection parity, startup retention, unknown-event handling, session boundaries/timestamps, and operational cost. Four task clusters are too few to claim generalization or estimate uncertainty on their own; use them only to bound sample size alongside a conservative grid of task, participant, and model-family variability. Keep all pilot outcomes in development only; none enters the frozen test.

Before full collection, verify one-to-one task/condition scheduling, snapshot resets, network restrictions, collector coverage, and raw-log integrity. Assign pseudonymous participant/session identifiers, store the label key separately, and retain raw logs under the study's access and consent rules. The analysis team should freeze code, feature mappings, classifier candidates, thresholds, and the test manifest before test labels are joined.

## Decision the study enables

If a B/S/T classifier succeeds on the joint holdout, it supports a bounded claim that the measured execution mode is recoverable from matched host telemetry under the tested tasks and model families. It would not establish universal Agent detection, individual identity, maliciousness, or attribution. If it succeeds only on task holdout but fails on participant/model-family holdout, the paper should frame the result as cohort-specific mode separation.

Design principles follow blocking, repeated-measure nesting, and avoiding pseudoreplication; see Kassis et al. (2026), [*Scientific Agent Skills* (v2)](https://doi.org/10.48550/arXiv.2609.00065).

## External benchmark screen

Terminal-Bench 2.0 provides 89 interactive, containerized command-line tasks, each with an instruction, a manually written oracle solution, and outcome tests; its Agent trials use the Harbor task format and harness ([paper](https://arxiv.org/abs/2601.11868); [official repository](https://github.com/harbor-framework/terminal-bench)). It is a useful candidate source for a hard-task development block, but it does not release Human execution telemetry or a matched Human/Agent host-log cohort. Do not treat replayed oracle scripts as Human-operated traces. Because the task set and solutions are public and Agents have already been evaluated on it, do not call its public tasks an untouched test set; check model/task familiarity and reserve newly authored or otherwise sealed task families for frozen evaluation. If used, recruit Human participants and run Agents on the same task snapshots through the shared terminal gateway and host collector.

The UK AI Security Institute's Inspect framework provides an implementation starting point: `human_cli` runs Humans on the same task sample, sandbox, and scorer used for model runs, and records terminal sessions by default with Linux `script` ([Human Agent documentation](https://inspect.aisi.org.uk/human-agent.html)). The tool appends task commands to the user's `.bashrc`; therefore a matched study must provide the same shell startup and task-hook state to both roles, retain all resulting initialization events, and verify event coverage. `script` is terminal I/O, not process telemetry. Add one shared Linux host/container process collector and a persistent terminal gateway used by both Humans and Agents; join traces by opaque sample ID, not by role-specific wrapper logs. Treat Inspect as an orchestration/recording scaffold, not as proof that the observation path is already matched.

The *Turing Test on Screen* / Agent Humanization Benchmark is an adjacent, adversarial mobile-GUI setting. It records touch and motion-sensor events from Human operators and GUI-Agent configurations on a common device, and studies how humanization changes detector performance ([paper](https://arxiv.org/abs/2604.09574)). This can motivate a later cross-modal stress test of B/S/T-style summaries, but its interaction ontology is not host-process telemetry and it cannot validate the host-log classifier directly. The linked Hugging Face repository currently has no dataset card or visible data-license declaration; do not ingest or report its records unless usage rights and the raw labeled files are verified first. The manuscript cites the work as related research only.

CowCorpus reports 400 collaborative Web trajectories with actor-labeled Human and Agent actions, but its Hugging Face organization currently lists no public datasets ([dataset listing](https://huggingface.co/CowCorpus/datasets)). It is therefore cited as related work and is not an available external test set.

TerminalWorld is a usable task bank, but not a labeled Human-trace release. Its CC BY 4.0 package contains 1,530 validated task artifacts, including a 200-task manually reviewed subset, while linking to rather than redistributing the original asciinema recordings ([dataset card](https://huggingface.co/datasets/terminalworld/TerminalWorld); [paper](https://arxiv.org/abs/2605.22535)). Use the released instructions, environments, and tests to define matched Human/Agent task blocks; collect both conditions anew through the same terminal gateway and versioned host collector. Do not treat the benchmark's cleaned reference solution as a Human trace. For the primary external-source test, train on matched CTH task families and test on matched TerminalWorld tasks (and reverse direction), holding out Human participants and Agent model families in each direction. This isolates task-source transfer from the current collection-interface mismatch while preserving the record-source label limitation. The benchmark is a task frame; it supplies no Human/Agent telemetry labels.

TerminalTraj is a recent ICML 2026 Spotlight pipeline for verifier-checked terminal-Agent trajectories in Dockerized environments; the paper reports 50,733 generated trajectories, while the linked Hugging Face snapshot exposes a 20,000-row subset ([paper](https://arxiv.org/abs/2602.01244); [dataset card](https://huggingface.co/datasets/m-a-p/TerminalTraj)). It can enlarge or diversify the Agent task bank, but it does not supply matched Human runs captured by the same collector. Use it only as a task/environment source until both roles are newly collected under the shared protocol.

The SFT Benchmark Trajectories aggregation lists 260,753 records from 21 sources, including 1,009 Mind2Web Human demonstrations and many Agent benchmark trajectories ([dataset card](https://huggingface.co/datasets/Heisenger/sft-benchmark-trajectories)). It is not an eligible primary H/A test as currently published: the card declares `license: other`, upstream terms vary, and the Human and Agent sources do not establish a shared host-task collection contract. Do not pool its heterogeneous records into the main classifier unless a source-by-source rights, task-match, role-label, and observation-equivalence audit clears those requirements. It remains a candidate for a separate licensed cross-modal analysis.

LinuxArena provides Agent trajectories and introduces LaStraj, human-crafted attack traces iteratively optimized to evade monitors. LaStraj is a useful adversarial stress-test candidate, but its human red-teamers choose or design cover tasks and construct targeted attacks; it is not a matched sample of ordinary Human and Agent runs under one protocol. The public data catalog currently shows no published version for the LaStraj/GreatStraj entry, so its raw records and reuse terms still need verification before any analysis ([LinuxArena paper](https://arxiv.org/abs/2604.15384); [data catalog](https://data.linuxarena.ai/datasets/GreatStraj)). CyberAgentTrace remains gated for authorized defensive research ([dataset card](https://huggingface.co/datasets/WhitzardAgent/CyberAgentTrace)). These sources can stress-test Agent-side coverage or, if LaStraj becomes available, adversarial Human-authored behavior; they cannot estimate ordinary matched H/A accuracy without a shared Human/Agent cohort.

CollabSkill publicly releases interaction logs for 386 workplace sessions involving 93 workers and five AI agents under CC BY 4.0 ([dataset card](https://huggingface.co/datasets/SALT-NLP/cogym-collabskill-trajectories)). Its records expose `role`, `type`, and tool fields, and its target is collaboration quality. We ran a separate exploratory message-stream diagnostic on the pinned release: user/assistant role is the target only, and the predictors contain numeric message-surface and sequence summaries, with role, task, participant, Agent configuration, tool metadata, and lexical content excluded. The 5-by-5 joint task/participant holdout yields 83.7\% task-macro BA for B+S (B: 74.6\%, S: 80.8\%, length-only: 69.2\%); the Agent-configuration holdout yields 82.6\% (B: 77.1\%) but reuses tasks and participants. This supports transfer of the feature recipe to a collaboration message stream, not host-behavior generalization. Using `role` as a predictor would leak the target label. The matched host-telemetry study above remains necessary for a host-level H/A claim.
