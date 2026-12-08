# AIT joint task/source holdout

Exploratory post-hoc stress test. Each test trace is scored by a model trained without its entire task fold or its Human participant / Agent model-family fold. Model selection is nested by task within the remaining training data. The AIT cohort and feature families were previously examined; this is not independent confirmation.

| Feature arm | Evaluation range | Task-macro BA | AUROC | Human FPR | Agent FNR |
|---|---|---:|---:|---:|---:|
| compact_BS | 12 tasks, task + source held out | 42.1% | 0.395 | 42.6% | 72.9% |
| BS_plus_generic_actions | 12 tasks, task + source held out | 45.3% | 0.428 | 36.1% | 72.9% |
| BS_plus_command_presence | 12 tasks, task + source held out | 80.1% | 0.892 | 18.0% | 22.9% |
| integrated_expanded_BS | 12 tasks, task + source held out | 75.6% | 0.836 | 18.0% | 31.2% |
| selected_model | 12 tasks, task + source held out | 73.8% | 0.842 | 19.7% | 33.3% |

Task-bootstrap intervals quantify task-level variation only. The number of independent Human participants and Agent model families is small. See metrics.json and the split/prediction CSVs for complete fold-level provenance.
