# AIT joint task/source holdout, trained on CTH + remaining AIT

Exploratory post-hoc stress test. Each test trace is scored by a model trained on all 206 CTH traces plus AIT traces that exclude its entire task fold and its Human participant / Agent model-family fold. Model selection is nested by task within this training set. The AIT cohort and feature families were previously examined; this is not independent confirmation.

| Feature arm | Evaluation range | Task-macro BA | AUROC | Human FPR | Agent FNR |
|---|---|---:|---:|---:|---:|
| Compact B/S summary | AIT: 12 tasks; task + source held out | 45.8% | 0.494 | 36.1% | 70.8% |
| Generic-action B/S | AIT: 12 tasks; task + source held out | 54.2% | 0.595 | 32.8% | 58.3% |
| Integrated B/S fingerprint | AIT: 12 tasks; task + source held out | 80.8% | 0.905 | 16.4% | 22.9% |
| Integrated B/S with action-family summaries | AIT: 12 tasks; task + source held out | 79.7% | 0.880 | 16.4% | 25.0% |
| Nested selected model | AIT: 12 tasks; task + source held out | 78.3% | 0.866 | 14.8% | 29.2% |

Task-bootstrap intervals quantify task-level variation only. The number of independent Human participants and Agent model families is small. See metrics.json and the split/prediction CSVs for complete fold-level provenance.
