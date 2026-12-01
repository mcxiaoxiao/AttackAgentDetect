# AIT joint task/source holdout, trained on CTH + remaining AIT

Exploratory post-hoc stress test. Each test trace is scored by a model trained on all 206 CTH traces plus AIT traces that exclude its entire task fold and its Human participant / Agent model-family fold. Model selection is nested by task within this training set. The AIT cohort and feature families were previously examined; this is not independent confirmation.

| Feature arm | Evaluation range | Task-macro BA | AUROC | Human FPR | Agent FNR |
|---|---|---:|---:|---:|---:|
| Compact B/S summary | AIT: 12 tasks; task + source held out | 45.9% | 0.460 | 39.3% | 68.8% |
| Generic-action B/S | AIT: 12 tasks; task + source held out | 45.3% | 0.471 | 42.6% | 66.7% |
| Integrated B/S fingerprint | AIT: 12 tasks; task + source held out | 84.7% | 0.939 | 14.8% | 16.7% |
| Integrated B/S with action-family summaries | AIT: 12 tasks; task + source held out | 82.8% | 0.924 | 16.4% | 18.8% |
| Nested selected model | AIT: 12 tasks; task + source held out | 84.7% | 0.942 | 14.8% | 16.7% |

Task-bootstrap intervals quantify task-level variation only. The number of independent Human participants and Agent model families is small. See metrics.json and the split/prediction CSVs for complete fold-level provenance.
