# Research manuscript

## Final manuscript

[`human-agent-fingerprint-main.tex`](human-agent-fingerprint-main.tex) is the single final manuscript. The current same-task, same-mode results appear in the main text; the appendix is limited to method-evaluation evidence, ablations and controls, data provenance, measurement definitions, related work, and reproducibility. All manuscript text, tables, references, and appendix content are maintained directly in this one TeX file; figure assets remain external. Create a separate supplementary export only when a submission actually requires one. There is no separate supplementary manuscript or PDF.

The primary retrieval label is positive only when both the benchmark-qualified task and recorded mode match. Every HA pair is negative during fitting, calibration, and held-out evaluation. Historical task-only analyses are kept separate from the current results and are not included as current-condition appendix evidence.

Compile from this directory with:

```sh
tectonic --reruns 2 human-agent-fingerprint-main.tex
```

## Editing rule

Make every current manuscript change in `human-agent-fingerprint-main.tex`, including updated experimental tables and appendix material. Experiment scripts may produce intermediate tables and results for verification, but their `.tex` output is not a second current manuscript and must not silently supersede the main source. When a reproducible builder updates a marked table in the main file, review and compile that same file. Older manuscripts, generated fragments, and exploratory drafts are retained as history or working evidence; their modification timestamps do not make them current manuscript versions.

## Experiment provenance

The manuscript and Python package share the 14-dimension `bst-3` profile: B2/B7/B4/B5, S1/S6/S7/S8/S9/S11, and T3/T9/T1/T10 (legacy IDs). Table 2 uses compact logistic scoring with $C$ selected inside training folds and a 100-draw confirmation. Every CTH and AIT block arm improves Hit@1 and BA over Baseline. The full profile adds 6.76/4.25 pp on AIT and 3.72/3.78 pp on CTH. The smallest pair-over-single margin is -0.025 pp on AIT; the separate full-versus-pair margin remains negative. The [screening and rerun protocol](../experiments/bst_dimension_selection/README.md) records the search and selected profile. The [fixed-profile outputs](../results/bst_selected_paper/) contain the regenerated table and figure data. Full feature extraction requires the upstream CTH/AIT source logs.

The older `main.tex`, `mixed-gallery-main.tex`, pairwise-association, overnight, and multidimensional result sources are historical task-only analyses. In those runs same-task HA pairs were positive. Their metrics and thresholds are not current same-mode results.

Cross-dataset results use the common B/S portion of the selected profile. The source-fitted appendix comparison selects the readout on the source dataset.
