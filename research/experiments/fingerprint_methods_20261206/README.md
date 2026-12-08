# Exploratory fingerprint methods (2026-12-06)

This isolated study evaluates low-order path-signature features and positive-semidefinite metric learning for same-task, same-recorded-mode retrieval, then small neural sequence models and frozen CodeBERT features for released Human/Agent source-label classification and cross-release transfer.

All new outputs belong in `research/results/fingerprint_methods_20261206/`. The current manuscript is `research/paper/human-agent-fingerprint-main.tex`; do not edit historical `.tex` files. The methods are exploratory because CTH and AIT have already informed the existing feature search.

## Association protocol

- Reuse `bst_dimension_selection.evaluate.Dataset`, its three task-held-out folds, same-task/same-mode positives, same-task cross-mode hard negatives, four-candidate galleries, and rejection-budget calibration.
- Compare the fixed `bst-3` profile with (a) first-level action-category proportions, (b) second-level antisymmetric path-signature features, and (c) a trace-wise shuffled-order control. Path features are added as one cosine-similarity input to the same compact pairwise logistic scorer.
- Compare diagonal PSD and rank-4 PSD Mahalanobis distances over the 13 selected scalar window summaries. These replace the per-scalar similarity inputs while retaining command evidence, the pairwise trigram signature, length/presence auxiliaries, and the existing fallback policy.
- All transformations and learned parameters are fit on the training tasks of each fold. Cutoffs use the existing inner-task calibration and 75% baseline rejection budgets.

## Source-label protocol

- Reconstruct the same CTH paired-task panel and AIT shell-run records used by the current classifier. Use ordered command heads only; exclude labels, task IDs, source names, prompts, outputs, and metadata from inputs.
- Use the paper's common B/S scalar summaries plus fixed command-presence profile as the primary fingerprint comparator; compare it with command TF-IDF, one-layer BiGRU, one-layer Transformer encoder, and frozen `microsoft/codebert-base` pooled embeddings with fold-fitted PCA. The AIT-only timing arm is outside the cross-release comparison.
- Reuse task-held-out folds, CTH task / AIT participant-and-model-source holdouts, and bidirectional CTH/AIT transfer. Neural models use three fixed seeds; grouped inner folds select the epoch count, then each model is reinitialized and refit on the full outer training data before test scoring. Preprocessing, PCA, and classifier selection stay inside training data.
- CodeBERT uses a pinned model revision and local inference only. Report truncation and environment details. If model retrieval or inference fails, record that route as unavailable and retain other results.
- Treat the B/S profile as the base in the extension test: compare a B/S-only MLP, a sequence-only action-family Transformer (diagnostic control), and a fused B/S-plus-Transformer model on identical task/source folds and source-only transfers. The main paired contrasts are fusion versus B/S-only (does the learned sequence branch add value?) and fusion versus sequence-only (does B/S add value?). Also pair each result with the existing common B/S classifier. Fit B/S imputation and scaling on training rows only; do not standardize fixed presence indicators.

The outputs include input and environment manifests, per-record predictions, task-macro metrics with task-cluster bootstrap intervals, paired transfer deltas against the common B/S profile, and fold-level model-selection records. Candidate resampling and random seeds do not create additional independent tasks. To reuse the local pinned CodeBERT cache, set `HF_HOME=/tmp/apt-fingerprint-ml-hf` and `HF_HUB_OFFLINE=1` when launching the script; the result JSON records the exact model revision and truncation audit.

Run the source-label panels from the repository root, then run the separate source-only neural transfer panel:

```sh
HF_HOME=/tmp/apt-fingerprint-ml-hf HF_HUB_OFFLINE=1 uv run --isolated --no-project --python 3.13 --with numpy==2.5.5 --with scipy --with scikit-learn==1.9.1 --with torch==2.15.0 --with transformers==5.26.0 python research/experiments/fingerprint_methods_20261206/run_recognition.py
uv run --isolated --no-project --python 3.13 --with numpy==2.5.5 --with scipy --with scikit-learn==1.9.1 --with torch==2.15.0 --with transformers==5.26.0 python research/experiments/fingerprint_methods_20261206/run_neural_transfer.py
uv run --isolated --no-project --python 3.13 --with numpy==2.5.5 --with scipy --with scikit-learn==1.9.1 --with torch==2.15.0 python research/experiments/fingerprint_methods_20261206/run_bs_extension.py
```

The second command adds BiGRU and Transformer transfer scores to `recognition_results.json` and writes `neural_transfer_predictions.csv.gz`. The third command writes the matched B/S extension comparisons to `bs_extension_results.json` and `bs_extension_predictions.csv.gz` under the recognition results directory. The recorded environment used Python 3.13.3, NumPy 2.5.5, scikit-learn 1.9.1, PyTorch 2.15.0, and MPS.
