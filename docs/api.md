# Python API and measurement schema

The public schema is `bst-3`. Public IDs are versioned. Pin `schema_version="bst-1"` or `"bst-2"` to reproduce their previous mappings.

| Public ID | Legacy ID | Measurement | Default | Representation |
| --- | --- | --- | --- | --- |
| B1 | B2 | Command-name entropy | yes | window_scalar |
| B2 | B7 | Mapped action-bigram repetition | yes | window_scalar |
| B3 | B4 | Adjacent action-switch share | yes | window_scalar |
| B4 | B5 | Next-action conditional entropy | yes | window_scalar |
| B5 | B1 | Distinct command share | optional | window_scalar |
| B6 | B3 | Dominant-command share | optional | window_scalar |
| B7 | B6 | Longest same-action run share | optional | window_scalar |
| B8 | B8 | Adjacent identical-command share | optional | window_scalar |
| B9 | B9 | Action-category entropy | optional | window_scalar |
| S1 | S1 | First-seen command share | yes | window_scalar |
| S2 | S6 | Command-bigram reuse share | yes | window_scalar |
| S3 | S7 | Command-trigram reuse share | yes | window_scalar |
| S4 | S8 | Preceding-window action distribution divergence | yes | window_scalar |
| S5 | S9 | Action-trigram reuse share | yes | window_scalar |
| S6 | S11 | Command-trigram TF-IDF signature | yes | command_trigram_tfidf_signature |
| S7 | S2 | Long-revisit share | optional | window_scalar |
| S8 | S3 | Normalized log revisit span | optional | window_scalar |
| S9 | S4 | Three-action A-B-A return share | optional | window_scalar |
| S10 | S5 | Four-action first-to-last return share | optional | window_scalar |
| S11 | S10 | Action-trigram TF-IDF signature | optional | action_trigram_tfidf_signature |
| S12 | S12 | Command-bigram TF-IDF signature | optional | command_bigram_tfidf_signature |
| S13 | S13 | Baseline-residualized command-bigram TF-IDF signature | optional | baseline_residualized_command_bigram_tfidf_signature |
| S14 | S14 | Action-category order signature | optional | action_order_lcs_signature |
| T1 | T3 | Launch-gap burstiness | yes | window_scalar |
| T2 | T9 | Repeat-versus-switch launch-gap contrast | yes | window_scalar |
| T3 | T1 | Median log launch gap | yes | window_scalar |
| T4 | T10 | Relative repeat-versus-switch launch-gap contrast | yes | window_scalar |
| T5 | T2 | Log launch-gap interquartile range | optional | window_scalar |
| T6 | T4 | Launch gaps of at most one second | optional | window_scalar |
| T7 | T5 | Launch gaps of at least ten seconds | optional | window_scalar |
| T8 | T6 | Lag-one log launch-gap correlation | optional | window_scalar |
| T9 | T7 | Median log event duration | optional | window_scalar |
| T10 | T8 | Median log idle interval | optional | window_scalar |

## Extraction

```python
import json
from attackagent import extract_bst

p = extract_bst(["ls", "cat", "pwd", "ls"], extra_dimensions="all")
print(p.columns)
print(p.summary())
print(json.dumps(p.to_dict(), allow_nan=False))
```

Extraction defaults to the first 128 events, eight events per window, and at least four events in a retained window. Set `min_window_events=2` for the CTH retrieval convention. Actions are mapped from executable names when omitted. Input commands are executable names in event order. Timing is in seconds, aligned one-to-one with commands. Use `None` for unavailable times. Nonfinite times and negative durations are rejected. Decreasing timestamps preserve order and yield missing gaps under the legacy extraction rule.

Arrays use NaN for unavailable measurements. JSON uses null. No valid window gives `blocks=None` and an audit reason. The summary uses finite windows, population standard deviation and OLS trend over normalized window positions. One window has an unavailable trend. S6 and the other pairwise signatures live in `signatures`, outside the scalar matrices.

## Pair scorers

```python
from attackagent import BSTPairScorer, BSTTrace

traces = [BSTTrace(("ls", "cat", "pwd", "ls")),
          BSTTrace(("ls", "pwd", "cat", "ls")),
          BSTTrace(("curl", "wget", "curl", "wget"))]
pairs = [(0, 1), (0, 2), (1, 2)]
model = BSTPairScorer(configuration="six").fit(traces, pairs, [1, 0, 0])
print(model.predict_pairs(traces, pairs))
print(model.rank(traces[0], traces[1:]))
```

`two` learns the command-unigram/bigram cosine and action-bigram cosine. `six` adds absolute difference and mean of log lengths, command Jaccard, and command-trigram TF-IDF cosine. `full` adds nine B/S scalar differences, or thirteen with `use_timing=True`. Each scalar averages absolute differences between standardized mean, SD and trend. This gives 15 or 19 full inputs.

TF-IDF vocabularies, median imputation, scalar scaling, pair scaling and LR are fitted on supplied training inputs. Training pairs need labels 0 and 1. Optional `sample_weight` gives each pair a positive weight. `feature_names_` names columns from `transform_pairs`. Shared six-input features and fallback flags match across configurations trained on the same data.

Each required B/S(/T) block must have an observed mean on both traces. Missing pairs receive the fixed equal-weight cosine score. `rank` applies fixed scoring to the entire candidate gallery if any pair is missing, matching the manuscript fallback rule. Its output is `(candidate_index, score)` in descending order with stable ties.

The API supplies a trainable compact scorer. For the paper, use the research evaluator with its fixed folds, weights, gallery manifests, inner C selection and separate cutoff calibration. The package ships no pretrained model or operational threshold. Optional S11–S14 signatures are available as tokens. Pairwise residualization and LCS evaluation for optional features remain in the research evaluator.

## CLI

`python -m attackagent` and `attackagent` expose the same CLI. `--version` prints the release version. `dimensions` lists all IDs and `extract` accepts JSONL objects with `schema_version`, `trace_id`, `commands` and optional aligned `actions`, `timestamps`, `durations`. Output is JSON on stdout or JSONL with `--output`. `normalize`, `rank`, `detect` and `methods` retain their existing JSONL forms.

The legacy `rank_candidates` API uses binary command or action-bigram cosine. Its 0.2.0 scores are L2 normalized into [0, 1]. This corrects the previous unnormalized overlap calculation and can change mode-adjusted ranking. It is a separate API from the manuscript compact scorer.
