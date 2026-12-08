#!/usr/bin/env python3
"""Export a deterministic held-out snapshot-retrieval explanation."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from research.experiments.behavioral_fingerprint_v2.command_categories import CATEGORY_LIST

import run_snapshot_retrieval_bst as snapshot

ROOT = Path(__file__).resolve().parents[3]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--source", type=Path, required=True)
parser.add_argument("--out", type=Path, default=ROOT / "research/results/matched_fingerprint_v2/snapshot_retrieval_bst_20261111")
parser.add_argument("--manifest-verified-source", action="store_true")
args = parser.parse_args()
OUT = args.out
SOURCE = args.source
experiments = ROOT / "research/experiments"
nyu = snapshot.load(experiments / "matched_fingerprint_v2/run_independent_nyu_agent.py", "nyu_case")
runner = snapshot.load(experiments / "matched_fingerprint_v1/run.py", "runner_case")
manifest = json.loads(nyu.MANIFEST_PATH.read_text())
if args.manifest_verified_source:
    # load_external verifies each frozen file and normalized sequence hash.
    nyu.AUDIT.repository_revision = lambda source: manifest["source_revision"]
rows, _ = nyu.load_external(SOURCE)
snapshots = sorted({row["source_submission"] for row in rows})
tasks = {t["task"] for t in manifest["eligible_tasks"] if len(t["traces"]) == 4}
order = sorted(tasks, key=snapshot.fold_order)
folds = {task: i % 3 for i, task in enumerate(order)}
rows = [row for row in rows if row["task"] in tasks]
by_task = {}
for i, row in enumerate(rows):
    by_task.setdefault(row["task"], {})[row["source_submission"]] = i
fold = 0
fit = sorted(task for task in by_task if folds[task] != fold)
test = sorted(task for task in by_task if folds[task] == fold)
profiles = runner.profile_cache(rows, minimum=2)
train_idx = [idx for task in fit for idx in by_task[task].values()]
features = runner.Features(rows, train_idx, profiles, 4, "mean_std")
features.train_idx = train_idx
lengths = np.array([len(row["commands"]) for row in rows])
train = snapshot.matrices(features, lengths, by_task, fit, snapshots)
outer = snapshot.matrices(features, lengths, by_task, test, snapshots)
baseline = snapshot.rank_fit(train["e_length"], outer["e_length"], "e_length", len(fit))
scaler = StandardScaler().fit(train["e_length_bs"])
x = scaler.transform(train["e_length_bs"])
v = scaler.transform(outer["e_length_bs"])
x[:, 4:] *= 0.5
v[:, 4:] *= 0.5
grid = x.reshape(-1, 4, 4, x.shape[-1])
pos = grid[:, np.eye(4, dtype=bool), :].reshape(-1, 4, 1, x.shape[-1])
neg = grid[:, ~np.eye(4, dtype=bool), :].reshape(-1, 4, 3, x.shape[-1])
diff = (pos - neg).reshape(-1, x.shape[1])
y = np.repeat([True, False], len(diff))
model = LogisticRegression(C=0.1, fit_intercept=False, max_iter=1000)
model.fit(np.concatenate([diff, -diff]), y,
          sample_weight=np.full(len(y), len(fit) * 4 / len(y)))
scores = model.decision_function(v).reshape(-1, 4, 4)
# The first ordered distinct task pair and first snapshot are selected by ID.
pair_index, query_slot = 0, 0
offset = pair_index * 16 + query_slot * 4
contributions = v[offset:offset + 4] * model.coef_[0]
assert np.allclose(contributions.sum(axis=1), scores[pair_index, query_slot])
candidate = []
for i, name in enumerate(snapshots):
    row = contributions[i]
    candidate.append({
        "submission": name,
        "same_submission": i == query_slot,
        "baseline_score": float(baseline[pair_index, query_slot, i]),
        "score": float(scores[pair_index, query_slot, i]),
        "baseline_contribution": float(row[:4].sum()),
        "local_behavior_contribution": float(row[4:20].sum() + row[36] + row[37:45].sum()),
        "sequence_contribution": float(row[20:36].sum() + row[45:].sum()),
        "revisit_S2_contribution": float(row[22:24].sum()),
        "bigram_reuse_S6_contribution": float(row[30:32].sum()),
        "trigram_reuse_S7_contribution": float(row[32:34].sum()),
        "category_composition_contributions": {
            name: float(value) for name, value in zip(CATEGORY_LIST, row[37:45])
        },
    })
result = {
    "selection": "fold 0; first sorted distinct task pair; first sorted submission",
    "fold": fold,
    "query_task": test[0],
    "candidate_task": test[1],
    "query_submission": snapshots[query_slot],
    "candidate_scores": candidate,
    "interpretation": "Contributions are fitted model score components, not causal effects.",
}
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "explanation_case.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
