"""Measure each candidate against the selected compact B/S/T profile."""

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from attackagent.bst import BST_DIMENSIONS
from research.experiments.bst_dimension_selection.full_table2_rerun import Runner
from research.experiments.bst_dimension_selection.paper_config import (
    LEGACY_IDS, PRIMARY_LEARNER, REJECTION_BUDGET,
)
from research.experiments.bst_dimension_selection.run import write_json

RESULTS = ROOT / "research/results/bst_selected_paper"
OUTPUT = RESULTS / "feature_contributions.json"
DRAWS = 20


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    runner = Runner()
    selected = tuple(LEGACY_IDS)
    specs = []
    comparisons = {}
    for dataset_name, dataset in runner.datasets.items():
        available = tuple(item for item in dataset.available)
        for item in available:
            included = item in selected
            changed = tuple(value for value in selected if value != item) if included else selected + (item,)
            b_aux = any(value.startswith("B") for value in changed)
            specs.append((dataset_name, changed, b_aux, PRIMARY_LEARNER))
            comparisons[dataset_name, item] = (changed, included)
    runner.evaluate_many(specs, draws=DRAWS, label="selected-profile feature effects")

    contributions = {}
    for dimension in BST_DIMENSIONS:
        item = dimension.legacy_id
        changed_ids = tuple(value for value in selected if value != item) if item in selected else selected + (item,)
        row = {"status": "default" if item in selected else "opt_in",
               "direction": "selected_minus_without" if item in selected else "with_optional_minus_selected",
               "comparison_ids": list(changed_ids),
               "deltas_20": {}}
        for dataset_name, dataset in runner.datasets.items():
            if item not in dataset.available:
                row["deltas_20"][dataset_name] = None
                continue
            changed, included = comparisons[dataset_name, item]
            b_aux = any(value.startswith("B") for value in changed)
            base = runner.get(dataset_name, selected,
                              b_aux=any(value.startswith("B") for value in selected),
                              draws=DRAWS, learner=PRIMARY_LEARNER)
            alternative = runner.get(dataset_name, changed, b_aux=b_aux,
                                     draws=DRAWS, learner=PRIMARY_LEARNER)
            left, right = (base, alternative) if included else (alternative, base)
            row["deltas_20"][dataset_name] = {
                metric: left[metric] - right[metric]
                for metric in ("hit1", "ba", "fmr", "fsr", "no_match_accept", "ha_outrank")
            }
        contributions[item] = row
        print(item, row["status"], {
            name: None if effects is None else round(effects["hit1"] * 100, 2)
            for name, effects in row["deltas_20"].items()
        }, flush=True)

    write_json(OUTPUT, {
        "selected": list(selected), "public_ids": [d.id for d in BST_DIMENSIONS if d.enabled_by_default],
        "learner": PRIMARY_LEARNER, "draws_per_query": DRAWS,
        "rejection_budget_fraction": REJECTION_BUDGET,
        "definition": "Default: selected profile minus profile with that measurement removed. Opt-in: selected profile plus the measurement minus selected profile.",
        "provenance_sha256": {
            "evaluator": hashlib.sha256((ROOT / "research/experiments/bst_dimension_selection/evaluate.py").read_bytes()).hexdigest(),
            "script": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
        "contributions": contributions,
    })


if __name__ == "__main__":
    main()
