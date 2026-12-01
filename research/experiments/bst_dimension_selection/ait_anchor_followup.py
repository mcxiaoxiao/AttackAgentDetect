"""Evaluate a Baseline-offset residual scorer on the leading AIT profiles."""

from itertools import combinations
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from research.experiments.bst_dimension_selection import full_table2_rerun as rerun
from research.experiments.bst_dimension_selection.ait_order_time_followup import make_profiles
from research.experiments.bst_dimension_selection.ait_s12_followup import (
    factorial_record, selected_ids,
)
from research.experiments.bst_dimension_selection.run import write_json


OUT = ROOT / "research/results/bst_table2_fullrerun_20261130/ait_anchor_followup"
LEARNER = "anchor"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # The top-four profile had the strongest prior shared-gate margin.
    profiles = {name: ids for name, ids in make_profiles().items()
                if name.startswith("profile4_")}
    runner = rerun.Runner()
    rerun.LEARNER = LEARNER
    specs = []
    for profile in profiles.values():
        for dataset_name, blocks in (("cth", "BS"), ("ait", "BST")):
            for size in range(len(blocks) + 1):
                for chosen in combinations(blocks, size):
                    specs.append((dataset_name, selected_ids(profile, chosen),
                                  "B" in chosen, LEARNER))
    runner.evaluate_many(specs, draws=rerun.SCREEN_DRAWS,
                         label="Baseline-offset residual scorer")

    rows = []
    for name, profile in profiles.items():
        row = factorial_record(runner, profile, LEARNER)
        row["profile_name"] = name
        rows.append(row)
        print(name, "minimum margin",
              round(row["minimum_factorial_margin"] * 100, 3),
              "gates", row["passes_factorial_gates"], flush=True)
    rows.sort(key=lambda row: (
        not row["passes_factorial_gates"]["all"],
        -row["minimum_factorial_margin"], row["dimension_count"], row["profile_name"],
    ))
    write_json(OUT / "screen_20draw.json", {
        "method": "Training-task weighted logistic residuals added to fixed Baseline log odds",
        "learner": LEARNER, "draws": rerun.SCREEN_DRAWS,
        "rejection_budget": rerun.REJECTION_BUDGET, "profiles": rows,
    })

    finalists = rows[:2]
    confirmed = []
    for final in finalists:
        candidate = {
            "ids": final["ids"], "dimension_count": final["dimension_count"],
            "screening_minimum_gate_margin": final["minimum_factorial_margin"],
            "block_counts": {block: sum(item.startswith(block) for item in final["ids"])
                             for block in "BST"},
        }
        record = rerun.confirm(runner, [candidate])[0]
        record["learner"] = LEARNER
        record["profile_name"] = final["profile_name"]
        confirmed.append(record)
    write_json(OUT / "confirmation_100draw.json", {
        "description": "Monte Carlo precision confirmation on the same task folds; not an independent test set",
        "draws": rerun.CONFIRM_DRAWS, "profiles": confirmed,
    })
    passing = [item for item in confirmed if item["passes_factorial_gates"]["all"]]
    print("Baseline-offset follow-up:",
          "+".join(passing[0]["ids"]) if passing else "none passed all CTH/AIT gates",
          flush=True)


if __name__ == "__main__":
    main()
