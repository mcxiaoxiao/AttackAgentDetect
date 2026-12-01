"""Tune compact-readout regularization on the leading joint Table 2 mask."""

from itertools import combinations
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from research.experiments.bst_dimension_selection import full_table2_rerun as rerun
from research.experiments.bst_dimension_selection.ait_s12_followup import (
    factorial_record, selected_ids,
)
from research.experiments.bst_dimension_selection.run import write_json


SOURCE = ROOT / "research/results/bst_table2_fullrerun_20261130/compact_c02_table2_search/screen_20draw.json"
OUT = ROOT / "research/results/bst_table2_fullrerun_20261130/ait_profile_regularization_sweep"
LEARNERS = ("compact-c0.01", "compact-c0.02", "compact-c0.03",
            "compact-c0.05", "compact-c0.1", "compact-c0.5", "compact-c1")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    profile = tuple(json.loads(SOURCE.read_text())["profiles"][0]["ids"])
    runner = rerun.Runner()
    specs = []
    for learner in LEARNERS:
        for dataset_name, blocks in (("cth", "BS"), ("ait", "BST")):
            for size in range(len(blocks) + 1):
                for chosen in combinations(blocks, size):
                    specs.append((dataset_name, selected_ids(profile, chosen),
                                  "B" in chosen, learner))
    runner.evaluate_many(specs, draws=rerun.SCREEN_DRAWS,
                         label="AIT leading-profile regularization sweep")
    rows = []
    for learner in LEARNERS:
        row = factorial_record(runner, profile, learner)
        row["profile_name"] = "+".join(profile)
        rows.append(row)
        print(learner, "minimum margin",
              round(row["minimum_factorial_margin"] * 100, 3),
              "gates", row["passes_factorial_gates"], flush=True)
    rows.sort(key=lambda row: (
        not row["passes_factorial_gates"]["all"],
        -row["minimum_factorial_margin"], row["learner"],
    ))
    write_json(OUT / "screen_20draw.json", {
        "profile_ids": list(profile), "learners": list(LEARNERS),
        "draws": rerun.SCREEN_DRAWS, "rejection_budget": rerun.REJECTION_BUDGET,
        "provenance_sha256": {
            "evaluator": hashlib.sha256(
                (ROOT / "research/experiments/bst_dimension_selection/evaluate.py").read_bytes()
            ).hexdigest(),
            "script": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
        "profiles": rows,
    })

    confirmed = []
    for final in rows[:3]:
        rerun.LEARNER = final["learner"]
        candidate = {
            "ids": list(profile), "dimension_count": len(profile),
            "screening_minimum_gate_margin": final["minimum_factorial_margin"],
            "learner": final["learner"],
            "block_counts": {block: sum(item.startswith(block) for item in profile)
                             for block in "BST"},
        }
        record = rerun.confirm(runner, [candidate])[0]
        record["learner"] = final["learner"]
        confirmed.append(record)
    write_json(OUT / "confirmation_100draw.json", {
        "description": "Monte Carlo precision confirmation on the same task folds; not an independent test set",
        "draws": rerun.CONFIRM_DRAWS, "profiles": confirmed,
    })
    passing = [row for row in confirmed if row["passes_factorial_gates"]["all"]]
    print("Regularization sweep:",
          "; ".join(row["learner"] for row in passing)
          if passing else "no compact regularization passed all CTH/AIT gates",
          flush=True)


if __name__ == "__main__":
    main()
