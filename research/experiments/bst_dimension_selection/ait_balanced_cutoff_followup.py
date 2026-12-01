"""Retest leading factorial profiles with training-fold BA calibration."""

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
OUT = ROOT / "research/results/bst_table2_fullrerun_20261130/ait_balanced_cutoff_followup"
LEARNER = "compact-c0.02"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rerun.LEARNER = LEARNER
    source_rows = json.loads(SOURCE.read_text())["profiles"]
    profiles = []
    seen = set()
    for row in source_rows:
        ids = tuple(row["ids"])
        if ids not in seen and 10 <= len(ids) <= 20:
            profiles.append(ids)
            seen.add(ids)
        if len(profiles) == 8:
            break

    runner = rerun.Runner(cutoff_policy="balanced_accuracy")
    specs = []
    for profile in profiles:
        for dataset_name, blocks in (("cth", "BS"), ("ait", "BST")):
            for size in range(len(blocks) + 1):
                for chosen in combinations(blocks, size):
                    specs.append((dataset_name, selected_ids(profile, chosen),
                                  "B" in chosen, LEARNER))
    runner.evaluate_many(specs, draws=rerun.SCREEN_DRAWS,
                         label="BA-calibrated factorial profile screen")

    rows = []
    for profile in profiles:
        row = factorial_record(runner, profile, LEARNER)
        rows.append(row)
        print("+".join(profile), "minimum margin",
              round(row["minimum_factorial_margin"] * 100, 3),
              "gates", row["passes_factorial_gates"], flush=True)
    rows.sort(key=lambda row: (
        not row["passes_factorial_gates"]["all"],
        -row["minimum_factorial_margin"], row["dimension_count"], row["ids"],
    ))
    write_json(OUT / "screen_20draw.json", {
        "method": "Within the training tasks, choose each augmented arm's score cutoff to maximize task-macro BA, subject to the same FMR and no-match limits used by the guarded protocol.",
        "baseline": "unchanged command-unigram/action-bigram TF-IDF cosine with its original training-fold cutoff",
        "learner": LEARNER,
        "cutoff_policy": "balanced_accuracy",
        "draws": rerun.SCREEN_DRAWS,
        "rejection_budget": rerun.REJECTION_BUDGET,
        "profiles": rows,
        "provenance_sha256": {
            relative: hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
            for relative in (
                "research/experiments/bst_dimension_selection/evaluate.py",
                "research/experiments/bst_dimension_selection/full_table2_rerun.py",
                "research/experiments/bst_dimension_selection/ait_balanced_cutoff_followup.py",
            )
        },
    })

    finalists = rows[:3]
    confirmed = []
    for row in finalists:
        candidate = {
            "ids": row["ids"],
            "dimension_count": row["dimension_count"],
            "screening_minimum_gate_margin": row["minimum_factorial_margin"],
            "block_counts": {block: sum(item.startswith(block) for item in row["ids"])
                             for block in "BST"},
        }
        result = rerun.confirm(runner, [candidate])[0]
        result["learner"] = LEARNER
        result["cutoff_policy"] = "balanced_accuracy"
        confirmed.append(result)
    write_json(OUT / "confirmation_100draw.json", {
        "description": "100-draw Monte Carlo precision confirmation on the same task folds; not an independent test set",
        "draws": rerun.CONFIRM_DRAWS,
        "cutoff_policy": "balanced_accuracy",
        "profiles": confirmed,
    })
    passing = [row for row in confirmed if row["passes_factorial_gates"]["all"]]
    print("BA cutoff follow-up:",
          "; ".join("+".join(row["ids"]) for row in passing)
          if passing else "no shared CTH/AIT profile passed all gates", flush=True)


if __name__ == "__main__":
    main()
