"""Evaluate Baseline-residualized exact-command bigram similarity on AIT/CTH."""

from itertools import combinations
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from research.experiments.bst_dimension_selection import full_table2_rerun as rerun
from research.experiments.bst_dimension_selection.ait_s12_followup import (
    factorial_record, profile_variants, selected_ids,
)
from research.experiments.bst_dimension_selection.run import write_json


OUT = ROOT / "research/results/bst_table2_fullrerun_20261130/ait_s13_followup"
LEARNER = "compact-c0.02"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    variants = profile_variants("S13")
    runner = rerun.Runner()
    rerun.LEARNER = LEARNER
    specs = []
    for profile in variants.values():
        for dataset_name, blocks in (("cth", "BS"), ("ait", "BST")):
            for size in range(len(blocks) + 1):
                for chosen in combinations(blocks, size):
                    specs.append((dataset_name, selected_ids(profile, chosen),
                                  "B" in chosen, LEARNER))
    runner.evaluate_many(specs, draws=rerun.SCREEN_DRAWS,
                         label="S13 residual-signature factorial screen")

    records = []
    for name, profile in variants.items():
        row = factorial_record(runner, profile, LEARNER)
        row["profile_name"] = name
        records.append(row)
        print(name, "minimum margin", round(row["minimum_factorial_margin"] * 100, 3),
              "gates", row["passes_factorial_gates"], flush=True)
    records.sort(key=lambda row: (
        not row["passes_factorial_gates"]["all"],
        -row["minimum_factorial_margin"], row["dimension_count"], row["profile_name"],
    ))
    hashes = {}
    for relative in (
        "attackagent/bst.py", "attackagent/fingerprint_v2.py",
        "research/experiments/bst_dimension_selection/evaluate.py",
        "research/experiments/bst_dimension_selection/ait_s13_followup.py",
    ):
        hashes[relative] = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
    write_json(OUT / "screen_20draw.json", {
        "candidate_feature": "S13 baseline-residualized command-bigram TF-IDF similarity",
        "description": "Subtract the training-fold linear prediction from command-bigram similarity using only command-unigram and action-bigram Baseline similarities; no labels are used in this projection.",
        "learner": LEARNER, "draws": rerun.SCREEN_DRAWS,
        "rejection_budget": rerun.REJECTION_BUDGET,
        "selection_basis": "Top-1 and top-4 profiles from the prior compact screen; keep S11, add S13, or replace S11 with S13",
        "provenance_sha256": hashes,
        "profiles": records,
    })

    overall = records[:1]
    with_s13 = next((row for row in records if "S13" in row["ids"]), None)
    finalists = overall + ([with_s13] if with_s13 and with_s13 not in overall else [])
    confirmation = []
    for final in finalists:
        rerun.LEARNER = final["learner"]
        rerun.OUT = OUT
        candidate = {
            "ids": final["ids"], "dimension_count": final["dimension_count"],
            "screening_minimum_gate_margin": final["minimum_factorial_margin"],
            "block_counts": {block: sum(item.startswith(block) for item in final["ids"])
                             for block in "BST"},
        }
        row = rerun.confirm(runner, [candidate])[0]
        row["learner"] = final["learner"]
        row["profile_name"] = final["profile_name"]
        confirmation.append(row)
    write_json(OUT / "confirmation_100draw.json", {
        "description": "Monte Carlo precision confirmation on the same task folds; not an independent test set",
        "draws": rerun.CONFIRM_DRAWS,
        "profiles": confirmation,
    })
    passing = [row for row in confirmation if row["passes_factorial_gates"]["all"]]
    print("S13 follow-up selected:",
          "+".join(passing[0]["ids"]) if passing else "none passed all CTH/AIT gates",
          flush=True)


if __name__ == "__main__":
    main()
