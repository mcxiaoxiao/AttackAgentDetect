"""Screen action-order and normalized timing candidates on the AIT profile."""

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


SOURCE = ROOT / "research/results/bst_table2_fullrerun_20261130/ait_specific/compact/screened_profiles.json"
OUT = ROOT / "research/results/bst_table2_fullrerun_20261130/ait_order_time_followup"
LEARNER = "compact-c0.02"


def make_profiles():
    prior = json.loads(SOURCE.read_text())
    if len(prior) < 4:
        raise RuntimeError("Prior compact screen must contain at least four profiles")
    profiles = {}
    for rank in (1, 4):
        ids = tuple(prior[rank - 1]["ids"])
        profiles[f"profile{rank}_control"] = ids
        profiles[f"profile{rank}_add_S14"] = ids + ("S14",)
        profiles[f"profile{rank}_replace_S11_with_S14"] = tuple(
            "S14" if item == "S11" else item for item in ids
        )
        profiles[f"profile{rank}_add_T10"] = ids + ("T10",)
        profiles[f"profile{rank}_replace_T9_with_T10"] = tuple(
            "T10" if item == "T9" else item for item in ids
        )
        profiles[f"profile{rank}_add_S14_T10"] = ids + ("S14", "T10")
    return profiles


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    profiles = make_profiles()
    rerun.LEARNER = LEARNER
    runner = rerun.Runner()
    specs = []
    for profile in profiles.values():
        for dataset_name, blocks in (("cth", "BS"), ("ait", "BST")):
            for size in range(len(blocks) + 1):
                for chosen in combinations(blocks, size):
                    specs.append((dataset_name, selected_ids(profile, chosen),
                                  "B" in chosen, LEARNER))
    runner.evaluate_many(specs, draws=rerun.SCREEN_DRAWS,
                         label="AIT action-order and normalized-time candidates")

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
    hashes = {}
    for relative in (
        "attackagent/fingerprint_v2.py", "attackagent/bst.py",
        "research/experiments/bst_dimension_selection/evaluate.py",
        "research/experiments/bst_dimension_selection/ait_order_time_followup.py",
    ):
        hashes[relative] = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
    write_json(OUT / "screen_20draw.json", {
        "candidates": {
            "S14": "normalized longest-common-subsequence similarity over observed action categories",
            "T10": "repeat-versus-switch median log-gap contrast divided by one plus the trace median log gap",
        },
        "learner": LEARNER, "draws": rerun.SCREEN_DRAWS,
        "rejection_budget": rerun.REJECTION_BUDGET,
        "selection_basis": "Top-1 and top-4 profiles from the prior compact screen; add or substitute one or both candidates",
        "provenance_sha256": hashes, "profiles": rows,
    })

    finalists = rows[:3]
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
    print("AIT order/time follow-up:",
          "+".join(passing[0]["ids"]) if passing else "none passed all CTH/AIT gates",
          flush=True)


if __name__ == "__main__":
    main()
