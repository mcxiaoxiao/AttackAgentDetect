"""Refine the selected 12-dimension profile against factorial hierarchy margins."""

from itertools import combinations
from pathlib import Path
import hashlib
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from research.experiments.bst_dimension_selection import full_table2_rerun as rerun
from research.experiments.bst_dimension_selection.ait_s12_followup import factorial_record
from research.experiments.bst_dimension_selection.paper_config import LEGACY_IDS
from research.experiments.bst_dimension_selection.run import write_json


OUT = ROOT / "research/results/bst_table2_fullrerun_20261130/hierarchy_refinement"
LEARNER = "compact-auto"
ANCHOR = tuple(LEGACY_IDS)


def candidates():
    available = tuple(rerun.ALL)
    optional = tuple(item for item in available if item not in ANCHOR)
    rows = [(tuple(item for item in ANCHOR if item != removed), f"drop_{removed}")
            for removed in ANCHOR]
    rows.extend((ANCHOR + (added,), f"add_{added}") for added in optional)
    ordered = [(tuple(item for item in available if item in set(ids)), name)
               for ids, name in rows]
    return [(ids, name) for ids, name in ordered
            if 10 <= len(ids) <= 20
            and all(any(item.startswith(block) for item in ids) for block in "BST")]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rerun.LEARNER = LEARNER
    profiles = candidates()
    runner = rerun.Runner()
    specs = []
    for ids, _ in profiles:
        for dataset_name, blocks in (("cth", "BS"), ("ait", "BST")):
            for size in range(len(blocks) + 1):
                for chosen in combinations(blocks, size):
                    arm_ids = tuple(item for item in ids if item[0] in chosen)
                    specs.append((dataset_name, arm_ids, "B" in chosen, LEARNER))
    runner.evaluate_many(specs, draws=rerun.SCREEN_DRAWS,
                         label="20-draw hierarchy refinement screen")

    records = []
    for ids, name in profiles:
        row = factorial_record(runner, ids, LEARNER)
        row["profile_name"] = name
        records.append(row)
        print(name, "margin", round(row["minimum_factorial_margin"] * 100, 3),
              "gates", row["passes_factorial_gates"], flush=True)
    records.sort(key=lambda row: (
        not row["passes_factorial_gates"]["all"],
        -row["minimum_factorial_margin"], row["dimension_count"], row["ids"],
    ))
    source_hashes = {
        relative: hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        for relative in (
            "attackagent/bst.py",
            "research/experiments/bst_dimension_selection/evaluate.py",
            "research/experiments/bst_dimension_selection/full_table2_rerun.py",
            "research/experiments/bst_dimension_selection/hierarchy_refinement_followup.py",
        )
    }
    write_json(OUT / "screen_20draw.json", {
        "description": "One-at-a-time removal and opt-in addition screen around the 12-dimension profile; factorial gates include positive single-block gains, pair-over-single gains, and full-over-pair gains on both metrics.",
        "anchor_ids": list(ANCHOR),
        "learner": LEARNER,
        "screen_draws": rerun.SCREEN_DRAWS,
        "rejection_budget": rerun.REJECTION_BUDGET,
        "candidate_count": len(records),
        "profiles": records,
        "provenance_sha256": source_hashes,
    })

    finalists = records[:5]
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
        result["profile_name"] = row["profile_name"]
        confirmed.append(result)
    write_json(OUT / "confirmation_100draw.json", {
        "description": "100-draw Monte Carlo precision confirmation on the same task folds; feature masks were screened on 20 draws, so confirmation is not an independent test set.",
        "draws": rerun.CONFIRM_DRAWS,
        "learner": LEARNER,
        "profiles": confirmed,
        "provenance_sha256": source_hashes,
    })
    passed = [row for row in confirmed if row["passes_factorial_gates"]["all"]]
    print("100-draw gate pass:", ", ".join(row["profile_name"] for row in passed)
          if passed else "none", flush=True)


if __name__ == "__main__":
    main()
