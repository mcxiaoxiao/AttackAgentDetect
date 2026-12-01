"""Test blockwise residual score fusion on the leading B/S/T profiles."""

from itertools import combinations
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


OUT = ROOT / "research/results/bst_table2_fullrerun_20261130/ait_late_fusion_followup"
LEARNERS = ("late0.25", "late0.5", "late")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    all_profiles = profile_variants("S12")
    profiles = {name: ids for name, ids in all_profiles.items()
                if name.endswith("keep_s11")}
    runner = rerun.Runner()
    records = []
    for learner in LEARNERS:
        rerun.LEARNER = learner
        specs = []
        for profile in profiles.values():
            for dataset_name, blocks in (("cth", "BS"), ("ait", "BST")):
                for size in range(len(blocks) + 1):
                    for chosen in combinations(blocks, size):
                        specs.append((dataset_name, selected_ids(profile, chosen),
                                      "B" in chosen, learner))
        runner.evaluate_many(specs, draws=rerun.SCREEN_DRAWS,
                             label=f"{learner} blockwise fusion")
        for name, profile in profiles.items():
            row = factorial_record(runner, profile, learner)
            row["profile_name"] = name
            records.append(row)
            print(learner, name, "minimum margin", round(row["minimum_factorial_margin"] * 100, 3),
                  "gates", row["passes_factorial_gates"], flush=True)
    records.sort(key=lambda row: (
        not row["passes_factorial_gates"]["all"],
        -row["minimum_factorial_margin"], row["dimension_count"],
        row["learner"], row["profile_name"],
    ))
    write_json(OUT / "screen_20draw.json", {
        "method": "Baseline logit plus fixed-weight sum of independently trained block residual logits",
        "learners": list(LEARNERS), "draws": rerun.SCREEN_DRAWS,
        "rejection_budget": rerun.REJECTION_BUDGET,
        "profiles": records,
    })
    finalists = records[:2]
    confirmation = []
    for final in finalists:
        rerun.LEARNER = final["learner"]
        rerun.OUT = OUT
        candidate = {"ids": final["ids"], "dimension_count": final["dimension_count"],
                     "screening_minimum_gate_margin": final["minimum_factorial_margin"],
                     "block_counts": {block: sum(item.startswith(block) for item in final["ids"])
                                      for block in "BST"}}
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
    print("Late-fusion selected:",
          "+".join(passing[0]["ids"]) if passing else "none passed all CTH/AIT gates",
          flush=True)


if __name__ == "__main__":
    main()
