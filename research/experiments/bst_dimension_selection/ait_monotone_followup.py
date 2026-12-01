"""Screen monotone pair readouts on the leading compact Table 2 profiles."""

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
OUT = ROOT / "research/results/bst_table2_fullrerun_20261130/ait_monotone_followup"
LEARNERS = ("compact-c0.02", "mono-c0.01", "mono-c0.03", "mono-c0.1", "mono-c0.5")


def profile_priority(row):
    factorial = row["factorial"]
    ait = [record["metrics"][metric] - factorial["ait"]["Baseline"]["metrics"][metric]
           for arm, record in factorial["ait"].items() if arm != "Baseline"
           for metric in ("hit1", "ba")]
    cth = [record["metrics"][metric] - factorial["cth"]["Baseline"]["metrics"][metric]
           for arm, record in factorial["cth"].items() if arm != "Baseline"
           for metric in ("hit1", "ba")]
    hierarchy = []
    for dataset_name, pairs in (("cth", (("B", "S"),)),
                                ("ait", (("B", "S"), ("B", "T"), ("S", "T")))):
        arms = factorial[dataset_name]
        for left, right in pairs:
            pair = f"Baseline+{left}+{right}"
            for block in (left, right):
                single = f"Baseline+{block}"
                hierarchy.extend(arms[pair]["metrics"][metric]
                                 - arms[single]["metrics"][metric]
                                 for metric in ("hit1", "ba"))
        if dataset_name == "ait":
            for left, right in pairs:
                pair = f"Baseline+{left}+{right}"
                hierarchy.extend(arms["Baseline+B+S+T"]["metrics"][metric]
                                 - arms[pair]["metrics"][metric]
                                 for metric in ("hit1", "ba"))
    return (-sum(value > 0 for value in ait), -min(ait),
            -sum(value > 0 for value in cth), -min(cth),
            -sum(value > 0 for value in hierarchy), -min(hierarchy),
            row["dimension_count"], row["ids"])


def leading_profiles():
    rows = json.loads(SOURCE.read_text())["profiles"]
    ranked = sorted(rows, key=profile_priority)
    preferred = [row for row in ranked
                 if 10 <= row["dimension_count"] <= 20
                 and all(any(item.startswith(block) for item in row["ids"])
                         for block in "BST")]
    return preferred[:3], ranked


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    profiles, ranking = leading_profiles()
    runner = rerun.Runner()
    rows = []
    specs = []
    for learner in LEARNERS:
        rerun.LEARNER = learner
        for source in profiles:
            ids = tuple(source["ids"])
            for dataset_name, blocks in (("cth", "BS"), ("ait", "BST")):
                for size in range(len(blocks) + 1):
                    for chosen in combinations(blocks, size):
                        specs.append((dataset_name, selected_ids(ids, chosen),
                                      "B" in chosen, learner))
    rerun.LEARNER = LEARNERS[0]
    runner.evaluate_many(specs, draws=rerun.SCREEN_DRAWS,
                         label="AIT monotone readout screen")

    for learner in LEARNERS:
        rerun.LEARNER = learner
        for source in profiles:
            row = factorial_record(runner, tuple(source["ids"]), learner)
            row["profile_name"] = "+".join(source["ids"])
            row["source_profile_priority"] = profile_priority(source)
            row["screened_profile_rank"] = ranking.index(source) + 1
            rows.append(row)
            print(learner, row["profile_name"],
                  "minimum margin", round(row["minimum_factorial_margin"] * 100, 3),
                  "gates", row["passes_factorial_gates"], flush=True)
    rows.sort(key=lambda row: (
        not row["passes_factorial_gates"]["all"],
        *profile_priority(row), row["learner"],
    ))
    hashes = {}
    for relative in (
        "research/experiments/bst_dimension_selection/evaluate.py",
        "research/experiments/bst_dimension_selection/ait_monotone_followup.py",
    ):
        hashes[relative] = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
    write_json(OUT / "screen_20draw.json", {
        "method": "Training-task weighted logistic pair scorer with nonnegative Baseline/signature coefficients and nonpositive scalar-distance coefficients",
        "learners": list(LEARNERS), "draws": rerun.SCREEN_DRAWS,
        "rejection_budget": rerun.REJECTION_BUDGET,
        "profile_screen_basis": "All arms' Hit@1/BA gains over Baseline first; then block-hierarchy margins",
        "screened_profiles": [row["ids"] for row in profiles],
        "provenance_sha256": hashes, "profiles": rows,
    })

    finalists = rows[:3]
    confirmed = []
    for final in finalists:
        rerun.LEARNER = final["learner"]
        candidate = {
            "ids": final["ids"], "dimension_count": final["dimension_count"],
            "screening_minimum_gate_margin": final["minimum_factorial_margin"],
            "learner": final["learner"],
            "block_counts": {block: sum(item.startswith(block) for item in final["ids"])
                             for block in "BST"},
        }
        record = rerun.confirm(runner, [candidate])[0]
        record["learner"] = final["learner"]
        record["profile_name"] = final["profile_name"]
        confirmed.append(record)
    write_json(OUT / "confirmation_100draw.json", {
        "description": "Monte Carlo precision confirmation on the same task folds; not an independent test set",
        "draws": rerun.CONFIRM_DRAWS, "profiles": confirmed,
    })
    passing = [item for item in confirmed if item["passes_factorial_gates"]["all"]]
    print("Monotone scorer follow-up:",
          "; ".join(item["learner"] + ":" + "+".join(item["ids"])
                    for item in passing) or "none passed all CTH/AIT gates",
          flush=True)


if __name__ == "__main__":
    main()
