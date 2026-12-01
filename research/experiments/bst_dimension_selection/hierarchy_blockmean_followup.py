"""Test a low-variance, block-averaged pair scorer on the fixed BST profile."""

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


OUT = ROOT / "research/results/bst_table2_fullrerun_20261130/hierarchy_blockmean"
PROFILE = tuple(LEGACY_IDS)
LEARNERS = (
    "blockavg-c0.01", "blockavg-c0.02", "blockavg-c0.05", "blockavg-c0.1",
    "blockavg-interaction-c0.02", "blockavg-interaction-c0.1",
)


def margin(row):
    f, values = row["factorial"], []

    def delta(dataset, left, right):
        return [f[dataset][left]["metrics"][metric] - f[dataset][right]["metrics"][metric]
                for metric in ("hit1", "ba")]

    for block in "BS":
        values += delta("cth", "Baseline+B+S", "Baseline+" + block)
    for pair in ("B+S", "B+T", "S+T"):
        for block in pair.split("+"):
            values += delta("ait", "Baseline+" + pair, "Baseline+" + block)
    for pair in ("B+S", "B+T", "S+T"):
        values += delta("ait", "Baseline+B+S+T", "Baseline+" + pair)
    return float(min(values))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    all_confirmations = []
    for policy in ("recall", "balanced_accuracy"):
        runner = rerun.Runner(cutoff_policy=policy)
        specs = []
        for learner in LEARNERS:
            for dataset_name, blocks in (("cth", "BS"), ("ait", "BST")):
                for size in range(len(blocks) + 1):
                    for chosen in combinations(blocks, size):
                        ids = tuple(item for item in PROFILE if item[0] in chosen)
                        specs.append((dataset_name, ids, "B" in chosen, learner))
        runner.evaluate_many(specs, draws=rerun.SCREEN_DRAWS,
                             label=f"20-draw {policy} block-average screen")

        rows = []
        for learner in LEARNERS:
            rerun.LEARNER = learner
            row = factorial_record(runner, PROFILE, learner)
            row["cutoff_policy"] = policy
            row["minimum_factorial_margin"] = margin(row)
            rows.append(row)
            print(policy, learner, "margin", round(row["minimum_factorial_margin"] * 100, 3),
                  "gates", row["passes_factorial_gates"], flush=True)
        rows.sort(key=lambda row: (
            not row["passes_factorial_gates"]["all"],
            -row["minimum_factorial_margin"], row["learner"],
        ))
        write_json(OUT / f"screen_{policy}_20draw.json", {
            "description": "Each selected block is represented by the mean similarity across its scalar dimensions and pairwise signatures; compare compact logistic regularization with and without cross-block products.",
            "profile_ids": list(PROFILE), "cutoff_policy": policy,
            "learners": list(LEARNERS), "screen_draws": rerun.SCREEN_DRAWS,
            "rejection_budget": rerun.REJECTION_BUDGET, "profiles": rows,
        })
        for row in rows[:2]:
            rerun.LEARNER = row["learner"]
            candidate = {"ids": list(PROFILE), "dimension_count": len(PROFILE),
                         "screening_minimum_gate_margin": row["minimum_factorial_margin"],
                         "block_counts": {block: sum(item.startswith(block) for item in PROFILE)
                                          for block in "BST"}}
            result = rerun.confirm(runner, [candidate])[0]
            result["learner"] = row["learner"]
            result["cutoff_policy"] = policy
            result["minimum_factorial_margin"] = margin(result)
            all_confirmations.append(result)
    hashes = {
        relative: hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        for relative in (
            "research/experiments/bst_dimension_selection/evaluate.py",
            "research/experiments/bst_dimension_selection/full_table2_rerun.py",
            "research/experiments/bst_dimension_selection/hierarchy_blockmean_followup.py",
        )
    }
    write_json(OUT / "confirmation_100draw.json", {
        "description": "100-draw precision confirmation on the same task folds after a fixed-profile 20-draw architecture screen; not an independent test set.",
        "draws": rerun.CONFIRM_DRAWS, "profile_ids": list(PROFILE),
        "profiles": all_confirmations, "provenance_sha256": hashes,
    })
    passed = [row for row in all_confirmations if row["passes_factorial_gates"]["all"]]
    print("100-draw gate pass:", ", ".join(
        f"{row['cutoff_policy']}/{row['learner']}" for row in passed) if passed else "none",
        flush=True)


if __name__ == "__main__":
    main()
