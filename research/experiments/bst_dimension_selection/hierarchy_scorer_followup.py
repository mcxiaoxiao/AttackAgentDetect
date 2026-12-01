"""Screen calibrated pair scorers for the fixed BST profile's factorial hierarchy."""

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


OUT = ROOT / "research/results/bst_table2_fullrerun_20261130/hierarchy_scorer"
PROFILE = tuple(LEGACY_IDS)
LEARNERS = (
    "compact-auto",
    "compact-c0.01", "compact-c0.02", "compact-c0.03", "compact-c0.05",
    "compact-c0.1", "compact-c0.5", "compact-c1",
    "compact-interaction-c0.01", "compact-interaction-c0.02",
    "compact-interaction-c0.05", "compact-interaction-c0.1",
    "mono-interaction-c0.02", "anchor", "late0.25", "late0.5", "late",
)
CUTOFF_POLICIES = ("recall", "balanced_accuracy")


def score_margin(row):
    margins = []
    f = row["factorial"]

    def difference(dataset, left, right):
        return [f[dataset][left]["metrics"][metric] - f[dataset][right]["metrics"][metric]
                for metric in ("hit1", "ba")]

    for block in "BS":
        margins.extend(difference("cth", "Baseline+B+S", "Baseline+" + block))
    for pair in ("B+S", "B+T", "S+T"):
        for block in pair.split("+"):
            margins.extend(difference("ait", "Baseline+" + pair, "Baseline+" + block))
    for pair in ("B+S", "B+T", "S+T"):
        margins.extend(difference("ait", "Baseline+B+S+T", "Baseline+" + pair))
    return float(min(margins))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    confirmations = []
    policy_summaries = {}
    for policy in CUTOFF_POLICIES:
        runner = rerun.Runner(cutoff_policy=policy)
        specs = []
        for learner in LEARNERS:
            for dataset_name, blocks in (("cth", "BS"), ("ait", "BST")):
                for size in range(len(blocks) + 1):
                    for chosen in combinations(blocks, size):
                        arm_ids = tuple(item for item in PROFILE if item[0] in chosen)
                        specs.append((dataset_name, arm_ids, "B" in chosen, learner))
        runner.evaluate_many(specs, draws=rerun.SCREEN_DRAWS,
                             label=f"20-draw {policy} scorer screen")

        rows = []
        for learner in LEARNERS:
            rerun.LEARNER = learner
            row = factorial_record(runner, PROFILE, learner)
            row["cutoff_policy"] = policy
            row["minimum_factorial_margin"] = score_margin(row)
            rows.append(row)
            print(policy, learner, "margin",
                  round(row["minimum_factorial_margin"] * 100, 3),
                  "gates", row["passes_factorial_gates"], flush=True)
        rows.sort(key=lambda row: (
            not row["passes_factorial_gates"]["all"],
            -row["minimum_factorial_margin"], row["learner"],
        ))
        policy_summaries[policy] = rows
        write_json(OUT / f"screen_{policy}_20draw.json", {
            "description": f"Fixed {len(PROFILE)}-dimension profile; compare compact logistic regularization, block interactions, monotone interaction constraints, baseline-offset residuals, and blockwise residual fusion. The Baseline similarity and fitted calibration folds remain fixed.",
            "ids": list(PROFILE),
            "learners": list(LEARNERS),
            "cutoff_policy": policy,
            "screen_draws": rerun.SCREEN_DRAWS,
            "rejection_budget": rerun.REJECTION_BUDGET,
            "profiles": rows,
        })

        for row in rows[:3]:
            rerun.LEARNER = row["learner"]
            candidate = {"ids": list(PROFILE), "dimension_count": len(PROFILE),
                         "screening_minimum_gate_margin": row["minimum_factorial_margin"],
                         "block_counts": {block: sum(item.startswith(block) for item in PROFILE)
                                          for block in "BST"}}
            result = rerun.confirm(runner, [candidate])[0]
            result["learner"] = row["learner"]
            result["cutoff_policy"] = policy
            result["profile_name"] = f"selected_{len(PROFILE)}_dimension_profile"
            result["minimum_factorial_margin"] = score_margin(result)
            confirmations.append(result)
    hashes = {
        relative: hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        for relative in (
            "attackagent/bst.py",
            "research/experiments/bst_dimension_selection/evaluate.py",
            "research/experiments/bst_dimension_selection/full_table2_rerun.py",
            "research/experiments/bst_dimension_selection/hierarchy_scorer_followup.py",
        )
    }
    write_json(OUT / "confirmation_100draw.json", {
        "description": "100-draw precision confirmation on the same task folds after a fixed-profile 20-draw scorer screen; not an independent test set.",
        "draws": rerun.CONFIRM_DRAWS,
        "profile_ids": list(PROFILE),
        "profiles": confirmations,
        "provenance_sha256": hashes,
    })
    passing = [row for row in confirmations if row["passes_factorial_gates"]["all"]]
    print("100-draw gate pass:", ", ".join(
        f"{row['cutoff_policy']}/{row['learner']}" for row in passing) if passing else "none",
        flush=True)


if __name__ == "__main__":
    main()
