"""Test AIT leave-one-out removals and timing replacements in the selected mask."""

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


OUT = ROOT / "research/results/bst_table2_fullrerun_20261130/ait_iterative_pruning"
LEARNER = "compact-auto"
ANCHOR = tuple(LEGACY_IDS)
NEGATIVE_AIT_FEATURES = ("B6", "S11")
ADDITIONS = ("T10",)


def profiles():
    available = tuple(rerun.ALL)
    rows = [(ANCHOR, "control_keep_all")]
    for removed in NEGATIVE_AIT_FEATURES:
        ids = tuple(item for item in available if item in set(ANCHOR) - {removed})
        rows.append((ids, f"drop_{removed}"))
        for added in ADDITIONS:
            extended = tuple(item for item in available if item in set(ids) | {added})
            rows.append((extended, f"drop_{removed}_add_{added}"))
    return [(ids, name) for ids, name in rows
            if 10 <= len(ids) <= 20
            and all(any(item.startswith(block) for item in ids) for block in "BST")]


def all_main_effects_positive(row):
    for dataset in ("cth", "ait"):
        for arm, result in row["factorial"][dataset].items():
            if arm == "Baseline":
                continue
            if any(result["delta_vs_baseline"][metric] <= 0
                   for metric in ("hit1", "ba")):
                return False
    return True


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rerun.LEARNER = LEARNER
    candidates = profiles()
    runner = rerun.Runner()
    specs = []
    for ids, _ in candidates:
        for dataset, blocks in (("cth", "BS"), ("ait", "BST")):
            for size in range(len(blocks) + 1):
                for chosen in combinations(blocks, size):
                    arm_ids = tuple(item for item in ids
                                    if any(item.startswith(block) for block in chosen))
                    specs.append((dataset, arm_ids, "B" in chosen, LEARNER))
    runner.evaluate_many(specs, draws=rerun.SCREEN_DRAWS,
                         label="20-draw iterative AIT pruning screen")

    screened = []
    for ids, label in candidates:
        row = factorial_record(runner, ids, LEARNER)
        row["profile_name"] = label
        row["all_arms_improve_baseline"] = all_main_effects_positive(row)
        screened.append(row)
        print(label, "dims", len(ids), "main effects",
              row["all_arms_improve_baseline"], "minimum margin",
              round(row["minimum_factorial_margin"] * 100, 3), flush=True)

    eligible = [row for row in screened if row["all_arms_improve_baseline"]]
    eligible.sort(key=lambda row: (
        not row["passes_factorial_gates"]["all"],
        -row["minimum_factorial_margin"],
        -sum(row["factorial"]["ait"]["Baseline+B+S+T"]["delta_vs_baseline"][m]
             for m in ("hit1", "ba")),
        row["dimension_count"], row["ids"],
    ))
    finalists = eligible[:3]
    provenance = {
        relative: hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        for relative in (
            "attackagent/bst.py",
            "research/experiments/bst_dimension_selection/evaluate.py",
            "research/experiments/bst_dimension_selection/full_table2_rerun.py",
            "research/experiments/bst_dimension_selection/ait_iterative_pruning_followup.py",
        )
    }
    write_json(OUT / "screen_20draw.json", {
        "description": (
            "After the B4/S10 joint deletion, a fresh 20-draw leave-one-out screen "
            "found B6 and S11 with negative AIT Hit@1 effects. Their individual "
            "removals and T10 additions are compared, subject to a 10-dimension "
            "minimum and positive Baseline gains for every factorial arm."
        ),
        "anchor_ids": list(ANCHOR),
        "negative_ait_features": list(NEGATIVE_AIT_FEATURES),
        "tested_additions": list(ADDITIONS),
        "screen_draws": rerun.SCREEN_DRAWS,
        "learner": LEARNER,
        "all_profiles": screened,
        "eligible_profile_names": [row["profile_name"] for row in eligible],
        "confirmed_profile_names": [row["profile_name"] for row in finalists],
        "provenance_sha256": provenance,
    })
    confirmed_candidates = [{
        "ids": row["ids"],
        "dimension_count": row["dimension_count"],
        "screening_minimum_gate_margin": row["minimum_factorial_margin"],
        "block_counts": {block: sum(item.startswith(block) for item in row["ids"])
                         for block in "BST"},
        "profile_name": row["profile_name"],
    } for row in finalists]
    rerun.CONFIRM_DRAWS = 100
    confirmed = rerun.confirm(runner, confirmed_candidates)
    for row, candidate in zip(confirmed, confirmed_candidates):
        row["learner"] = LEARNER
        row["profile_name"] = candidate["profile_name"]
        row["all_arms_improve_baseline"] = all(
            result["delta_vs_baseline"][metric] > 0
            for dataset in ("cth", "ait")
            for arm, result in row["factorial"][dataset].items()
            if arm != "Baseline"
            for metric in ("hit1", "ba")
        )
    write_json(OUT / "confirmation_100draw.json", {
        "description": (
            "100-draw confirmation of the second AIT-targeted pruning round on "
            "the same task folds; draws improve sampling precision and are not "
            "an independent test set."
        ),
        "draws": rerun.CONFIRM_DRAWS,
        "learner": LEARNER,
        "profiles": confirmed,
        "provenance_sha256": provenance,
    })
    print("100-draw gate pass:", ", ".join(
        row["profile_name"] for row in confirmed
        if row["passes_factorial_gates"]["all"]) or "none", flush=True)


if __name__ == "__main__":
    main()
