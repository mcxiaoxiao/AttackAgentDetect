"""Confirm leading 13--15D expansion candidates by full AIT gains and hierarchy."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from research.experiments.bst_dimension_selection import full_table2_rerun as rerun
from research.experiments.bst_dimension_selection.expansion_sweep_20261201 import (
    ANCHOR_PROFILE_10, eval_specs, improves_all_arms, summarize,
)
from research.experiments.bst_dimension_selection.run import write_json

SOURCE = ROOT / "research/results/bst_table2_fullrerun_20261201/expansion_sweep_exhaustive/expansion_sweep.json"
OUT = ROOT / "research/results/bst_table2_fullrerun_20261201/expansion_sweep_exhaustive"
LEARNER = "compact-auto"
DRAW_COUNT = 100


def full_gain(row):
    return row["factorial"]["ait"]["Baseline+B+S+T"]["delta_vs_baseline"]


def joint_ba_gain(row):
    return (row["factorial"]["cth"]["Baseline+B+S"]["delta_vs_baseline"]["ba"]
            + full_gain(row)["ba"])


def pairwise_margin(row, dataset):
    factorial = row["factorial"][dataset]
    blocks = "BS" if dataset == "cth" else "BST"
    margins = []
    for i, left in enumerate(blocks):
        for right in blocks[i + 1:]:
            pair = "Baseline+" + left + "+" + right
            for block in (left, right):
                for metric in ("hit1", "ba"):
                    margins.append(factorial[pair]["metrics"][metric]
                                   - factorial["Baseline+" + block]["metrics"][metric])
    return min(margins)


def main():
    data = json.loads(SOURCE.read_text())
    control = next(row for row in data["confirmed_profiles"]
                   if row["profile_name"] == "current_10_dimension_control")
    control_gain = full_gain(control)
    finalists = []
    selected_profiles = set()
    for count in (13, 14, 15):
        rows = [row for row in data["screened_profiles"]
                if row["dimension_count"] == count and row["all_arms_improve_baseline"]]
        if not rows:
            continue
        # Confirm both the strongest hierarchy candidate and the strongest
        # balanced AIT full-profile gain candidate at each size.
        by_margin = sorted(rows, key=lambda row: (
            not row["passes_factorial_gates"]["all"],
            -row["minimum_factorial_margin"],
            -(full_gain(row)["hit1"] + full_gain(row)["ba"]),
        ))[0]
        by_gain = sorted(rows, key=lambda row: (
            -(full_gain(row)["hit1"] + full_gain(row)["ba"]),
            -min(full_gain(row)["hit1"], full_gain(row)["ba"]),
            row["minimum_factorial_margin"],
        ))[0]
        by_joint_ba = sorted(rows, key=lambda row: (
            -joint_ba_gain(row),
            not row["passes_factorial_gates"]["all"],
            -row["minimum_factorial_margin"],
        ))[0]
        both_better = [row for row in rows
                       if full_gain(row)["hit1"] > control_gain["hit1"]
                       and full_gain(row)["ba"] > control_gain["ba"]]
        by_both = (sorted(both_better, key=lambda row: (
            -min(full_gain(row)["hit1"] - control_gain["hit1"],
                 full_gain(row)["ba"] - control_gain["ba"]),
            not row["passes_factorial_gates"]["all"],
            -row["minimum_factorial_margin"],
        ))[0] if both_better else None)
        # Separately confirm the profile with the strongest AIT pair-over-single
        # margin; the all-factorial margin also includes full-versus-pair steps.
        by_pairwise = sorted(rows, key=lambda row: (
            pairwise_margin(row, "ait"),
            pairwise_margin(row, "cth"),
            full_gain(row)["hit1"] + full_gain(row)["ba"],
        ), reverse=True)[0]
        for row in (by_margin, by_gain, by_joint_ba, by_both, by_pairwise):
            if row is None:
                continue
            ids = tuple(row["ids"])
            if ids not in selected_profiles:
                selected_profiles.add(ids)
                finalists.append({"ids": list(ids), "profile_name": row["profile_name"],
                                  "dimension_count": count,
                                  "screen_margin": row["minimum_factorial_margin"],
                                  "screen_full_ait_gain": full_gain(row)})

    control_ids = tuple(ANCHOR_PROFILE_10)
    finalists.append({"ids": list(control_ids), "profile_name": "current_10_dimension_control",
                      "dimension_count": len(control_ids)})
    rerun.LEARNER = LEARNER
    rerun.SCREEN_DRAWS = DRAW_COUNT
    runner = rerun.Runner()
    ids = [tuple(row["ids"]) for row in finalists]
    runner.evaluate_many(eval_specs(ids), draws=DRAW_COUNT,
                         label="100-draw expansion finalist confirmation", retain=True)
    results = []
    for candidate in finalists:
        row = summarize(tuple(candidate["ids"]), candidate["profile_name"], runner)
        row["learner"] = LEARNER
        row["all_arms_improve_baseline"] = improves_all_arms(row)
        results.append(row)

    write_json(OUT / "finalist_confirmation_100draw.json", {
        "draws": DRAW_COUNT,
        "learner": LEARNER,
        "rejection_budget": rerun.REJECTION_BUDGET,
        "selection_basis": "Among all-arm-positive profiles, compare full AIT gains, cross-release full-profile BA gain, minimum factorial margin, and a separate AIT pair-over-single margin finalist after the 20-draw staged screen.",
        "profiles": results,
        "sampling_note": "Gallery draws reuse the same task folds and are not independent test sets.",
    })
    for row in results:
        gain = full_gain(row)
        print(row["profile_name"], row["dimension_count"],
              "all arms improve", row["all_arms_improve_baseline"],
              "gate", row["passes_factorial_gates"],
              "min margin pp", round(row["minimum_factorial_margin"] * 100, 3),
              "AIT full gain pp", round(gain["hit1"] * 100, 2),
              round(gain["ba"] * 100, 2),
              "cross-release BA gain pp", round(joint_ba_gain(row) * 100, 2), flush=True)


if __name__ == "__main__":
    main()
