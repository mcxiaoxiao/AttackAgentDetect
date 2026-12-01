"""Exhaustively screen two-feature timing masks for the leading AIT B/S profile."""

from itertools import combinations
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from research.experiments.bst_dimension_selection import full_table2_rerun as rerun
from research.experiments.bst_dimension_selection.ait_s12_followup import (
    factorial_record,
)
from research.experiments.bst_dimension_selection.run import write_json


OUT = ROOT / "research/results/bst_table2_fullrerun_20261130/ait_time_pair_sweep"
LEARNER = "compact-c0.02"
B_IDS = ("B3", "B6", "B7")
S_IDS = ("S6", "S7", "S8", "S9", "S11")
T_CANDIDATES = ("T1", "T2", "T3", "T4", "T5", "T6", "T9")


def ait_margin(factorial):
    arm = factorial["ait"]
    margins = []
    for block in "BST":
        for metric in ("hit1", "ba"):
            margins.append(arm[f"Baseline+{block}"]["metrics"][metric]
                           - arm["Baseline"]["metrics"][metric])
    for pair in ("B+S", "B+T", "S+T"):
        for block in pair.split("+"):
            for metric in ("hit1", "ba"):
                margins.append(arm[f"Baseline+{pair}"]["metrics"][metric]
                               - arm[f"Baseline+{block}"]["metrics"][metric])
    for pair in ("B+S", "B+T", "S+T"):
        for metric in ("hit1", "ba"):
            margins.append(arm["Baseline+B+S+T"]["metrics"][metric]
                           - arm[f"Baseline+{pair}"]["metrics"][metric])
    return float(min(margins))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rerun.LEARNER = LEARNER
    runner = rerun.Runner()
    profiles = [(B_IDS + S_IDS + pair) for pair in combinations(T_CANDIDATES, 2)]
    specs = []
    for profile in profiles:
        for dataset_name, blocks in (("cth", "BS"), ("ait", "BST")):
            for size in range(len(blocks) + 1):
                for chosen in combinations(blocks, size):
                    ids = tuple(item for item in profile if item[0] in chosen)
                    specs.append((dataset_name, ids, "B" in chosen, LEARNER))
    runner.evaluate_many(specs, draws=rerun.SCREEN_DRAWS,
                         label="all 21 AIT timing pairs")

    records = []
    for profile in profiles:
        row = factorial_record(runner, profile, LEARNER)
        row["ait_minimum_factorial_margin"] = ait_margin(row["factorial"])
        row["ait_passes_factorial_gates"] = row["ait_minimum_factorial_margin"] > 0
        row["profile_name"] = "+".join(profile)
        records.append(row)
        print(row["profile_name"], "AIT margin",
              round(row["ait_minimum_factorial_margin"] * 100, 3),
              "AIT gates", row["ait_passes_factorial_gates"], flush=True)
    records.sort(key=lambda row: (
        not row["ait_passes_factorial_gates"],
        -row["ait_minimum_factorial_margin"], row["profile_name"],
    ))
    write_json(OUT / "screen_20draw.json", {
        "method": "Exhaustive search over all pairs from seven observable AIT timing dimensions",
        "fixed_B_ids": list(B_IDS), "fixed_S_ids": list(S_IDS),
        "timing_candidates": list(T_CANDIDATES), "learner": LEARNER,
        "draws": rerun.SCREEN_DRAWS, "profiles": records,
    })
    finalists = [row for row in records if row["ait_passes_factorial_gates"]][:3]
    if not finalists:
        finalists = records[:3]
    confirmation = []
    for final in finalists:
        candidate = {"ids": final["ids"], "dimension_count": final["dimension_count"],
                     "screening_minimum_gate_margin": final["ait_minimum_factorial_margin"],
                     "block_counts": {block: sum(item.startswith(block) for item in final["ids"])
                                      for block in "BST"}}
        row = rerun.confirm(runner, [candidate])[0]
        row["learner"] = LEARNER
        row["profile_name"] = final["profile_name"]
        row["ait_minimum_factorial_margin_20draw"] = final["ait_minimum_factorial_margin"]
        confirmation.append(row)
    write_json(OUT / "confirmation_100draw.json", {
        "description": "Monte Carlo precision confirmation on the same task folds; not an independent test set",
        "draws": rerun.CONFIRM_DRAWS, "profiles": confirmation,
    })
    passed = [row for row in confirmation if row["passes_factorial_gates"]["ait"]]
    print("AIT timing profile:",
          "+".join(passed[0]["ids"]) if passed else "no 100-draw AIT profile passed",
          flush=True)


if __name__ == "__main__":
    main()
