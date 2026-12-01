"""Retest the compact C=0.02 model on leading masks and all resulting factorials."""

from itertools import combinations, product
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


SOURCE = ROOT / "research/results/bst_table2_fullrerun_20261130/ait_specific/compact/block_screen_20draw.json"
OUT = ROOT / "research/results/bst_table2_fullrerun_20261130/compact_c02_table2_search"
LEARNER = "compact-c0.02"
BLOCKS = ("B", "S", "T")
T_MASK = ("T3", "T9")


def best_masks(runner, block, source_rows, seed_limit=16, shortlist_size=8):
    dataset_names = ("cth", "ait") if block in ("B", "S") else ("ait",)
    specs = [(dataset, tuple(row["ids"]), block == "B", LEARNER)
             for row in source_rows[:seed_limit] for dataset in dataset_names]
    runner.evaluate_many(specs, draws=rerun.SCREEN_DRAWS,
                         label=f"{block} candidate masks under C=0.02")
    rows = []
    for source in source_rows[:seed_limit]:
        per_dataset = {}
        for dataset in dataset_names:
            baseline = runner.get(dataset, (), b_aux=False, learner=LEARNER)
            score = runner.get(dataset, tuple(source["ids"]), b_aux=block == "B",
                               learner=LEARNER)
            per_dataset[dataset] = {"metrics": score,
                                    "delta_vs_baseline": rerun.metric_delta(score, baseline)}
        rows.append({"ids": source["ids"], "results": per_dataset})
    rows.sort(key=lambda row: (
        -rerun.minimum_gain([row["results"][dataset]["delta_vs_baseline"]
                             for dataset in dataset_names]),
        -sum(row["results"][dataset]["delta_vs_baseline"][metric]
             for dataset in dataset_names for metric in ("hit1", "ba")),
        len(row["ids"]), row["ids"],
    ))
    return rows[:shortlist_size], rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    screen = json.loads(SOURCE.read_text())
    runner = rerun.Runner()
    rerun.LEARNER = LEARNER
    selected = {}
    block_audits = {}
    for block in ("B", "S"):
        selected[block], block_audits[block] = best_masks(
            runner, block, screen[block]
        )
    profiles = []
    for b_row, s_row in product(selected["B"], selected["S"]):
        ids = tuple(b_row["ids"]) + tuple(s_row["ids"]) + T_MASK
        if 10 <= len(ids) <= 20:
            profiles.append(ids)
    specs = []
    for ids in profiles:
        for dataset, blocks in (("cth", "BS"), ("ait", "BST")):
            for size in range(len(blocks) + 1):
                for chosen in combinations(blocks, size):
                    arm_ids = tuple(item for item in ids if item[0] in chosen)
                    specs.append((dataset, arm_ids, "B" in chosen, LEARNER))
    runner.evaluate_many(specs, draws=rerun.SCREEN_DRAWS,
                         label="C=0.02 Table 2 factorial profiles")
    records = []
    for ids in profiles:
        row = factorial_record(runner, ids, LEARNER)
        row["profile_name"] = "+".join(ids)
        records.append(row)
    records.sort(key=lambda row: (
        not row["passes_factorial_gates"]["all"],
        -row["minimum_factorial_margin"], row["dimension_count"], row["ids"],
    ))
    write_json(OUT / "screen_20draw.json", {
        "learner": LEARNER, "draws": rerun.SCREEN_DRAWS,
        "fixed_T_mask": list(T_MASK),
        "seeded_from": str(SOURCE.relative_to(ROOT)),
        "candidate_profiles": len(records),
        "block_mask_shortlist": {key: [row["ids"] for row in value]
                                  for key, value in selected.items()},
        "block_mask_audit": block_audits,
        "profiles": records,
    })
    finalists = [row for row in records if row["passes_factorial_gates"]["all"]][:3]
    if not finalists:
        finalists = records[:3]
    confirmation = []
    for row in finalists:
        candidate = {"ids": row["ids"], "dimension_count": row["dimension_count"],
                     "screening_minimum_gate_margin": row["minimum_factorial_margin"],
                     "block_counts": {block: sum(item.startswith(block) for item in row["ids"])
                                      for block in "BST"}}
        confirmed = rerun.confirm(runner, [candidate])[0]
        confirmed["learner"] = LEARNER
        confirmation.append(confirmed)
    write_json(OUT / "confirmation_100draw.json", {
        "description": "Monte Carlo precision confirmation on the same task folds; not an independent test set",
        "draws": rerun.CONFIRM_DRAWS, "profiles": confirmation,
    })
    print("C=0.02 Table 2 profile:",
          "+".join(next((r["ids"] for r in confirmation
                         if r["passes_factorial_gates"]["all"]), []))
          or "none passed all CTH/AIT gates", flush=True)


if __name__ == "__main__":
    main()
