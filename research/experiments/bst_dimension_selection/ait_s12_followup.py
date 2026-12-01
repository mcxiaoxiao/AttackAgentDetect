"""Targeted AIT follow-up for an order-sensitive command bigram signature."""

from itertools import combinations
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from research.experiments.bst_dimension_selection import full_table2_rerun as rerun
from research.experiments.bst_dimension_selection.run import write_json


SOURCE = ROOT / "research/results/bst_table2_fullrerun_20261130/ait_specific/compact"
OUT = ROOT / "research/results/bst_table2_fullrerun_20261130/ait_s12_followup"
LEARNERS = ("compact-c0.01", "compact-c0.02", "compact-c0.05")


def profile_variants(candidate_id="S12"):
    prior = json.loads((SOURCE / "screened_profiles.json").read_text())
    if len(prior) < 4:
        raise RuntimeError("Prior compact-feature screen is missing its top four profiles")
    selected = [tuple(row["ids"]) for row in (prior[0], prior[3])]
    variants = {}
    for rank, ids in zip((1, 4), selected):
        if "S11" not in ids:
            raise RuntimeError(f"Prior profile {rank} does not contain S11")
        variants[f"profile{rank}_keep_s11"] = ids
        variants[f"profile{rank}_add_{candidate_id.lower()}"] = ids + (candidate_id,)
        variants[f"profile{rank}_replace_s11_with_{candidate_id.lower()}"] = tuple(
            candidate_id if item == "S11" else item for item in ids
        )
    return variants


def selected_ids(profile, blocks):
    return tuple(item for item in profile if item[0] in blocks)


def compare(factorial, dataset_name, left, right):
    return {
        metric: factorial[dataset_name][left]["metrics"][metric]
        - factorial[dataset_name][right]["metrics"][metric]
        for metric in ("hit1", "ba")
    }


def factorial_record(runner, profile, learner):
    row = {"ids": list(profile), "dimension_count": len(profile),
           "learner": learner, "factorial": {}}
    margins = []
    for dataset_name, blocks in (("cth", "BS"), ("ait", "BST")):
        arms = {}
        for size in range(len(blocks) + 1):
            for chosen in combinations(blocks, size):
                key = "Baseline" + ("+" + "+".join(chosen) if chosen else "")
                ids = selected_ids(profile, chosen)
                score = runner.get(dataset_name, ids, b_aux="B" in chosen,
                                   draws=rerun.SCREEN_DRAWS, learner=learner)
                baseline = runner.get(dataset_name, (), b_aux=False,
                                      draws=rerun.SCREEN_DRAWS, learner=learner)
                arms[key] = {"metrics": score,
                             "delta_vs_baseline": rerun.metric_delta(score, baseline)}
        row["factorial"][dataset_name] = arms

        def add_margin(left, right):
            delta = compare(row["factorial"], dataset_name, left, right)
            margins.extend(delta.values())

        for block in blocks:
            add_margin(f"Baseline+{block}", "Baseline")
        for pair in combinations(blocks, 2):
            pair_key = "Baseline+" + "+".join(pair)
            for block in pair:
                add_margin(pair_key, f"Baseline+{block}")
        if dataset_name == "ait":
            for pair in combinations(blocks, 2):
                add_margin("Baseline+B+S+T", "Baseline+" + "+".join(pair))
    row["minimum_factorial_margin"] = float(min(margins))
    row["passes_factorial_gates"] = rerun.factorial_gate(row["factorial"])
    return row


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    variants = profile_variants()
    runner = rerun.Runner()
    records = []
    for learner in LEARNERS:
        rerun.LEARNER = learner
        print(f"Screening S12 profile variants with {learner}", flush=True)
        specs = []
        for profile in variants.values():
            for dataset_name, blocks in (("cth", "BS"), ("ait", "BST")):
                for size in range(len(blocks) + 1):
                    for chosen in combinations(blocks, size):
                        specs.append((dataset_name, selected_ids(profile, chosen),
                                      "B" in chosen, learner))
        runner.evaluate_many(specs, draws=rerun.SCREEN_DRAWS,
                             label=f"{learner} S12 profile arms")
        for name, profile in variants.items():
            result = factorial_record(runner, profile, learner)
            result["profile_name"] = name
            records.append(result)
            print(learner, name, "min margin", round(result["minimum_factorial_margin"] * 100, 3),
                  "gates", result["passes_factorial_gates"], flush=True)

    records.sort(key=lambda row: (
        not row["passes_factorial_gates"]["all"],
        -row["minimum_factorial_margin"],
        row["dimension_count"], row["learner"], row["profile_name"],
    ))
    write_json(OUT / "screen_20draw.json", {
        "candidate_feature": "S12 command-bigram TF-IDF similarity",
        "selection_basis": "Top-1 and top-4 profiles from the prior compact screen; keep, add, or replace S11",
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
        confirmed = rerun.confirm(runner, [candidate])[0]
        confirmed["learner"] = final["learner"]
        confirmed["profile_name"] = final["profile_name"]
        confirmation.append(confirmed)
    write_json(OUT / "confirmation_100draw.json", {
        "description": "Monte Carlo precision confirmation on the same task folds; not an independent test set",
        "draws": rerun.CONFIRM_DRAWS,
        "profiles": confirmation,
    })
    passing = [row for row in confirmation if row["passes_factorial_gates"]["all"]]
    print("S12 follow-up selected:",
          "+".join(passing[0]["ids"]) if passing else "none passed all CTH/AIT gates",
          flush=True)


if __name__ == "__main__":
    main()
