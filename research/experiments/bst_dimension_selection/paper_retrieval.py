"""Build all retrieval panels for the selected paper fingerprint."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from research.experiments.bst_dimension_selection.evaluate import Dataset, paired_intervals
from research.experiments.bst_dimension_selection.paper_config import (
    LEGACY_IDS, PRIMARY_LEARNER, PUBLIC_IDS, REJECTION_BUDGET,
)
from research.experiments.bst_dimension_selection.run import factorial, summary_only, write_json, write_predictions

OUT = ROOT / "research/results/bst_selected_paper"
REFINEMENT = ROOT / "research/results/bst_expanded_blocks/refinement.json"
LEARNERS = (PRIMARY_LEARNER, "xgb", "svm", "tree")


def intervals(by_task, reference_tasks):
    shared = set(by_task) & set(reference_tasks)
    if not shared:
        return {}
    return paired_intervals({t: by_task[t] for t in shared}, {t: reference_tasks[t] for t in shared})


def strata(dataset, records):
    by_mode = {}
    for mode in ("human", "agent"):
        records_by_task = {}
        for _, style, gallery, scores, missing, cutoff, baseline, baseline_cutoff in records:
            if style != "guarded":
                continue
            matched = gallery.matched
            use_base = missing[matched].any(axis=1, keepdims=True)
            rank = np.where(use_base, baseline[matched], scores[matched])
            tied = rank == rank.max(axis=1, keepdims=True)
            hit = tied[:, 0] / tied.sum(axis=1)
            decisions = np.where(missing, baseline >= baseline_cutoff, scores >= cutoff)[matched]
            indices = np.array([gallery.records[i][0] for i in matched[:, 0]])
            for task in gallery.tasks:
                selected = np.array([dataset.rows[i]["mode"] == mode and dataset.rows[i]["task"] == task
                                     for i in indices])
                if not selected.any():
                    continue
                errors = decisions[selected]
                records_by_task[task] = {
                    "hit1": float(hit[selected].mean()),
                    "fmr": float(errors[:, 2].mean()),
                    "cross_mode_fa": float(errors[:, [1, 3]].mean()),
                    "fsr": float((~errors[:, 0]).mean()),
                }
        by_mode[mode] = {
            "tasks": len(records_by_task),
            "metrics": {metric: float(np.mean([row[metric] for row in records_by_task.values()]))
                        for metric in ("hit1", "fmr", "cross_mode_fa", "fsr")},
        }
    return by_mode


def run_dataset(dataset, budget):
    common = dict(repetitions=100, rejection_budget=budget, retain=True)
    arms = list(factorial(dataset, LEGACY_IDS))
    full_label, full_arm = arms[-1]
    specs = {(group, label): arm for group in LEARNERS for label, arm in arms
             if dataset.name == "cth" or group in {"xgb", PRIMARY_LEARNER}
             or label in ("E", full_label)}
    specs.update({("length_presence", label): dataset.arm(arm.ids, length_presence=True)
                  for label, arm in arms})
    specs["overlap", "without"] = dataset.arm(full_arm.ids, overlap=False)
    with ThreadPoolExecutor(max_workers=3) as executor:
        pending = {key: executor.submit(dataset.evaluate, arm,
                                        learner=key[0] if key[0] in LEARNERS else "xgb",
                                        reference_learner="cosine", **common)
                   for key, arm in specs.items()}
        results = {key: future.result() for key, future in pending.items()}
    write_predictions(OUT / f"{dataset.name}_predictions.csv.gz", dataset,
                      [(label, result["predictions"])
                       for (group, label), result in results.items() if group == "xgb"])
    tables = {}
    for (group, label), value in results.items():
        reference = results[group, "E"] if group != "overlap" else results["xgb", full_label]
        tables.setdefault(group, {})[label] = {
            **summary_only(value),
            "paired": intervals(value["tasks"]["guarded"], reference["tasks"]["guarded"]),
        }
    role_labels = ("E", "B" if dataset.name == "cth" else "BT", full_label)
    tables["role"] = {k: strata(dataset, results["xgb", k]["predictions"]) for k in role_labels}
    return tables


def main():
    confirmation_path = ROOT / "research/results/bst_table2_fullrerun_20261201/expansion_sweep_exhaustive/finalist_confirmation_100draw.json"
    confirmation = json.loads(confirmation_path.read_text())
    confirmed = next((row for row in confirmation["profiles"]
                      if set(row["ids"]) == set(LEGACY_IDS)
                      and row.get("learner", PRIMARY_LEARNER) == PRIMARY_LEARNER), None)
    assert confirmed is not None, "The package default must match a 100-draw confirmed profile"
    budget = REJECTION_BUDGET
    OUT.mkdir(parents=True, exist_ok=True)
    result = {}
    for name in ("cth", "ait"):
        result[name] = run_dataset(Dataset(name), budget)
        print("Finished retrieval panels for", name, flush=True)
    for name, arms in (("cth", ("B", "S", "BS")),
                       ("ait", ("B", "S", "T", "BS", "BT", "ST", "BST"))):
        baseline = result[name][PRIMARY_LEARNER]["E"]["guarded"]
        for arm in arms:
            observed = result[name][PRIMARY_LEARNER][arm]["guarded"]
            assert all(observed[metric] > baseline[metric] for metric in ("hit1", "ba")), (
                f"{name.upper()} Baseline+{'+'.join(arm)} must improve Hit@1 and BA over Baseline"
            )
    write_json(OUT / "retrieval.json", {
        "guard_budget": budget, "legacy_ids": LEGACY_IDS, "public_ids": PUBLIC_IDS,
        "primary_learner": PRIMARY_LEARNER,
        "reference_learner": "cosine",
        "selection_record": str(confirmation_path.relative_to(ROOT)),
        "factorial_gate_passed": confirmed["passes_factorial_gates"]["all"],
        "cohorts": result,
    })


if __name__ == "__main__":
    main()
