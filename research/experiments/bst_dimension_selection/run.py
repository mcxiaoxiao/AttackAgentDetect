"""Screen and freeze one B/S/T scalar mask jointly on the CTH and AIT releases."""

import argparse
import csv
import gzip
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import sklearn
import xgboost

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from research.experiments.bst_dimension_selection.evaluate import (
    ALL, EPS, INNER_DRAWS, METRICS, PREVIOUS, Arm, Dataset, paired_intervals, reference,
)

NEW = ROOT / "research/results/bst_dimension_selection"
OLD = ROOT / "research/results/bst_redesign_20261123_candidate2"
DATASETS = ("cth", "ait")
MIN_HIT_GAIN = .03
BEAM_WIDTH = 2
FINALISTS = 5
GUARD_METRICS = ("fmr", "no_match_accept")


def write_json(path, data):
    content = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)
    staged = path.with_suffix(".tmp")
    staged.write_text(content + "\n")
    staged.replace(path)


def summary_only(result):
    return {key: value for key, value in result.items() if key not in ("tasks", "predictions")}


def arm_label(ids):
    return "+".join(ids) or "E"


def delta(result, baseline, method="guarded"):
    return {key: result[method][key] - baseline[method][key] for key in METRICS}


def verification(datasets):
    for name, dataset in datasets.items():
        old = json.loads((OLD / f"{name}_metrics.json").read_text())
        for ids, key in (((), "E"), (PREVIOUS, "BS" if name == "cth" else "BST")):
            result = dataset.evaluate(dataset.arm(ids), repetitions=100)
            for metric, value in result["legacy"].items():
                if metric != "ha_outrank":
                    expected = old[f"mode:xgb:{key}"][metric]["value"]
                    if abs(value - expected) > EPS:
                        raise ValueError(f"{name}: {key} {metric} {value} != frozen {expected}")
            print(f"Verified {name.upper()} {key} on 100 draws", flush=True)


class Screening:
    def __init__(self, datasets, executor):
        self.datasets = datasets
        self.executor = executor
        self.cache = {}
        self.fill([(name, Arm(())) for name in datasets])
        self.baselines = {name: self.cache[name, Arm(())] for name in datasets}

    def fill(self, jobs):
        todo = list(dict.fromkeys(job for job in jobs if job not in self.cache))
        pending = {
            (name, arm): self.executor.submit(self.datasets[name].evaluate, arm, include_legacy=False)
            for name, arm in todo
        }
        for job, future in pending.items():
            self.cache[job] = future.result()

    def fill_masks(self, masks):
        self.fill((name, dataset.arm(mask)) for mask in masks
                  for name, dataset in self.datasets.items())

    def contrasts(self, mask):
        return {name: delta(self.cache[name, dataset.arm(mask)], self.baselines[name])
                for name, dataset in self.datasets.items()}

    def order(self, mask):
        contrasts = self.contrasts(mask)
        guard_excess = max(0., max(contrasts[name][metric] for name in self.datasets
                                   for metric in GUARD_METRICS))
        gains = [contrasts[name]["hit1"] for name in self.datasets]
        return (round(guard_excess, 12), -round(min(gains), 12),
                -round(float(np.mean(gains)), 12), len(mask), mask)

    def drops(self, mask):
        """Compare a refit after removing only the requested scalar measurement."""
        self.fill_masks([mask])
        self.fill((name, dataset.arm(mask).without(item)) for item in mask
                  for name, dataset in self.datasets.items() if item in dataset.available)
        results = {}
        for item in mask:
            effects = {}
            for name, dataset in self.datasets.items():
                if item in dataset.available:
                    arm = dataset.arm(mask)
                    effects[name] = delta(self.cache[name, arm], self.cache[name, arm.without(item)])
            results[item] = {
                "retained_minus_removed": effects,
                "mean_observable_hit1_effect": float(np.mean([v["hit1"] for v in effects.values()])),
            }
        return results

    def single_adds(self):
        anchors = {"B": Arm((), b_aux=True), "S": Arm(()), "T": Arm(())}
        self.fill_masks([(item,) for item in ALL])
        self.fill((name, Arm((), b_aux=True)) for name in self.datasets)
        return {item: {name: {
            "versus_E": delta(self.cache[name, dataset.arm((item,))], self.baselines[name]),
            "same_auxiliary_features": delta(self.cache[name, dataset.arm((item,))],
                                             self.cache[name, anchors[item[0]]]),
        } for name, dataset in self.datasets.items() if item in dataset.available}
                for item in ALL}

    def search(self, out):
        single = self.single_adds()
        drop_full = self.drops(ALL)
        self.fill_masks([PREVIOUS])
        reached = [ALL]
        levels = {}
        finalists = []
        for size in range(len(ALL) - 1, 9, -1):
            masks = sorted({
                tuple(feature for feature in parent if feature != item)
                for parent in reached for item in parent
                if sum(feature[0] == item[0] for feature in parent) > 1
            })
            self.fill_masks(masks)
            ordered = sorted(masks, key=self.order)
            reached = ordered[:BEAM_WIDTH]
            if size <= 20:
                # Consider sibling candidates as well as the two continued paths.
                finalists.extend(ordered)
            levels[str(size)] = [
                {"ids": candidate, "advanced": candidate in reached,
                 "versus_E": self.contrasts(candidate), "order": self.order(candidate)[:-1]}
                for candidate in ordered
            ]
            print(f"{size} dimensions: {len(masks)} masks; leading {arm_label(reached[0])} "
                  f"with Hit@1 deltas {[(n, round(d['hit1'] * 100, 2)) for n, d in self.contrasts(reached[0]).items()]}",
                  flush=True)
        finalists = sorted(set(finalists), key=self.order)[:FINALISTS]
        review = []
        selected = None
        for mask in finalists:
            drops = self.drops(mask)
            favored = all(effect["mean_observable_hit1_effect"] > EPS for effect in drops.values())
            review.append({"ids": mask, "drop_effects": drops, "positive_on_every_dimension": favored,
                           "versus_E": self.contrasts(mask), "order": self.order(mask)[:-1]})
            if favored and selected is None:
                selected = mask
        report = {
            "classification": "fixed-mask development on previously studied releases",
            "draws_per_query": INNER_DRAWS, "trace_coverage": {
                name: {"traces": len(dataset.rows), "observable_traces_by_dimension": dataset.coverage()}
                for name, dataset in self.datasets.items()},
            "single_add": single, "full_leave_one_dimension_out": drop_full,
            "baseline": {name: result["guarded"] for name, result in self.baselines.items()},
            "previous_config_versus_E": self.contrasts(PREVIOUS), "all_22_versus_E": self.contrasts(ALL),
            "beam_levels": levels, "review": review, "selected": selected,
            "screened_dataset_arms": len(self.cache),
        }
        write_json(out / "screening.json", report)
        return selected, report


def factorial(dataset, selected):
    keys = "BST" if dataset.name == "ait" else "BS"
    for count in range(len(keys) + 1):
        for blocks in combinations(keys, count):
            yield "".join(blocks) or "E", dataset.arm(tuple(item for item in selected if item[0] in blocks))


def write_predictions(path, dataset, arm_records):
    fields = ("arm", "fold", "query_id", "candidate_id", "query_task", "candidate_task", "query_mode",
              "candidate_mode", "replicate", "position", "label", "score", "baseline_score",
              "guarded_cutoff", "legacy_cutoff", "predicted_link", "legacy_predicted_link", "fallback")
    with gzip.open(path, "wt", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for label, records in arm_records:
            for guarded, legacy in zip(records[::2], records[1::2]):
                fold, _, gallery, scores, missing, cutoff, baseline, e_cutoff = guarded
                legacy_cutoff = legacy[5]
                for i, (query, candidate, draw, position) in enumerate(gallery.records):
                    a, b = dataset.rows[query], dataset.rows[candidate]
                    score = baseline[i] if missing[i] else scores[i]
                    threshold = e_cutoff if missing[i] else cutoff
                    old_threshold = e_cutoff if missing[i] else legacy_cutoff
                    writer.writerow((label, fold, a["id"], b["id"], a["task"], b["task"], a["mode"],
                                     b["mode"], draw, position, int(position == 0), score, baseline[i],
                                     threshold, old_threshold, int(score >= threshold),
                                     int(score >= old_threshold), int(missing[i])))


def evaluate_mask(datasets, selected, out, diagnostic=False):
    output = {}
    for name, dataset in datasets.items():
        arms = dict(factorial(dataset, selected)) if not diagnostic else {
            "E": dataset.arm(()), "Closest": dataset.arm(selected)}
        arms["Previous"] = dataset.arm(PREVIOUS)
        arms["All22"] = dataset.arm(ALL)
        results = {label: dataset.evaluate(arm, repetitions=100, retain=True) for label, arm in arms.items()}
        baseline = results["E"]
        full = "Closest" if diagnostic else ("BST" if name == "ait" else "BS")
        deltas = delta(results[full], baseline)
        dataset_passed = (deltas["hit1"] >= MIN_HIT_GAIN and
                          all(deltas[metric] <= EPS for metric in GUARD_METRICS))
        output[name] = {
            "full_arm": full, "numeric_gate_passed": dataset_passed,
            "arms": {label: {**summary_only(result), "tasks": result["tasks"],
                            "versus_E": {style: paired_intervals(result["tasks"][style], baseline["tasks"][style])
                                         for style in ("guarded", "legacy")}}
                     for label, result in results.items()},
        }
        if not diagnostic:
            write_predictions(out / f"{name}_predictions.csv.gz", dataset,
                              [(label, result["predictions"]) for label, result in results.items()])
        print(f"{name.upper()} 100 draws ({full}): "
              f"{[(metric, round(deltas[metric] * 100, 2)) for metric in METRICS]}", flush=True)
    return output


def provenance(out, datasets):
    files = (
        Path(__file__), Path(__file__).with_name("evaluate.py"), ROOT / "attackagent/fingerprint_v2.py",
        ROOT / "research/experiments/bst_redesign_20261123/candidate2/run.py",
        ROOT / "research/results/overnight_fingerprint_v1/task_folds.csv",
        *(OLD / f"{name}_manifest.json" for name in datasets),
    )
    write_json(out / "provenance.json", {
        "seed": reference.SEED, "python": sys.version, "numpy": np.__version__,
        "sklearn": sklearn.__version__, "xgboost": xgboost.__version__,
        "folds": {name: dataset.folds for name, dataset in datasets.items()},
        "trace_rows": {name: [{"id": row["id"], "task": row["task"], "mode": row["mode"],
                               "events": min(len(row["commands"]), 128)} for row in dataset.rows]
                       for name, dataset in datasets.items()},
        "sha256": {str(file.relative_to(ROOT)): hashlib.sha256(file.read_bytes()).hexdigest()
                   for file in files},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=NEW)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    datasets = {name: Dataset(name) for name in DATASETS}
    verification(datasets)
    if args.verify_only:
        return
    args.out.mkdir(parents=True, exist_ok=True)
    provenance(args.out, datasets)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        selected, screening = Screening(datasets, executor).search(args.out)
    if selected is not None:
        write_json(args.out / "mask.json", {"ids": selected, "cth": [v for v in selected if v[0] != "T"],
                                          "ait": selected})
    candidate = selected if selected is not None else tuple(screening["review"][0]["ids"])
    evaluations = evaluate_mask(datasets, candidate, args.out, diagnostic=selected is None)
    passed = selected is not None and all(r["numeric_gate_passed"] for r in evaluations.values())
    write_json(args.out / "evaluation.json", {
        "passed": passed, "selected": selected, "evaluated": candidate, "draws_per_query": 100,
        "hit1_gain_minimum": MIN_HIT_GAIN, "guard_metrics": GUARD_METRICS, "datasets": evaluations,
    })
    print(f"Publication gate: {'passed' if passed else 'failed'}", flush=True)


if __name__ == "__main__":
    main()
