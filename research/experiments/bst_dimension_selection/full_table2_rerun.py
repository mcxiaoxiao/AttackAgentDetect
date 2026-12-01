"""Screen all measured B/S/T subsets and confirm the Table 2 factorial."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import combinations
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from attackagent.fingerprint_v2 import B_NAMES, S_NAMES, T_NAMES
from research.experiments.bst_dimension_selection.evaluate import (
    ALL, METRICS, Arm, Dataset, paired_intervals,
)
from research.experiments.bst_dimension_selection.paper_config import LEGACY_IDS
from research.experiments.bst_dimension_selection.run import write_json

RESULTS_ROOT = ROOT / "research/results/bst_table2_fullrerun_20261130"
OUT = RESULTS_ROOT / "ait_specific" / "xgb"
SCREEN_DRAWS = 20
CONFIRM_DRAWS = 100
REJECTION_BUDGET = .75
WORKERS = 6
LEARNER = "xgb"
REFERENCE_LEARNER = "cosine"
BLOCKS = {"B": B_NAMES, "S": S_NAMES + ("S10", "S11", "S12", "S13"),
          "T": T_NAMES[:6] + (T_NAMES[8],)}


def all_subsets(names):
    return [mask for size in range(1, len(names) + 1)
            for mask in combinations(names, size)]


def metric_delta(result, baseline):
    return {key: result[key] - baseline[key] for key in METRICS}


def passes(result, baseline):
    delta = metric_delta(result, baseline)
    return delta["hit1"] > 0 and delta["ba"] > 0


def minimum_gain(rows, metrics=("hit1", "ba")):
    return min(row[key] for row in rows for key in metrics)


def effect_row(dataset_name, arm, score):
    return {"dataset": dataset_name, "ids": list(arm.ids), "score": score}


class Runner:
    def __init__(self, cutoff_policy="recall"):
        self.datasets = {name: Dataset(name) for name in ("cth", "ait")}
        self.cache = {}
        self.task_cache = {}
        self.cutoff_policy = cutoff_policy

    def evaluate(self, dataset_name, ids=(), *, b_aux=None, draws=SCREEN_DRAWS,
                 learner=None):
        learner = learner or LEARNER
        dataset = self.datasets[dataset_name]
        active_ids = tuple(item for item in ALL if item in ids and item in dataset.available)
        if b_aux is None:
            b_aux = any(item.startswith("B") for item in active_ids)
        arm = Arm(active_ids, b_aux=b_aux)
        key = (dataset_name, active_ids, bool(b_aux), draws, learner)
        if key not in self.cache:
            self.cache[key] = None
        if self.cache[key] is None:
            value = dataset.evaluate(
                arm, repetitions=draws, learner=learner, include_legacy=False,
                rejection_budget=REJECTION_BUDGET,
                reference_learner=REFERENCE_LEARNER,
            )["guarded"]
            self.cache[key] = value
        return self.cache[key]

    def evaluate_many(self, specs, *, draws=SCREEN_DRAWS, label="screen", retain=False):
        pending = {}
        scheduled = set()
        with ThreadPoolExecutor(max_workers=WORKERS) as executor:
            for dataset_name, ids, b_aux, learner in specs:
                active_ids = tuple(item for item in ALL if item in ids and
                                   item in self.datasets[dataset_name].available)
                key = (dataset_name, active_ids, bool(b_aux), draws, learner)
                if key in self.cache and self.cache[key] is not None or key in scheduled:
                    continue
                self.cache[key] = None
                future = executor.submit(self._evaluate_uncached, dataset_name, active_ids,
                                         b_aux, draws, learner, retain)
                pending[future] = key
                scheduled.add(key)
            total = len(pending)
            for index, future in enumerate(as_completed(pending), 1):
                key = pending[future]
                result = future.result()
                self.cache[key] = result["guarded"]
                if retain:
                    self.task_cache[key] = result["tasks"]["guarded"]
                if index % 50 == 0 or index == total:
                    print(f"{label}: completed {index}/{total}", flush=True)

    def _evaluate_uncached(self, dataset_name, ids, b_aux, draws, learner, retain=False):
        return self.datasets[dataset_name].evaluate(
            Arm(ids, b_aux=bool(b_aux)), repetitions=draws, learner=learner,
            include_legacy=False, rejection_budget=REJECTION_BUDGET,
            reference_learner=REFERENCE_LEARNER, retain=retain,
            cutoff_policy=self.cutoff_policy,
        )

    def get(self, dataset_name, ids=(), *, b_aux=None, draws=SCREEN_DRAWS,
            learner=None):
        return self.evaluate(dataset_name, ids, b_aux=b_aux, draws=draws, learner=learner)


def feature_diagnostics(runner):
    specs = []
    for dataset_name, dataset in runner.datasets.items():
        specs.extend((dataset_name, (item,), False, LEARNER) for item in dataset.available)
        specs.append((dataset_name, (), True, LEARNER))
        current = tuple(item for item in LEGACY_IDS if item in dataset.available)
        specs.extend((dataset_name, tuple(item for item in current if item != removed),
                      any(item.startswith("B") for item in current if item != removed), LEARNER)
                     for removed in current)
        optional = [item for item in dataset.available if item not in current]
        specs.extend((dataset_name, current + (item,), any(value.startswith("B")
                      for value in current + (item,)), LEARNER) for item in optional)
        full = tuple(dataset.available)
        specs.extend((dataset_name, tuple(item for item in full if item != removed),
                      any(item.startswith("B") for item in full if item != removed), LEARNER)
                     for removed in dataset.available)
    runner.evaluate_many(specs, label="single-feature and deletion diagnostics")

    output = {"baseline": {}, "b_auxiliary_only": {}, "singleton": {},
              "current_default_leave_one_out": {}, "current_default_opt_in": {},
              "full_candidate_leave_one_out": {}}
    for dataset_name, dataset in runner.datasets.items():
        baseline = runner.get(dataset_name, (), b_aux=False)
        auxiliary = runner.get(dataset_name, (), b_aux=True)
        output["baseline"][dataset_name] = baseline
        output["b_auxiliary_only"][dataset_name] = {
            "metrics": auxiliary, "delta_vs_baseline": metric_delta(auxiliary, baseline)}
        current = tuple(item for item in LEGACY_IDS if item in dataset.available)
        default_score = runner.get(dataset_name, current)
        output["current_default_leave_one_out"][dataset_name] = {}
        for item in current:
            reduced = tuple(value for value in current if value != item)
            score = runner.get(dataset_name, reduced)
            output["current_default_leave_one_out"][dataset_name][item] = {
                "metrics": score, "delta_vs_default": metric_delta(score, default_score)}
        output["current_default_opt_in"][dataset_name] = {}
        for item in dataset.available:
            if item in current:
                continue
            expanded = current + (item,)
            score = runner.get(dataset_name, expanded)
            output["current_default_opt_in"][dataset_name][item] = {
                "metrics": score, "delta_vs_default": metric_delta(score, default_score)}
        full = tuple(dataset.available)
        full_score = runner.get(dataset_name, full)
        output["full_candidate_leave_one_out"][dataset_name] = {}
        for item in full:
            reduced = tuple(value for value in full if value != item)
            score = runner.get(dataset_name, reduced)
            output["full_candidate_leave_one_out"][dataset_name][item] = {
                "metrics": score, "delta_vs_full_candidates": metric_delta(score, full_score)}
        output["singleton"][dataset_name] = {}
        for item in dataset.available:
            score = runner.get(dataset_name, (item,), b_aux=False)
            output["singleton"][dataset_name][item] = {
                "coverage": dataset.coverage()[item], "metrics": score,
                "delta_vs_baseline": metric_delta(score, baseline),
                "delta_with_b_aux_vs_aux_only": None,
            }
            if item.startswith("B"):
                with_aux = runner.get(dataset_name, (item,), b_aux=True)
                output["singleton"][dataset_name][item]["delta_with_b_aux_vs_aux_only"] = (
                    metric_delta(with_aux, auxiliary))
    return output


def screen_block_subsets(runner):
    specs = []
    subsets = {block: all_subsets(names) for block, names in BLOCKS.items()}
    for block, masks in subsets.items():
        datasets = ("cth", "ait") if block in ("B", "S") else ("ait",)
        for dataset_name in datasets:
            for ids in masks:
                specs.append((dataset_name, ids, block == "B", LEARNER))
    runner.evaluate_many(specs, label="expanded dimension subset screen")

    results = {}
    for block, masks in subsets.items():
        rows = []
        datasets = ("cth", "ait") if block in ("B", "S") else ("ait",)
        for ids in masks:
            per_dataset = {}
            for dataset_name in datasets:
                baseline = runner.get(dataset_name, (), b_aux=False)
                score = runner.get(dataset_name, ids, b_aux=block == "B")
                per_dataset[dataset_name] = {
                    "metrics": score, "delta_vs_baseline": metric_delta(score, baseline)}
            rows.append({"block": block, "ids": list(ids), "dimension_count": len(ids),
                         "results": per_dataset})
        rows.sort(key=lambda row: (
            -minimum_gain([row["results"][d]["delta_vs_baseline"] for d in datasets]),
            -sum(row["results"][d]["delta_vs_baseline"]["hit1"]
                 + row["results"][d]["delta_vs_baseline"]["ba"] for d in datasets),
            len(row["ids"]), row["ids"],
        ))
        results[block] = rows
    return results


def shortlist(block, rows, limit=8):
    datasets = ("cth", "ait") if block in ("B", "S") else ("ait",)
    passing = []
    for row in rows:
        deltas = [row["results"][name]["delta_vs_baseline"] for name in datasets]
        if all(delta["hit1"] > 0 and delta["ba"] > 0 for delta in deltas):
            passing.append(row)
    if len(passing) < limit:
        pool = [row for row in rows if row not in passing]
        passing.extend(pool[:limit - len(passing)])
    chosen = passing[:limit]
    return [tuple(row["ids"]) for row in chosen]


def margin_for_candidate(runner, b_ids, s_ids, t_ids):
    candidates = {"B": b_ids, "S": s_ids, "T": t_ids}
    gains = []
    for dataset_name in ("cth", "ait"):
        blocks = "BS" if dataset_name == "cth" else "BST"
        baseline = runner.get(dataset_name, (), b_aux=False)
        singles = {}
        for block in blocks:
            if block == "T" and dataset_name == "cth":
                continue
            score = runner.get(dataset_name, candidates[block])
            singles[block] = score
            delta = metric_delta(score, baseline)
            gains.extend((delta["hit1"], delta["ba"]))
        pairs = {}
        for pair in combinations(blocks, 2):
            pair = "".join(pair)
            ids = tuple(dict.fromkeys(candidates[key] for key in pair))
            union = tuple(item for key in pair for item in candidates[key])
            pair_score = runner.get(dataset_name, union)
            pairs[pair] = pair_score
            for block in pair:
                delta = metric_delta(pair_score, singles[block])
                gains.extend((delta["hit1"], delta["ba"]))
        if dataset_name == "ait":
            full = runner.get(dataset_name, b_ids + s_ids + t_ids)
            for pair_score in pairs.values():
                delta = metric_delta(full, pair_score)
                gains.extend((delta["hit1"], delta["ba"]))
    return min(gains)


def candidate_score(runner, b_ids, s_ids, t_ids):
    ids = tuple(dict.fromkeys(b_ids + s_ids + t_ids))
    if not 10 <= len(ids) <= 20:
        return None
    margin = margin_for_candidate(runner, b_ids, s_ids, t_ids)
    block_counts = {block: sum(item.startswith(block) for item in ids) for block in "BST"}
    if any(count == 0 for count in block_counts.values()):
        return None
    return {"B": list(b_ids), "S": list(s_ids), "T": list(t_ids),
            "ids": list(ids), "dimension_count": len(ids), "screening_minimum_gate_margin": margin,
            "block_counts": block_counts}


def screen_factorials(runner, rows):
    selections = {block: shortlist(block, rows[block]) for block in "BST"}
    specs = []
    for pair in ("BS", "BT", "ST"):
        for left in selections[pair[0]]:
            for right in selections[pair[1]]:
                union = tuple(dict.fromkeys(left + right))
                specs.append(("ait", union, "B" in pair, LEARNER))
                if pair == "BS":
                    specs.append(("cth", union, True, LEARNER))
    triples = list(__import__("itertools").product(
        selections["B"], selections["S"], selections["T"]))
    for b_ids, s_ids, t_ids in triples:
        union = tuple(dict.fromkeys(b_ids + s_ids + t_ids))
        if 10 <= len(union) <= 20:
            specs.append(("ait", union, True, LEARNER))
    runner.evaluate_many(specs, label="paired-block and full-profile screen")

    profiles = []
    for b_ids, s_ids, t_ids in triples:
        candidate = candidate_score(runner, b_ids, s_ids, t_ids)
        if candidate is not None:
            profiles.append(candidate)
    profiles.sort(key=lambda row: (-row["screening_minimum_gate_margin"],
                                   row["dimension_count"], row["ids"]))
    return selections, profiles


def confirm(runner, candidates):
    output = []
    specs = []
    for candidate in candidates:
        ids = tuple(candidate["ids"])
        for dataset_name in ("cth", "ait"):
            blocks = "BS" if dataset_name == "cth" else "BST"
            for size in range(len(blocks) + 1):
                for chosen in combinations(blocks, size):
                    arm_ids = tuple(item for item in ids if any(item.startswith(k) for k in chosen))
                    if not chosen:
                        arm_ids = ()
                    specs.append((dataset_name, arm_ids, "B" in chosen, LEARNER))
    runner.evaluate_many(specs, draws=CONFIRM_DRAWS, label="100-draw Table 2 confirmation",
                         retain=True)

    for candidate in candidates:
        ids = tuple(candidate["ids"])
        record = {**candidate, "factorial": {}, "paired_intervals": {}}
        for dataset_name in ("cth", "ait"):
            blocks = "BS" if dataset_name == "cth" else "BST"
            baseline = runner.get(dataset_name, (), b_aux=False, draws=CONFIRM_DRAWS)
            arms = {}
            task_scores = {}
            for size in range(len(blocks) + 1):
                for chosen in combinations(blocks, size):
                    label = "Baseline" + ("+" + "+".join(chosen) if chosen else "")
                    arm_ids = tuple(item for item in ids if any(item.startswith(k) for k in chosen))
                    score = runner.get(dataset_name, arm_ids, b_aux="B" in chosen,
                                       draws=CONFIRM_DRAWS)
                    arms[label] = {"metrics": score, "delta_vs_baseline": metric_delta(score, baseline)}
                    task_scores[label] = score
            record["factorial"][dataset_name] = arms
            baseline_key = (dataset_name, (), False, CONFIRM_DRAWS, LEARNER)
            baseline_tasks = runner.task_cache[baseline_key]
            for label, score in task_scores.items():
                if label == "Baseline":
                    continue
                chosen = label.split("+")[1:]
                arm_ids = tuple(item for item in ids if any(item.startswith(k) for k in chosen))
                active_ids = tuple(item for item in ALL
                                   if item in arm_ids
                                   and item in runner.datasets[dataset_name].available)
                task_key = (dataset_name, active_ids, "B" in chosen,
                            CONFIRM_DRAWS, LEARNER)
                task_result = runner.task_cache[task_key]
                record["paired_intervals"].setdefault(dataset_name, {})[label] = paired_intervals(
                    task_result, baseline_tasks)
        record["passes_factorial_gates"] = factorial_gate(record["factorial"])
        output.append(record)
        print("100-draw profile", "+".join(candidate["ids"]),
              "gates", record["passes_factorial_gates"], flush=True)
    return output


def factorial_gate(factorial):
    def better(dataset_name, left, right):
        return all(factorial[dataset_name][left]["metrics"][metric] >
                   factorial[dataset_name][right]["metrics"][metric]
                   for metric in ("hit1", "ba"))

    cth = factorial["cth"]
    cth_pass = (better("cth", "Baseline+B", "Baseline") and
                better("cth", "Baseline+S", "Baseline") and
                better("cth", "Baseline+B+S", "Baseline+B") and
                better("cth", "Baseline+B+S", "Baseline+S"))
    ait = factorial["ait"]
    ait_pass = all(better("ait", f"Baseline+{block}", "Baseline") for block in "BST")
    for pair in ("B+S", "B+T", "S+T"):
        for block in pair.split("+"):
            ait_pass = ait_pass and better("ait", "Baseline+" + pair, "Baseline+" + block)
    for pair in ("B+S", "B+T", "S+T"):
        ait_pass = ait_pass and better("ait", "Baseline+B+S+T", "Baseline+" + pair)
    return {"cth": cth_pass, "ait": ait_pass, "all": cth_pass and ait_pass}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    global LEARNER, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--learner", choices=("xgb", "svm", "tree", "lr",
                                               "lr-c0.1", "lr-c10", "lr-c100", "anchor",
                                               "late", "late0.25", "late0.5", "interaction",
                                               "compact", "compact-interaction",
                                               "compact-c0.01", "compact-c0.02",
                                               "compact-c0.03", "compact-c0.05", "compact-c1"),
                        default="xgb")
    args = parser.parse_args()
    LEARNER = args.learner
    OUT = RESULTS_ROOT / "ait_specific" / LEARNER
    OUT.mkdir(parents=True, exist_ok=True)
    runner = Runner()
    print(f"Evaluating Baseline with {LEARNER.upper()} dimension augmentation", flush=True)
    diagnostics = feature_diagnostics(runner)
    write_json(OUT / "feature_diagnostics.json", diagnostics)
    block_rows = screen_block_subsets(runner)
    write_json(OUT / "block_screen_20draw.json", block_rows)
    shortlist_masks, screened_profiles = screen_factorials(runner, block_rows)
    (OUT / "screened_profiles.json").write_text(json.dumps(
        screened_profiles, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(f"Screened {sum(len(rows) for rows in block_rows.values())} AIT block subsets "
          f"and {len(all_subsets(BLOCKS['B'])) + len(all_subsets(BLOCKS['S']))} CTH B/S subsets; "
          f"found {len(screened_profiles)} profiles with 10–20 dimensions", flush=True)

    # Confirm a small, predeclared finalist set from the development screen.
    finalists = screened_profiles[:5]
    confirmed = confirm(runner, finalists) if finalists else []
    passing = [row for row in confirmed if row["passes_factorial_gates"]["all"]]
    selected = passing[0] if passing else None
    hashes = {name: sha256(ROOT / path) for name, path in {
        "evaluator": "research/experiments/bst_dimension_selection/evaluate.py",
        "screen": "research/experiments/bst_dimension_selection/full_table2_rerun.py",
        "feature_extractor": "attackagent/fingerprint_v2.py",
    }.items()}
    result = {
        "protocol": "research/experiments/bst_dimension_selection/ait_block_optimization_protocol.md",
        "baseline": "Equal-weight mean of training-fold command-unigram and action-bigram TF-IDF cosine similarities",
        "augmentation_learner": LEARNER,
        "reference_learner": REFERENCE_LEARNER,
        "screen_draws": SCREEN_DRAWS,
        "confirmation_draws": CONFIRM_DRAWS,
        "rejection_budget": REJECTION_BUDGET,
        "dimensions": {block: list(names) for block, names in BLOCKS.items()},
        "folds": {name: dataset.folds for name, dataset in runner.datasets.items()},
        "coverage": {name: dataset.coverage() for name, dataset in runner.datasets.items()},
        "provenance_sha256": hashes,
        "diagnostics": diagnostics,
        "block_screen": block_rows,
        "shortlist_masks": {key: [list(mask) for mask in value]
                            for key, value in shortlist_masks.items()},
        "screened_profiles": screened_profiles,
        "confirmed_profiles": confirmed,
        "selected_profile": selected,
    }
    write_json(OUT / "table2_full_rerun.json", result)
    print("Selected profile:", "+".join(selected["ids"]) if selected else "none passed the 100-draw gates",
          flush=True)


if __name__ == "__main__":
    main()
