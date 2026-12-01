"""Search larger masks for positive joint B/S/T ablations on frozen galleries."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import itertools
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from research.experiments.bst_dimension_selection.evaluate import ALL, EPS, Dataset
from research.experiments.bst_dimension_selection.run import (
    DATASETS, GUARD_METRICS, MIN_HIT_GAIN, NEW, delta, factorial, provenance,
    summary_only, verification, write_json,
)

MIN_DIMENSIONS = 14
MAX_DIMENSIONS = 20
MIN_BLOCK_GAIN = .01
SEED = 20261130
CALIBRATIONS = (1., .75, .50)
BLOCKS = {"cth": "BS", "ait": "BST"}


def masks_from(previous):
    """Combine evidence from the earlier screen with fresh seeded balanced masks."""
    eligible = [entry for size, level in previous["beam_levels"].items()
                if MIN_DIMENSIONS <= int(size) <= MAX_DIMENSIONS for entry in level]
    by_hit = sorted(eligible, key=lambda r: min(d["hit1"] for d in r["versus_E"].values()), reverse=True)
    by_errors = sorted(eligible, key=lambda r: tuple(r["order"]))
    prior = [tuple(r["ids"]) for r in by_hit[:36] + by_errors[:24]]
    prior += [tuple(level[0]["ids"]) for size, level in previous["beam_levels"].items()
              if MIN_DIMENSIONS <= int(size) <= MAX_DIMENSIONS]

    rng = np.random.default_rng(SEED)
    known = [set(previous["review"][0]["ids"])]
    known.extend(set(r["ids"]) for r in by_hit[:5])
    sampled = []
    for size in range(MIN_DIMENSIONS, MAX_DIMENSIONS + 1):
        # Join the previous compact configuration with measured optional dimensions.
        base = known[0]
        extras = [item for item in ALL if item not in base]
        for _ in range(12):
            candidate = base | set(rng.choice(extras, size=size - len(base), replace=False))
            sampled.append(tuple(item for item in ALL if item in candidate))
        # Also explore replacements, keeping timing available and both other blocks substantial.
        for _ in range(14):
            anchor = known[int(rng.integers(len(known)))]
            weights = np.array([1.6 if item in anchor else 1 for item in ALL])
            candidate = set(rng.choice(ALL, size=size, replace=False, p=weights / weights.sum()))
            if all(sum(item.startswith(block) for item in candidate) >= 3 for block in "BST"):
                sampled.append(tuple(item for item in ALL if item in candidate))
    return list(dict.fromkeys(prior + sampled))


class Experiment:
    def __init__(self, datasets, executor):
        self.datasets = datasets
        self.executor = executor
        self.cache = {}

    def fill(self, jobs):
        pending = {
            job: self.executor.submit(self.datasets[job[0]].evaluate, job[1], job[3],
                                      include_legacy=job[3] == 100, rejection_budget=job[2],
                                      retain=job[3] == 100)
            for job in dict.fromkeys(jobs) if job not in self.cache
        }
        for job, future in pending.items():
            self.cache[job] = future.result()

    def fill_full(self, masks, budgets, repetitions):
        self.fill((n, d.arm(mask), budget, repetitions)
                  for mask in masks for n, d in self.datasets.items() for budget in budgets)

    def contrasts(self, mask, budget, repetitions):
        out = {}
        for n, d in self.datasets.items():
            ref = self.cache[n, d.arm(()), 1., repetitions]
            out[n] = delta(self.cache[n, d.arm(mask), budget, repetitions], ref)
        return out

    def fill_blocks(self, candidates, repetitions):
        self.fill((n, d.arm(tuple(item for item in mask if item[0] != b)), budget, repetitions)
                  for mask, budget in candidates for n, d in self.datasets.items() for b in BLOCKS[n])

    def block_losses(self, mask, budget, repetitions):
        losses = {}
        for n, d in self.datasets.items():
            full = self.cache[n, d.arm(mask), budget, repetitions]["guarded"]["hit1"]
            losses[n] = {}
            for b in BLOCKS[n]:
                minus = d.arm(tuple(item for item in mask if item[0] != b))
                losses[n][b] = full - self.cache[n, minus, budget, repetitions]["guarded"]["hit1"]
        return losses

    def scalars(self, mask, budget):
        self.fill((n, d.arm(mask).without(item), 1., 20) for n, d in self.datasets.items()
                  for item in mask if item in d.available)
        return {
            item: float(np.mean([
                self.cache[n, d.arm(mask), budget, 20]["guarded"]["hit1"]
                - self.cache[n, d.arm(mask).without(item), budget, 20]["guarded"]["hit1"]
                for n, d in self.datasets.items() if item in d.available
            ])) for item in mask
        }


def error_excess(contrasts):
    return max(0., *(d[k] for d in contrasts.values() for k in GUARD_METRICS))


def hit_floor(contrasts):
    return min(d["hit1"] for d in contrasts.values())


def block_floor(blocks):
    return min(value for losses in blocks.values() for value in losses.values())


def screen_order(contrasts):
    return (round(max(0., MIN_HIT_GAIN - hit_floor(contrasts)) + error_excess(contrasts), 12),
            -hit_floor(contrasts), error_excess(contrasts))


def verify_full(experiment, candidate):
    mask, budget = candidate["ids"], candidate["budget"]
    experiment.fill_full([(), mask], [1., budget], 100)
    experiment.fill_blocks([(mask, budget)], 100)
    contrasts = experiment.contrasts(mask, budget, 100)
    blocks = experiment.block_losses(mask, budget, 100)
    arms = {}
    for n, d in experiment.datasets.items():
        arms[n] = {}
        arm_specs = list(factorial(d, mask))
        experiment.fill((n, arm, budget, 100) for _, arm in arm_specs)
        for label, arm in arm_specs:
            same_budget = experiment.cache[n, arm, budget, 100]
            arms[n][label] = summary_only(same_budget)
            arms[n][label]["tasks"] = same_budget["tasks"]
    return {**candidate, "deltas_100": contrasts, "block_losses_100": blocks,
            "meets_main_gate": hit_floor(contrasts) >= MIN_HIT_GAIN
            and error_excess(contrasts) <= EPS and block_floor(blocks) >= MIN_BLOCK_GAIN,
            "every_dimension_positive": all(v > EPS for v in candidate["scalar_gains"].values()),
            "factorial_100": arms}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "research/results/bst_expanded_blocks")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    prior = json.loads((NEW / "screening.json").read_text())
    masks = masks_from(prior)
    datasets = {name: Dataset(name) for name in DATASETS}
    args.out.mkdir(parents=True, exist_ok=True)
    verification(datasets)
    provenance(args.out, datasets)
    print(f"Screening {len(masks)} masks from {MIN_DIMENSIONS} to {MAX_DIMENSIONS} dimensions", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        exp = Experiment(datasets, executor)
        exp.fill_full([()], [1.], 20)
        exp.fill_full(masks, [1.], 20)
        decision_near = sorted(masks, key=lambda m: screen_order(exp.contrasts(m, 1., 20)))[:30]
        ranked = sorted(masks, key=lambda m: hit_floor(exp.contrasts(m, 1., 20)), reverse=True)[:30]
        finalists = list(dict.fromkeys(ranked + decision_near))
        print(f"Checking block removals and conservative calibration for {len(finalists)} masks", flush=True)
        exp.fill_blocks([(m, 1.) for m in finalists], 20)
        exp.fill_full(finalists, CALIBRATIONS[1:], 20)

        checks = []
        for mask in finalists:
            blocks = exp.block_losses(mask, 1., 20)
            alternatives = [(budget, exp.contrasts(mask, budget, 20)) for budget in CALIBRATIONS]
            budget, metrics = min(alternatives, key=lambda entry: (
                *screen_order(entry[1]), -entry[0]))
            shortfall = max(0., MIN_BLOCK_GAIN - block_floor(blocks))
            checks.append({"ids": mask, "budget": budget, "deltas_20": metrics,
                           "block_losses_20": blocks, "calibration_grid": dict(alternatives),
                           "shortfall": shortfall})
        checks.sort(key=lambda c: (round(screen_order(c["deltas_20"])[0] + c["shortfall"], 12),
                                   -block_floor(c["block_losses_20"]), -len(c["ids"]), c["ids"]))
        for candidate in checks[:8]:
            candidate["scalar_gains"] = exp.scalars(candidate["ids"], candidate["budget"])
            print("Candidate", "".join(candidate["ids"]), candidate["budget"],
                  "Hit gain", round(100 * hit_floor(candidate["deltas_20"]), 2),
                  "block gain", round(100 * block_floor(candidate["block_losses_20"]), 2),
                  "worst error", round(100 * error_excess(candidate["deltas_20"]), 2),
                  "positive scalars", sum(v > EPS for v in candidate["scalar_gains"].values()),
                  flush=True)

        write_json(args.out / "screening.json", {
            "seed": SEED, "minimum_dimensions": MIN_DIMENSIONS, "maximum_dimensions": MAX_DIMENSIONS,
            "minimum_block_hit_gain": MIN_BLOCK_GAIN, "calibration_budget_fractions": CALIBRATIONS,
            "initial_masks": masks, "screened_finalists": checks,
        })
        # The 100-draw checks use the fixed main evaluation seed and all prior gates.
        confirmed = [verify_full(exp, candidate) for candidate in checks[:8]]
        eligible = [c for c in confirmed if c["meets_main_gate"] and c["every_dimension_positive"]]
        write_json(args.out / "evaluation.json", {"passed": bool(eligible), "verified_masks": confirmed,
                                                 "selected": eligible[0]["ids"] if eligible else None})
        for candidate in confirmed:
            print("100 draws", "".join(candidate["ids"]),
                  "Hit gain", round(100 * hit_floor(candidate["deltas_100"]), 2),
                  "block gain", round(100 * block_floor(candidate["block_losses_100"]), 2),
                  "worst error", round(100 * error_excess(candidate["deltas_100"]), 2),
                  "passed", candidate["meets_main_gate"] and candidate["every_dimension_positive"],
                  flush=True)


if __name__ == "__main__":
    main()
