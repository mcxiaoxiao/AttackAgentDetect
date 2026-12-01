"""Review local additions and replacements around the expanded B/S/T candidates."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from research.experiments.bst_dimension_selection.evaluate import ALL, EPS, Dataset
from research.experiments.bst_dimension_selection.expand import (
    Experiment, MAX_DIMENSIONS, MIN_DIMENSIONS, MIN_BLOCK_GAIN, block_floor,
    error_excess, hit_floor, screen_order, verify_full,
)
from research.experiments.bst_dimension_selection.run import DATASETS, MIN_HIT_GAIN, write_json

RESULTS = ROOT / "research/results/bst_expanded_blocks"
BUDGET = .75


def local_masks(document):
    proposals = set()
    for candidate in document["verified_masks"]:
        if not (candidate["meets_main_gate"] or candidate["every_dimension_positive"]):
            continue
        ids = set(candidate["ids"])
        extras = set(ALL) - ids
        weak = {k for k, v in candidate["scalar_gains"].items() if v <= EPS}
        if candidate["every_dimension_positive"] or len(weak) <= 2:
            for item in (weak or ids):
                proposals.update(frozenset((ids - {item}) | {extra}) for extra in extras)
            proposals.update(frozenset(ids | {extra}) for extra in extras)
            if 1 < len(weak) <= 2:
                proposals.update(frozenset((ids - weak) | {extra}) for extra in extras)
        proposals.update(frozenset(ids - {item}) for item in (weak or ids))
        if 1 < len(weak) <= 2:
            proposals.add(frozenset(ids - weak))
        elif len(weak) > 2:
            proposals.update(frozenset(ids - set(remove)) for remove in combinations(sorted(weak), 2))
    return sorted({
        tuple(i for i in ALL if i in mask) for mask in proposals
        if MIN_DIMENSIONS <= len(mask) <= MAX_DIMENSIONS
        and all(sum(item.startswith(block) for item in mask) >= 3 for block in "BST")
    })


def combined_order(experiment, mask):
    metrics = experiment.contrasts(mask, BUDGET, 20)
    blocks = experiment.block_losses(mask, BUDGET, 20)
    hit_short = max(0., MIN_HIT_GAIN - hit_floor(metrics))
    block_short = max(0., MIN_BLOCK_GAIN - block_floor(blocks))
    return (round(hit_short + block_short + error_excess(metrics), 12),
            -block_floor(blocks), -hit_floor(metrics), -len(mask), mask)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RESULTS / "evaluation.json")
    parser.add_argument("--output", type=Path, default=RESULTS / "refinement.json")
    args = parser.parse_args()
    document = json.loads(args.input.read_text())
    masks = local_masks(document)
    data = {name: Dataset(name) for name in DATASETS}
    print(f"Re-evaluating {len(masks)} nearby masks", flush=True)
    with ThreadPoolExecutor(max_workers=6) as executor:
        exp = Experiment(data, executor)
        exp.fill_full([()], [1.], 20)
        exp.fill_full(masks, [BUDGET], 20)
        shortlist = sorted(masks, key=lambda m: screen_order(exp.contrasts(m, BUDGET, 20)))[:35]
        exp.fill_blocks([(m, BUDGET) for m in shortlist], 20)
        shortlist.sort(key=lambda mask: combined_order(exp, mask))
        reviewed = []
        for mask in shortlist[:15]:
            effects = exp.scalars(mask, BUDGET)
            row = {"ids": mask, "budget": BUDGET, "scalar_gains": effects,
                   "deltas_20": exp.contrasts(mask, BUDGET, 20),
                   "block_losses_20": exp.block_losses(mask, BUDGET, 20)}
            reviewed.append(row)
            print("Review", "".join(mask), len(mask), round(100 * hit_floor(row["deltas_20"]), 2),
                  round(100 * block_floor(row["block_losses_20"]), 2),
                  sum(v > EPS for v in effects.values()), flush=True)
        reviewed.sort(key=lambda r: (
            sum(v <= EPS for v in r["scalar_gains"].values()), combined_order(exp, r["ids"])))
        confirmed = [verify_full(exp, row) for row in reviewed[:6]]
        passed = [row for row in confirmed if row["meets_main_gate"] and row["every_dimension_positive"]]
        write_json(args.output, {"search_masks": masks, "reviewed": reviewed, "verified": confirmed,
                                 "selected": passed[0]["ids"] if passed else None})
        for row in confirmed:
            print("100 draws", "".join(row["ids"]), round(100 * hit_floor(row["deltas_100"]), 2),
                  round(100 * block_floor(row["block_losses_100"]), 2),
                  round(100 * error_excess(row["deltas_100"]), 2),
                  row["meets_main_gate"], row["every_dimension_positive"], flush=True)


if __name__ == "__main__":
    main()
