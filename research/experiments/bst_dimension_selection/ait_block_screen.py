"""Screen observed B/S/T subsets for task-held-out AIT block additions."""

from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from research.experiments.bst_dimension_selection.evaluate import Dataset, METRICS
from research.experiments.bst_dimension_selection.run import write_json
from attackagent.fingerprint_v2 import B_NAMES, S_NAMES, T_NAMES

OUT = ROOT / "research/results/bst_ait_block_optimization"
SCREEN_DRAWS = 20
WORKERS = 6
LEARNER = "xgb"
BLOCKS = {"B": B_NAMES, "S": S_NAMES, "T": T_NAMES[:6]}


def subsets(names):
    for size in range(1, len(names) + 1):
        yield from combinations(names, size)


def effects(result, baseline):
    return {metric: result[metric] - baseline[metric] for metric in METRICS}


def pass_primary(delta):
    return delta["hit1"] > 0 and delta["ba"] > 0


def pass_guards(delta):
    return delta["fmr"] <= 0 and delta["no_match_accept"] <= 0


def order(row):
    delta = row["delta_vs_baseline"]
    return (
        not (pass_primary(delta) and pass_guards(delta)),
        not pass_primary(delta),
        round(min(delta["hit1"], delta["ba"]), 12),
        round((delta["hit1"] + delta["ba"]) / 2, 12),
        -round(max(delta["fmr"], delta["no_match_accept"]), 12),
        -len(row["ids"]),
        row["ids"],
    )


def run_dataset(dataset, block_masks, workers):
    baseline_result = dataset.evaluate(
        dataset.arm(()), repetitions=SCREEN_DRAWS, learner=LEARNER,
        include_legacy=False,
    )
    baseline = baseline_result["guarded"]
    jobs = [(block, tuple(mask)) for block, masks in block_masks.items() for mask in masks]
    rows = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            (block, ids): executor.submit(
                dataset.evaluate, dataset.arm(ids), repetitions=SCREEN_DRAWS,
                learner=LEARNER, include_legacy=False,
            )
            for block, ids in jobs
        }
        for index, ((block, ids), future) in enumerate(futures.items(), 1):
            result = future.result()["guarded"]
            rows.append({
                "block": block,
                "ids": ids,
                "dimension_count": len(ids),
                "metrics": result,
                "delta_vs_baseline": effects(result, baseline),
            })
            if index % 50 == 0 or index == len(futures):
                print(f"{dataset.name}: scored {index}/{len(futures)} block subsets", flush=True)
    rows.sort(key=order)
    by_block = {
        block: [row for row in rows if row["block"] == block]
        for block in block_masks
    }
    return {
        "dataset": dataset.name,
        "learner": LEARNER,
        "draws_per_query": SCREEN_DRAWS,
        "baseline_metrics": baseline,
        "counts": {block: len(values) for block, values in by_block.items()},
        "screened_subsets": rows,
        "ranked_by_block": by_block,
        "top_primary_and_guarded": {
            block: [row for row in values if pass_primary(row["delta_vs_baseline"])
                    and pass_guards(row["delta_vs_baseline"])][:20]
            for block, values in by_block.items()
        },
        "top_primary": {
            block: [row for row in values if pass_primary(row["delta_vs_baseline"])][:20]
            for block, values in by_block.items()
        },
    }


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    masks = {block: list(subsets(names)) for block, names in BLOCKS.items()}
    print("Screening", sum(map(len, masks.values())), "AIT block subsets", flush=True)
    ait = run_dataset(Dataset("ait"), masks, WORKERS)
    hashes = {
        "screen_script": file_hash(Path(__file__)),
        "evaluator": file_hash(Path(__file__).with_name("evaluate.py")),
        "feature_implementation": file_hash(ROOT / "attackagent/fingerprint_v2.py"),
    }
    write_json(OUT / "block_screen_xgb_20.json", {
        "protocol": str(Path(__file__).with_name("ait_block_optimization_protocol.md").relative_to(ROOT)),
        "reference": "unchanged command/action-bigram TF-IDF pair scorer, labelled Baseline",
        "learner": LEARNER,
        "draws_per_query": SCREEN_DRAWS,
        "seed": 20261130,
        "features_by_block": {block: list(names) for block, names in BLOCKS.items()},
        "task_folds": Dataset("ait").folds,
        "provenance_sha256": hashes,
        "ait": ait,
    })
    for block in BLOCKS:
        passing = ait["top_primary_and_guarded"][block]
        primary = ait["top_primary"][block]
        print(f"{block}: {len(passing)} pass Hit@1+BA+FMR+no-match; "
              f"{len(primary)} pass Hit@1+BA", flush=True)
        for row in (passing or primary)[:5]:
            d = row["delta_vs_baseline"]
            print(" ", "+".join(row["ids"]),
                  f"Hit@1 {d['hit1']*100:+.2f}pp, BA {d['ba']*100:+.2f}pp, "
                  f"FMR {d['fmr']*100:+.2f}pp, no-match {d['no_match_accept']*100:+.2f}pp",
                  flush=True)


if __name__ == "__main__":
    main()
