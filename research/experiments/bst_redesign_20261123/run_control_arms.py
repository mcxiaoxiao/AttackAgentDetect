#!/usr/bin/env python3
"""Rerun length/presence and command-overlap controls on candidate-2 folds."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from research.experiments.bst_redesign_20261123.candidate2 import run as candidate

OUT = ROOT / "research/results/bst_redesign_20261123_controls"
ARM_BLOCKS = {
    "E": (),
    "BS": ("B", "S"),
    "BST": ("B", "S", "T"),
    "C": (),
    "CBS": ("B", "S"),
    "CBST": ("B", "S", "T"),
    "WS": ("W", "S"),
    "WST": ("W", "S", "T"),
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def matrix(evidence, blocks, control, arm):
    parts = [evidence]
    if arm.startswith("C"):
        parts.append(control)
    parts.extend(blocks[key] for key in ARM_BLOCKS[arm])
    return np.column_stack(parts)


def missing_mask(missing, arm, n):
    keys = ARM_BLOCKS[arm]
    if not keys:
        return np.zeros(n, dtype=bool)
    return np.logical_or.reduce([missing[key] for key in keys])


def run_dataset(dataset: str, repetitions: int) -> None:
    rows, tasks, folds = candidate.base.build_cth() if dataset == "cth" else candidate.base.build_ait()
    minimum = 2 if dataset == "cth" else 4
    arms = ("E", "BS", "C", "CBS", "WS") if dataset == "cth" else ("E", "BST", "C", "CBST", "WST")
    output_dir = OUT / dataset
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []

    for fold in range(3):
        train = [i for i, row in enumerate(rows) if folds[row["task"]] != fold]
        test = [i for i, row in enumerate(rows) if folds[row["task"]] == fold]
        gallery = candidate.galleries(rows, test, fold, repetitions)
        test_pairs = [(a, b, 0) for a, b, _, _ in gallery]
        train_pairs = candidate.pairs(rows, train, "mode")
        y = np.asarray([pair[2] for pair in train_pairs])
        weights = candidate.weights_for(rows, train_pairs)
        feature_map = candidate.make_features(rows, train, minimum)
        e, blocks, missing, control = feature_map(train_pairs)
        te, tb, tm, tc = feature_map(test_pairs)

        inner = []
        for inner_fold in sorted({folds[rows[i]["task"]] for i in train}):
            fit = [i for i in train if folds[rows[i]["task"]] != inner_fold]
            val = [i for i in train if folds[rows[i]["task"]] == inner_fold]
            fit_pairs = candidate.pairs(rows, fit, "mode")
            val_pairs = candidate.pairs(rows, val, "mode")
            fmap = candidate.make_features(rows, fit, minimum)
            ie, ib, im, ic = fmap(fit_pairs)
            ve, vb, vm, vc = fmap(val_pairs)
            iy = np.asarray([pair[2] for pair in fit_pairs])
            vy = np.asarray([pair[2] for pair in val_pairs])
            iw = candidate.weights_for(rows, fit_pairs)
            e_score = candidate.model_scores("xgb", ie, iy, ve, iw)
            inner.append((ie, ib, ve, vb, vm, iy, vy, iw, e_score, ic, vc))

        outer_e = candidate.model_scores("xgb", e, y, te, weights)
        validation_y = np.concatenate([item[6] for item in inner])
        validation_e = np.concatenate([item[8] for item in inner])
        e_threshold = candidate.base.threshold(validation_y, validation_e)

        for arm in arms:
            if arm == "E":
                scores = outer_e
                threshold = e_threshold
                fallback = np.zeros(len(test_pairs), dtype=bool)
            else:
                x = matrix(e, blocks, control, arm)
                xt = matrix(te, tb, tc, arm)
                raw_scores = candidate.model_scores("xgb", x, y, xt, weights)
                fallback = missing_mask(tm, arm, len(test_pairs))
                scores = np.where(fallback, outer_e, raw_scores)

                oof_scores, oof_missing = [], []
                for ie, ib, ve, vb, vm, iy, vy, iw, _es, ic, vc in inner:
                    ix = matrix(ie, ib, ic, arm)
                    vx = matrix(ve, vb, vc, arm)
                    oof_scores.append(candidate.model_scores("xgb", ix, iy, vx, iw))
                    oof_missing.append(missing_mask(vm, arm, len(vy)))
                oof = np.concatenate(oof_scores)
                missing_validation = np.concatenate(oof_missing)
                try:
                    threshold = candidate.base.threshold(
                        validation_y, oof, missing_validation, validation_e >= e_threshold
                    )
                except ValueError:
                    threshold = float("inf")

            for index, (a, b, replicate, position) in enumerate(gallery):
                cutoff = e_threshold if fallback[index] else threshold
                records.append({
                    "dataset": dataset,
                    "fold": fold,
                    "target": "mode",
                    "learner": "xgb",
                    "arm": arm,
                    "query_id": rows[a]["id"],
                    "candidate_id": rows[b]["id"],
                    "query_task": rows[a]["task"],
                    "candidate_task": rows[b]["task"],
                    "query_mode": rows[a]["mode"],
                    "candidate_mode": rows[b]["mode"],
                    "replicate": replicate,
                    "position": position,
                    "same_task": int(rows[a]["task"] == rows[b]["task"]),
                    "label": int(rows[a]["task"] == rows[b]["task"] and rows[a]["mode"] == rows[b]["mode"]),
                    "score": float(scores[index]),
                    "baseline_score": float(outer_e[index]),
                    "threshold": float(cutoff),
                    "predicted_link": int(scores[index] >= cutoff),
                    "fallback": int(fallback[index]),
                })
        print(dataset, "fold", fold, "galleries", len(gallery) // 4, flush=True)

    pred_path = output_dir / f"{dataset}_predictions.csv.gz"
    with gzip.open(pred_path, "wt", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    manifest = {
        "status": "exploratory control rerun on frozen candidate-2 task folds and gallery generator",
        "dataset": dataset,
        "tasks": len(tasks),
        "traces": len(rows),
        "repetitions": repetitions,
        "arms": list(arms),
        "feature_blocks": ARM_BLOCKS,
        "control_runner_sha256": digest(Path(__file__)),
        "protocol_source": str(Path(candidate.__file__).relative_to(ROOT)),
        "protocol_source_sha256": digest(Path(candidate.__file__)),
        "feature_source_sha256": digest(ROOT / "research/experiments/bst_redesign_20261123/features.py"),
        "predictions_sha256": digest(pred_path),
        "outer_folds": folds,
    }
    (output_dir / f"{dataset}_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("cth", "ait", "both"), default="both")
    parser.add_argument("--repetitions", type=int, default=100)
    args = parser.parse_args()
    for dataset in (("cth", "ait") if args.dataset == "both" else (args.dataset,)):
        run_dataset(dataset, args.repetitions)


if __name__ == "__main__":
    main()
