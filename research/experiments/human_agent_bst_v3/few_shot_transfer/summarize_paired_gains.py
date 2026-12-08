#!/usr/bin/env python3
"""Summarize paired split-level gains from the few-shot test predictions."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
PREDICTIONS = ROOT / "research/results/human_agent_bst_v3/few_shot_transfer/predictions.csv"
OUT = PREDICTIONS.parent / "paired_gain_metrics.json"


def quantile(values, q):
    values = sorted(values)
    if len(values) == 1:
        return values[0]
    pos = (len(values) - 1) * q
    left = int(pos)
    fraction = pos - left
    return values[left] * (1 - fraction) + values[left + 1] * fraction


def main():
    task_rows = defaultdict(list)
    with PREDICTIONS.open() as handle:
        for row in csv.DictReader(handle):
            key = (row["direction"], int(row["support_tasks"]), int(row["repeat"]),
                   row["arm"], row["task"])
            task_rows[key].append((int(row["label"]), int(row["prediction"])))
    split_task_ba = defaultdict(list)
    for (direction, support, repeat, arm, _task), rows in task_rows.items():
        human = [pred for label, pred in rows if label == 0]
        agent = [pred for label, pred in rows if label == 1]
        if not human or not agent:
            raise ValueError("A task-level BA requires both record-source labels")
        ba = (sum(pred == 0 for pred in human) / len(human)
              + sum(pred == 1 for pred in agent) / len(agent)) / 2
        split_task_ba[(direction, support, repeat, arm)].append(ba)
    split_scores = {key: sum(values) / len(values)
                    for key, values in split_task_ba.items()}
    results = {}
    for direction in sorted({key[0] for key in split_scores}):
        results[direction] = {}
        for support in sorted({key[1] for key in split_scores if key[0] == direction}):
            repeats = sorted({key[2] for key in split_scores
                              if key[:2] == (direction, support)})
            comparisons = {}
            for baseline in ("compact_BS_refit", "integrated_BS_threshold_only"):
                differences = [split_scores[(direction, support, repeat, "integrated_BS_refit")]
                               - split_scores[(direction, support, repeat, baseline)]
                               for repeat in repeats]
                comparisons[baseline] = {
                    "mean_gain_percentage_points": 100 * sum(differences) / len(differences),
                    "split_P10_gain_percentage_points": 100 * quantile(differences, 0.10),
                    "split_P90_gain_percentage_points": 100 * quantile(differences, 0.90),
                    "fraction_of_splits_with_positive_gain": sum(x > 0 for x in differences) / len(differences),
                    "fraction_of_splits_tied": sum(x == 0 for x in differences) / len(differences),
                    "split_count": len(differences),
                    "range_is_confidence_interval": False,
                }
            results[direction][str(support)] = comparisons
    payload = {
        "status": "paired repeated-split sensitivity; not confirmatory inference",
        "estimand": "difference in target-task-macro BA on identical support/test task splits",
        "input_sha256": hashlib.sha256(PREDICTIONS.read_bytes()).hexdigest(),
        "comparisons": results,
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
