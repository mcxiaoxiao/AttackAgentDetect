#!/usr/bin/env python3
"""Task-disjoint sensitivity to a small labeled target-side threshold calibration."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "research/results/human_agent_bst_v3/pooled"
PREDICTIONS = OUT / "cross_dataset_predictions.csv"
REPEATS = 100


def task_macro_ba(rows: list[dict[str, str]], threshold: float) -> float:
    per_task = []
    for task in sorted({row["task"] for row in rows}):
        subset = [row for row in rows if row["task"] == task]
        y = np.asarray([int(row["label"]) for row in subset])
        score = np.asarray([float(row["score"]) for row in subset])
        per_task.append(balanced_accuracy_score(y, score >= threshold))
    return float(np.mean(per_task))


def select_threshold(rows: list[dict[str, str]]) -> float:
    scores = np.sort(np.unique([float(row["score"]) for row in rows]))
    candidates = np.r_[0.0, (scores[1:] + scores[:-1]) / 2.0, 1.0]
    values = [task_macro_ba(rows, float(t)) for t in candidates]
    best = max(values)
    # Deterministic tie-break toward the predeclared source threshold.
    return min((float(t) for t, value in zip(candidates, values)
                if np.isclose(value, best)), key=lambda t: abs(t - 0.5))


with PREDICTIONS.open() as handle:
    all_rows = list(csv.DictReader(handle))

panels = {
    "AIT_to_CTH": {"seed": 20261124, "calibration_tasks_per_fold": 8},
    "CTH_to_AIT": {"seed": 20261125, "calibration_tasks_per_fold": 2},
}
result = {
    "status": "exploratory supervised target-threshold sensitivity; not zero-shot transfer",
    "source_model": "frozen source-only model and feature selection from cross_dataset_predictions.csv",
    "outer_design": "100 repetitions of three task-disjoint target folds; within each fold, calibration tasks are sampled only from the two non-test folds",
    "threshold_rule": "maximize calibration-task-macro balanced accuracy over score midpoints; ties choose the value nearest 0.5",
    "fixed_threshold": 0.5,
    "panels": {},
}

for panel, config in panels.items():
    rows = [row for row in all_rows if row["panel"] == panel]
    tasks = np.asarray(sorted({row["task"] for row in rows}))
    rng = np.random.default_rng(config["seed"])
    repeat_scores = []
    thresholds = []
    for _ in range(REPEATS):
        folds = np.array_split(rng.permutation(tasks), 3)
        fixed_test_scores = []
        calibrated_test_scores = []
        for test_tasks_array in folds:
            test_tasks = set(test_tasks_array.tolist())
            remaining = [task for task in tasks if task not in test_tasks]
            calibration_tasks = set(rng.choice(
                remaining,
                size=config["calibration_tasks_per_fold"],
                replace=False,
            ).tolist())
            calibration = [row for row in rows if row["task"] in calibration_tasks]
            test = [row for row in rows if row["task"] in test_tasks]
            threshold = select_threshold(calibration)
            thresholds.append(threshold)
            fixed_test_scores.append(task_macro_ba(test, 0.5))
            calibrated_test_scores.append(task_macro_ba(test, threshold))
        repeat_scores.append([
            float(np.mean(fixed_test_scores)),
            float(np.mean(calibrated_test_scores)),
        ])

    matrix = np.asarray(repeat_scores)
    threshold_quantiles = np.quantile(thresholds, [0.25, 0.5, 0.75])
    result["panels"][panel] = {
        "target_tasks": int(len(tasks)),
        "calibration_tasks_per_fold": int(config["calibration_tasks_per_fold"]),
        "repeats": REPEATS,
        "fixed_0_5_mean_task_macro_BA": float(matrix[:, 0].mean()),
        "calibrated_mean_task_macro_BA": float(matrix[:, 1].mean()),
        "mean_gain_percentage_points": float(100 * (matrix[:, 1] - matrix[:, 0]).mean()),
        "repeat_distribution_10_50_90": np.quantile(
            matrix[:, 1], [0.1, 0.5, 0.9]
        ).tolist(),
        "selected_threshold_q25_median_q75": threshold_quantiles.tolist(),
        "split_distribution_is_not_a_confidence_interval": True,
    }

(OUT / "target_threshold_calibration.json").write_text(
    json.dumps(result, indent=2) + "\n"
)
print(json.dumps(result, indent=2))
