#!/usr/bin/env python3
"""Evaluate a text-only reference on the frozen few-shot support splits.

The split manifest is shared with the already reported B/S adaptation analysis.
The TF-IDF vocabulary and classifier are fit only on source records plus the
labeled support tasks; held-out target tasks are never used for fitting.
"""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[4]
RUNNER = ROOT / "research/experiments/human_agent_bst_v3/few_shot_transfer/run.py"
HERE = Path(__file__).resolve().parent
RESULTS = ROOT / "research/results/human_agent_bst_v3/few_shot_transfer"


def load_protocol_module():
    spec = importlib.util.spec_from_file_location("fewshot_protocol", RUNNER)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def macro_ba(rows, predicted):
    values = []
    labels = np.asarray([int(row["y"]) for row in rows])
    for task in sorted({row["task"] for row in rows}):
        indices = [i for i, row in enumerate(rows) if row["task"] == task]
        task_y = labels[indices]
        if len(set(task_y)) == 2:
            values.append(float(balanced_accuracy_score(task_y, predicted[indices])))
    if not values:
        raise ValueError("Target test split has no both-role tasks")
    return float(np.mean(values)), values


def fit_predict(train, test, sample_weights):
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        token_pattern=r"(?u)\b[\w.+-]+\b",
        lowercase=True,
    )
    train_x = vectorizer.fit_transform([" ".join(row["commands"]) for row in train])
    test_x = vectorizer.transform([" ".join(row["commands"]) for row in test])
    train_y = np.asarray([int(row["y"]) for row in train])
    classifier = LogisticRegression(C=1.0, solver="liblinear", max_iter=2000,
                                    random_state=20261123)
    classifier.fit(train_x, train_y, sample_weight=sample_weights(train))
    return classifier.predict_proba(test_x)[:, 1]


def paired_task_delta(reference_rows, reference_pred, comparison_rows, comparison_pred):
    if [r["id"] for r in reference_rows] != [r["id"] for r in comparison_rows]:
        raise ValueError("Paired systems must use identical held-out traces")
    labels = np.asarray([int(row["y"]) for row in reference_rows])
    ref = np.asarray(reference_pred, dtype=int)
    comp = np.asarray(comparison_pred, dtype=int)
    by_task = []
    for task in sorted({row["task"] for row in reference_rows}):
        indices = [i for i, row in enumerate(reference_rows) if row["task"] == task]
        task_y = labels[indices]
        if len(set(task_y)) == 2:
            by_task.append(float(balanced_accuracy_score(task_y, comp[indices]) -
                                 balanced_accuracy_score(task_y, ref[indices])))
    return float(np.mean(by_task))


def main():
    protocol = load_protocol_module()
    data = protocol.build_rows()
    with (RESULTS / "splits.csv").open(newline="") as handle:
        splits = list(csv.DictReader(handle))
    with (RESULTS / "predictions.csv").open(newline="") as handle:
        original = list(csv.DictReader(handle))

    by_key = {}
    output_predictions = []
    for split in splits:
        direction = split["direction"]
        support_k = int(split["support_tasks"])
        repeat = int(split["repeat"])
        source_name, target_name = direction.split("_to_")
        source = data[source_name]
        target = data[target_name]
        support_ids = set(filter(None, split["support_task_ids"].split("|")))
        test_ids = set(filter(None, split["test_task_ids"].split("|")))
        support = [row for row in target if row["task"] in support_ids]
        test = [row for row in target if row["task"] in test_ids]
        train = source + support
        scores = fit_predict(train, test, protocol.sample_weights)
        predicted = (scores >= 0.5).astype(int)
        task_ba, _ = macro_ba(test, predicted)
        pooled_ba = float(balanced_accuracy_score(
            [int(row["y"]) for row in test], predicted))
        record = {
            "direction": direction,
            "support_tasks": support_k,
            "repeat": repeat,
            "support_trace_count": len(support),
            "test_trace_count": len(test),
            "test_task_count": len(test_ids),
            "task_macro_BA": task_ba,
            "pooled_BA": pooled_ba,
        }
        by_key[(direction, support_k, repeat)] = (test, scores, predicted, record)
        for row, score, pred in zip(test, scores, predicted):
            output_predictions.append({
                "direction": direction,
                "support_tasks": support_k,
                "repeat": repeat,
                "support_task_ids": split["support_task_ids"],
                "task": row["task"],
                "trace_id": row["id"],
                "label": int(row["y"]),
                "score": float(score),
                "prediction": int(pred),
            })

    original_index = {}
    for row in original:
        if row["arm"] == "integrated_BS_refit":
            key = (row["direction"], int(row["support_tasks"]), int(row["repeat"]), row["trace_id"])
            original_index[key] = int(row["prediction"])
    paired_deltas = {}
    summaries = {}
    for direction in sorted({row["direction"] for row in splits}):
        summaries[direction] = {}
        for support_k in sorted({int(row["support_tasks"]) for row in splits if row["direction"] == direction}):
            records = [value[3] for key, value in by_key.items()
                       if key[0] == direction and key[1] == support_k]
            values = np.asarray([r["task_macro_BA"] for r in records])
            summaries[direction][str(support_k)] = {
                "split_count": len(records),
                "mean_task_macro_BA": float(values.mean()),
                "split_P10_task_macro_BA": float(np.quantile(values, 0.10)),
                "split_P90_task_macro_BA": float(np.quantile(values, 0.90)),
                "mean_support_trace_count": float(np.mean([r["support_trace_count"] for r in records])),
                "mean_test_trace_count": float(np.mean([r["test_trace_count"] for r in records])),
                "mean_test_task_count": float(np.mean([r["test_task_count"] for r in records])),
            }
            split_deltas = []
            for key, (test, scores, predicted, _) in by_key.items():
                if key[0] != direction or key[1] != support_k:
                    continue
                original_pred = [original_index[(direction, support_k, key[2], row["id"])]
                                 for row in test]
                split_deltas.append(paired_task_delta(
                    test, predicted, test, np.asarray(original_pred, dtype=int)))
            paired_deltas.setdefault(direction, {})[str(support_k)] = {
                "integrated_BS_minus_TFIDF_mean_task_BA": float(np.mean(split_deltas)),
                "integrated_BS_minus_TFIDF_P10": float(np.quantile(split_deltas, 0.10)),
                "integrated_BS_minus_TFIDF_P90": float(np.quantile(split_deltas, 0.90)),
                "split_count": len(split_deltas),
            }

    metrics = {
        "status": "exploratory post-hoc TF-IDF comparator on the frozen few-shot splits",
        "protocol": "TF-IDF unigrams+bigrams with class-balanced equivalent sample weights; C=1 logistic regression, fixed threshold 0.5; fit vocabulary and model on source plus labeled support tasks only.",
        "support_test_policy": "Uses the exact 100-repeat task-disjoint support/test split manifest from the B/S few-shot experiment.",
        "results": summaries,
        "paired_comparison_to_integrated_BS_refit": paired_deltas,
        "hashes": {
            "runner": __import__("hashlib").sha256(RUNNER.read_bytes()).hexdigest(),
            "few_shot_splits": __import__("hashlib").sha256((RESULTS / "splits.csv").read_bytes()).hexdigest(),
            "few_shot_predictions": __import__("hashlib").sha256((RESULTS / "predictions.csv").read_bytes()).hexdigest(),
        },
    }
    (RESULTS / "tfidf_reference_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    with (RESULTS / "tfidf_reference_predictions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_predictions[0]))
        writer.writeheader()
        writer.writerows(output_predictions)
    print(json.dumps({
        direction: {
            k: round(v["mean_task_macro_BA"] * 100, 1)
            for k, v in rows.items()
        } for direction, rows in summaries.items()
    }, indent=2))
    print(json.dumps({
        direction: {k: {name: round(value * 100, 1) for name, value in row.items()
                        if name != "split_count"}
                    for k, row in rows.items()}
        for direction, rows in paired_deltas.items()
    }, indent=2))


if __name__ == "__main__":
    main()
