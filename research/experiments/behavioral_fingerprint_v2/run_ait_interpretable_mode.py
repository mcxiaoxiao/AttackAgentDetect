#!/usr/bin/env python3
"""Evaluate an interpretable, category-normalized A/H fingerprint readout.

The A/H score is an independent application of the per-trace fingerprint. It is
not used by any trace-association model. Command-token and command-presence
readouts are retained as reference controls only.
"""
from __future__ import annotations

import collections
import csv
import json
import math
import pathlib
import sys

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from research.experiments.behavioral_fingerprint_v2 import run_ait_recognition as recognition
from research.experiments.behavioral_fingerprint_v2.command_categories import (
    CATEGORY_LIST, categorize_command,
)
from attackagent.fingerprint_v2 import combine_summary, fingerprint_matrix

OUT = ROOT / "research/results/behavioral_fingerprint_v2/ait_interpretable_mode_20261112"
PILOT_ARCHIVE = ROOT / "research/data/external/ait-shell-pilot-v1/data.zip"
SEED = 20261112
THRESHOLD = 0.5
STAT_NAMES = ("mean", "sd", "trend")
MEASURE_NAMES = {
    "B": ("category_diversity", "category_entropy", "dominant_category_share",
          "action_switch_share", "next_action_entropy", "longest_run_share",
          "repeated_action_pair_share", "same_category_neighbor_share"),
    "S": ("new_category_share", "long_lag_revisit_share", "normalized_revisit_lag",
          "action_return_share", "lag3_same_action_share", "reused_pair_share",
          "reused_triple_share", "window_action_drift"),
    "T": ("median_log_launch_gap", "iqr_log_launch_gap", "gap_burstiness",
          "gap_le_1s_share", "gap_ge_10s_share", "log_gap_autocorrelation",
          "event_duration_median_unavailable", "idle_gap_median_unavailable"),
}
METHODS = (
    ("B/S/T, command-level", "B_plus_S_plus_T"),
    ("B/S/T, category-normalized", "category_normalized"),
    ("B/S/T + category summaries", "B_plus_S_plus_T_plus_Cat"),
    ("Command TF-IDF reference", "command_tfidf"),
    ("Fixed tool-presence reference", "command_profile"),
)


def write_csv(path: pathlib.Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("\n")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def feature_names() -> list[str]:
    names = []
    for block in ("B", "S", "T"):
        for measure in MEASURE_NAMES[block]:
            for stat in STAT_NAMES:
                names.append(f"{block}:{measure}:{stat}")
    return names


def add_category_normalized_features(rows: list[dict]) -> dict:
    audit = {}
    for row in rows:
        categories = [categorize_command(command) for command in row["commands"][:128]]
        symbols = [f"category:{category}" for category in categories]
        actions = [None if category == "unknown" else f"category:{category}"
                   for category in categories]
        blocks, block_audit = fingerprint_matrix(
            symbols, actions=actions, timestamps=row["timestamps"][:len(symbols)],
            window=8, min_window_events=4, max_events=128,
        )
        if blocks is None:
            raise RuntimeError(f"No valid normalized fingerprint for {row['id']}")
        row["category_normalized"] = combine_summary(blocks, ("B", "S", "T"))
        row["category_sequence"] = categories
        row["category_audit"] = block_audit
        audit[row["id"]] = {
            "task": row["task"], "events": len(categories),
            "mapped_events": sum(category != "unknown" for category in categories),
            "mapped_fraction": (sum(category != "unknown" for category in categories) / len(categories)
                                if categories else None),
            "window_count": block_audit["windows"],
        }
    return audit


def make_model():
    return (
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=1.0, class_weight="balanced", solver="liblinear",
                           max_iter=2000, random_state=SEED),
    )


def fit_score(x_train, y_train, x_test):
    imputer, scaler, classifier = make_model()
    x_train_imp = imputer.fit_transform(x_train)
    x_test_imp = imputer.transform(x_test)
    x_train_scaled = scaler.fit_transform(x_train_imp)
    x_test_scaled = scaler.transform(x_test_imp)
    classifier.fit(x_train_scaled, y_train)
    logits = classifier.decision_function(x_test_scaled)
    scores = 1.0 / (1.0 + np.exp(-np.clip(logits, -700, 700)))
    return scores, (imputer, scaler, classifier, x_test_scaled, logits)


def get_matrix(rows, indices, method):
    if method == "category_normalized":
        return np.asarray([rows[i][method] for i in indices], dtype=float)
    return recognition.feature_matrix(rows, indices, method)


def task_ba_map(predictions: list[dict]) -> dict[str, float]:
    by_task = collections.defaultdict(list)
    for prediction in predictions:
        by_task[prediction["task"]].append(prediction)
    result = {}
    for task, items in by_task.items():
        labels = np.asarray([item["label"] for item in items], dtype=int)
        if len(set(labels.tolist())) < 2:
            continue
        predicted = np.asarray([item["score"] >= THRESHOLD for item in items], dtype=bool)
        result[task] = float(balanced_accuracy_score(labels, predicted))
    return result


def bootstrap_ci(values, seed, draws=5000):
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return [None, None]
    rng = np.random.default_rng(seed)
    samples = values[rng.integers(0, len(values), size=(draws, len(values)))].mean(axis=1)
    return [float(x) for x in np.quantile(samples, [0.025, 0.975])]


def contribution_rows(row, panel, fold, model_parts, score):
    imputer, scaler, classifier, x_scaled, logits = model_parts
    transformed = x_scaled[0]
    coefficients = classifier.coef_[0]
    contributions = coefficients * transformed
    intercept = float(classifier.intercept_[0])
    logit = float(logits[0])
    if not math.isclose(intercept + float(contributions.sum()), logit, abs_tol=1e-9):
        raise AssertionError("B/S/T contributions do not reconstruct the held-out logit")
    if not math.isclose(1.0 / (1.0 + math.exp(-logit)), float(score), abs_tol=1e-10):
        raise AssertionError("B/S/T contributions do not reconstruct the held-out score")
    names = feature_names()
    long_rows = []
    group_sums = {block: 0.0 for block in ("B", "S", "T")}
    for name, value, weight, contribution in zip(names, transformed, coefficients, contributions):
        block = name.split(":", 1)[0]
        group_sums[block] += float(contribution)
        long_rows.append({
            "run_id": row["id"], "task": row["task"], "source_group": row["source"],
            "panel": panel, "fold": fold,
            "recorded_mode": "Agent" if row["y"] else "Human",
            "feature": name, "scaled_value": float(value), "coefficient": float(weight),
            "logit_contribution": float(contribution), "agent_direction_score": float(score),
        })
    grouped_features = {}
    for block in ("B", "S", "T"):
        block_rows = [item for item in long_rows if item["feature"].startswith(block + ":")]
        grouped_features[block] = {
            "logit_contribution": group_sums[block],
            "top_features": [
                {"feature": item["feature"], "logit_contribution": item["logit_contribution"]}
                for item in sorted(block_rows,
                                   key=lambda item: (-abs(item["logit_contribution"]), item["feature"]))[:3]
            ],
        }
    return long_rows, {"intercept": intercept, "logit": logit,
                       "agent_direction_score": float(score),
                       "blocks": grouped_features}


def category_summary(categories: list[str]) -> dict:
    counts = collections.Counter(categories)
    transitions = collections.Counter(
        (left, right) for left, right in zip(categories, categories[1:])
        if left != "unknown" and right != "unknown"
    )
    return {
        "category_counts": {category: counts.get(category, 0) for category in CATEGORY_LIST},
        "unknown_count": counts.get("unknown", 0),
        "first_16_category_events": categories[:16],
        "most_common_transitions": [
            {"from": source, "to": target, "count": count}
            for (source, target), count in transitions.most_common(5)
        ],
    }


def choose_case_pair(rows):
    candidates = []
    for human in rows:
        if human["y"] != 0:
            continue
        for agent in rows:
            if (agent["y"] != 1 or human["task"] != agent["task"]
                    or min(len(human["commands"]), len(agent["commands"])) < 8):
                continue
            candidates.append((abs(len(human["commands"]) - len(agent["commands"])),
                               human["task"], human["id"], agent["id"],
                               human, agent))
    if not candidates:
        raise RuntimeError("No same-task H/A pair is available for task-held-out explanation")
    _, task, _, _, human, agent = min(candidates, key=lambda item: item[:4])
    return task, human, agent


def main():
    pilot = recognition.load_module(recognition.PILOT_PATH, "ait_interpretable_mode_pilot")
    _, rows = recognition.load_rows(pilot)
    rows = [row for row in rows if len(row["commands"]) >= 4]
    if len(rows) != 109:
        raise RuntimeError(f"Expected the existing 109-run cohort; found {len(rows)}")
    event_audit = add_category_normalized_features(rows)
    source_fold_map = recognition.source_folds(rows)

    all_predictions = []
    fold_rows = []
    metric_rows = []
    predictions_by_panel_method = collections.defaultdict(list)
    contribution_output = []
    attribution_by_panel_id = collections.defaultdict(dict)

    for panel in ("task_holdout", "source_holdout"):
        for fold, train, test in recognition.partitions(rows, panel, source_fold_map):
            y_train = np.asarray([rows[i]["y"] for i in train], dtype=int)
            available = len(set(y_train.tolist())) == 2
            fold_rows.append({"panel": panel, "fold": fold, "train_n": len(train),
                              "test_n": len(test), "train_human": int(np.sum(y_train == 0)),
                              "train_agent": int(np.sum(y_train == 1)),
                              "test_human": sum(rows[i]["y"] == 0 for i in test),
                              "test_agent": sum(rows[i]["y"] == 1 for i in test),
                              "available": available})
            if not available:
                continue
            for display_name, method in METHODS:
                if method in ("category_normalized", "B_plus_S_plus_T", "B_plus_S_plus_T_plus_Cat"):
                    x_train = get_matrix(rows, train, method)
                    x_test = get_matrix(rows, test, method)
                    scores, model_parts = fit_score(x_train, y_train, x_test)
                else:
                    scores = recognition.predict_fold(rows, train, test, method)
                    model_parts = None
                if scores is None:
                    continue
                predictions = []
                for position, (idx, score) in enumerate(zip(test, scores)):
                    row = rows[idx]
                    item = {"dataset": "ait_109_existing", "panel": panel,
                            "method": display_name, "method_key": method, "fold": fold,
                            "run_id": row["id"], "task": row["task"],
                            "source_group": row["source"],
                            "recorded_mode": "Agent" if row["y"] else "Human",
                            "label": int(row["y"]), "score": float(score),
                            "prediction_at_0_5": int(float(score) >= THRESHOLD),
                            "event_count": len(row["commands"])}
                    predictions.append(item)
                    predictions_by_panel_method[(panel, display_name)].append(item)
                    all_predictions.append(item)
                    if method == "category_normalized":
                        parts = (model_parts[0], model_parts[1], model_parts[2],
                                 model_parts[3][position:position + 1],
                                 model_parts[4][position:position + 1])
                        long_rows, explanation = contribution_rows(row, panel, fold, parts,
                                                                   float(score))
                        contribution_output.extend(long_rows)
                        attribution_by_panel_id[panel][row["id"]] = {
                            **explanation, "run_id": row["id"], "fold": fold,
                            "recorded_mode": "Agent" if row["y"] else "Human",
                            "task": row["task"], "source_group": row["source"],
                            "event_count": len(row["commands"]),
                            "categories": category_summary(row["category_sequence"]),
                        }
    for panel in ("task_holdout", "source_holdout"):
        for display_name, method in METHODS:
            predictions = predictions_by_panel_method[(panel, display_name)]
            run_ids = [row["run_id"] for row in predictions]
            if len(run_ids) != len(rows) or len(set(run_ids)) != len(rows):
                raise AssertionError(f"{panel}/{display_name} did not score each run exactly once")
            summary = recognition.summarize_predictions(rows, predictions,
                                                        "ait_109_existing", panel, display_name)
            summary["agent_recall"] = (1.0 - summary["agent_fnr"]
                                       if summary.get("agent_fnr") is not None else None)
            summary["threshold_for_binary_metrics"] = THRESHOLD
            summary["score_interpretation"] = "uncalibrated Agent-direction model score"
            metric_rows.append(summary)

    paired_deltas = []
    for panel in ("task_holdout", "source_holdout"):
        base_name = "B/S/T, category-normalized"
        base_by_task = task_ba_map(predictions_by_panel_method[(panel, base_name)])
        for display_name, _ in METHODS:
            if display_name == base_name:
                continue
            other_by_task = task_ba_map(predictions_by_panel_method[(panel, display_name)])
            shared_tasks = sorted(set(base_by_task) & set(other_by_task))
            deltas = [base_by_task[task] - other_by_task[task] for task in shared_tasks]
            paired_deltas.append({
                "panel": panel, "contrast": f"{base_name} minus {display_name}",
                "tasks": len(shared_tasks), "task_macro_delta_ba": float(np.mean(deltas)) if deltas else None,
                "task_cluster_95ci": bootstrap_ci(deltas, SEED + len(panel) + len(display_name)),
                "per_task_delta_ba": dict(zip(shared_tasks, deltas)),
            })

    task, human, agent = choose_case_pair(rows)
    if (human["id"] not in attribution_by_panel_id["task_holdout"]
            or agent["id"] not in attribution_by_panel_id["task_holdout"]):
        raise AssertionError("The preselected case pair lacks task-held-out explanations")
    case = {
        "selection_rule": "Within each task, consider opposite-label runs with at least eight events; choose the same-task pair with the smallest event-count difference, then task and run IDs to break ties. Scores and contributions are not used for selection.",
        "task": task, "held_out_panel": "task_holdout",
        "application": "independent interpretable Human/Agent recorded-mode readout; no A/H score enters association",
        "examples": [attribution_by_panel_id["task_holdout"][human["id"]],
                     attribution_by_panel_id["task_holdout"][agent["id"]]],
    }

    block_summary = {}
    for mode in ("Human", "Agent"):
        records = [value for value in attribution_by_panel_id["source_holdout"].values()
                   if value["recorded_mode"] == mode]
        block_summary[mode] = {
            block: {
                "mean_signed_logit_contribution": float(np.mean([
                    record["blocks"][block]["logit_contribution"] for record in records])),
                "mean_absolute_logit_contribution": float(np.mean([
                    abs(record["blocks"][block]["logit_contribution"]) for record in records])),
            }
            for block in ("B", "S", "T")
        }

    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "predictions.csv", all_predictions)
    write_csv(OUT / "folds.csv", fold_rows)
    write_csv(OUT / "feature_contributions.csv", contribution_output)
    (OUT / "metrics.json").write_text(json.dumps(clean({
        "protocol": "AIT 109 existing runs; task-held-out and source-group-held-out; fixed threshold 0.5 for BA/FPR/recall; no score-association fusion",
        "metrics": metric_rows, "paired_task_cluster_deltas": paired_deltas,
        "source_holdout_block_attribution_summary": block_summary,
        "uncertainty": "paired bootstrap over shared task-level balanced accuracy",
    }), ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    (OUT / "case.json").write_text(json.dumps(clean(case), ensure_ascii=False, indent=2,
                                                allow_nan=False) + "\n")
    (OUT / "event_audit.json").write_text(json.dumps(clean({
        "run_count": len(rows), "task_count": len({row["task"] for row in rows}),
        "category_mapping": list(CATEGORY_LIST), "per_run": event_audit,
    }), ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    provenance = {
        "experiment": "ait-interpretable-category-normalized-bst-mode-readout",
        "seed": SEED, "threshold": THRESHOLD,
        "cohort": "existing AIT 109-run cohort; no new labels or samples",
        "feature_methods": [{"name": name, "key": method} for name, method in METHODS],
        "category_normalization": "Each executable is mapped with the fixed eight-category taxonomy; unknown commands collapse to one unknown symbol and are excluded from semantic action labels.",
        "model": "median imputation and standardization fit on the training fold only; balanced logistic regression C=1; continuous score, uncalibrated; 0.5 fixed cutoff only for binary metrics",
        "folding": "one task held out per task fold; three source-group folds; all methods use identical rows and folds",
        "explanation": "For the category-normalized B/S/T logistic readout, standardized feature contributions sum exactly to the fold-specific logit. Contributions are model descriptions, not causal effects.",
        "association_boundary": "No mode score is an input to any association experiment.",
        "input_sha256": recognition.sha256(PILOT_ARCHIVE),
        "recognition_runner_sha256": recognition.sha256(pathlib.Path(recognition.__file__)),
        "fingerprint_sha256": recognition.sha256(ROOT / "attackagent/fingerprint_v2.py"),
        "category_taxonomy_sha256": recognition.sha256(ROOT / "research/experiments/behavioral_fingerprint_v2/command_categories.py"),
        "experiment_sha256": recognition.sha256(pathlib.Path(__file__)),
    }
    (OUT / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"out": str(OUT), "metrics": metric_rows,
                      "paired_deltas": paired_deltas, "case": {
                          "task": task, "held_out_panel": "task_holdout",
                          "ids": [human["id"], agent["id"]],
                          "scores": [attribution_by_panel_id["task_holdout"][human["id"]]["agent_direction_score"],
                                     attribution_by_panel_id["task_holdout"][agent["id"]]["agent_direction_score"]],
                      }}, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
