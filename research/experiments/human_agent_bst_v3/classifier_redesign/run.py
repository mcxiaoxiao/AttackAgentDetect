#!/usr/bin/env python3
"""Source-selected fingerprint redesign for CTH->AIT; see protocol.md."""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from attackagent.fingerprint_v2 import (  # noqa: E402
    category_features,
    fingerprint_matrix,
    summarize,
)
from attackagent.traces import ATOM_GROUP  # noqa: E402
from research.experiments.log_fingerprint_pilot_v1.run import load_runs  # noqa: E402
from research.experiments.overnight_fingerprint_v1.run import load_corpus  # noqa: E402

SEED = 20261126
MAX_EVENTS = 128
MIN_EVENTS = 4
OUT = ROOT / "research/results/human_agent_bst_v3/classifier_redesign"
OUT.mkdir(parents=True, exist_ok=True)


def relative_profile(commands: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Trace-relative B/S summaries without a cross-trace command vocabulary."""
    n = len(commands)
    action = [ATOM_GROUP.get(cmd, "unknown") for cmd in commands]
    counts = collections.Counter(commands)
    action_counts = collections.Counter(action)
    repeats = [commands[i] == commands[i - 1] for i in range(1, n)]
    lag2 = [commands[i] == commands[i - 2] for i in range(2, n)]
    aba = [commands[i] == commands[i - 2] and commands[i] != commands[i - 1]
           for i in range(2, n)]
    novelty, recurrence = [], []
    latest: dict[str, int] = {}
    for i, cmd in enumerate(commands):
        novelty.append(cmd not in latest)
        if cmd in latest:
            recurrence.append((i - latest[cmd]) / max(1, n - 1))
        latest[cmd] = i
    runs, previous, run_length = [], None, 0
    for cmd in commands:
        run_length = run_length + 1 if cmd == previous else 1
        if cmd != previous and previous is not None:
            runs.append(run_length_previous)
        previous, run_length_previous = cmd, run_length
    if n:
        runs.append(run_length_previous)
    bigrams = list(zip(action, action[1:]))
    b = np.asarray([
        len(counts) / n,
        (-sum((v / n) * math.log2(v / n) for v in counts.values()) / math.log2(n)) if n > 1 else np.nan,
        max(counts.values()) / n,
        sum(v == 1 for v in counts.values()) / max(1, len(counts)),
        sum(v * v for v in counts.values()) / (n * n),
        len(action_counts) / n,
        (-sum((v / n) * math.log2(v / n) for v in action_counts.values()) / math.log2(n)) if n > 1 else np.nan,
        max(action_counts.values()) / n,
        float(np.mean(repeats)) if repeats else np.nan,
        max(runs) / n if runs else np.nan,
    ], dtype=float)
    s = np.asarray([
        np.mean(novelty),
        np.mean(novelty[:max(1, (n + 1) // 2)]),
        np.mean(novelty[n // 2:]),
        float(np.median(recurrence)) if recurrence else np.nan,
        float(np.mean(recurrence)) if recurrence else np.nan,
        float(np.mean(lag2)) if lag2 else np.nan,
        float(np.mean(aba)) if aba else np.nan,
        float(np.mean([action[i] != action[i - 1] for i in range(1, n)])) if n > 1 else np.nan,
        len(set(bigrams)) / max(1, len(bigrams)) if bigrams else np.nan,
        (-sum((c / len(bigrams)) * math.log2(c / len(bigrams))
              for c in collections.Counter(bigrams).values()) / math.log2(len(bigrams)))
        if len(bigrams) > 1 else np.nan,
    ], dtype=float)
    return b, s


def relative_shape(commands: list[str]) -> np.ndarray:
    b, s = relative_profile(commands)
    b_parts, s_parts = [b], [s]
    for width in (4, 8, 16):
        chunks = [commands[i:i + width] for i in range(0, len(commands), width)
                  if len(commands[i:i + width]) >= 2]
        if not chunks:
            chunks = [commands]
        profiles = [relative_profile(chunk) for chunk in chunks]
        for component, output in ((0, b_parts), (1, s_parts)):
            matrix = np.stack([profile[component] for profile in profiles])
            for fn in (np.nanmean, np.nanstd):
                with np.errstate(invalid="ignore"):
                    output.append(fn(matrix, axis=0))
    return np.concatenate([*b_parts, *s_parts])


def extract(record: dict, dataset: str) -> dict | None:
    if dataset == "AIT":
        events = [event for event in record["events"] if event["login"]][:MAX_EVENTS]
        commands = [event["command"] for event in events]
        task, label, identity = record["task"], int(record["y"]), record["id"]
    else:
        commands = record["commands"][:MAX_EVENTS]
        task, label, identity = record["task_group"], int(record["mode"] == "agent"), record["trace_id"]
    if len(commands) < MIN_EVENTS:
        return None
    actions = [ATOM_GROUP.get(command) for command in commands]
    blocks, _ = fingerprint_matrix(
        commands, actions=actions, timestamps=None, window=8,
        min_window_events=MIN_EVENTS, max_events=MAX_EVENTS,
    )
    if blocks is None:
        return None
    compact = np.r_[summarize(blocks["B"]), summarize(blocks["S"])]
    dynamics = []
    for key in "BS":
        for column in range(blocks[key].shape[1]):
            values = blocks[key][:, column]
            values = values[np.isfinite(values)]
            if not len(values):
                dynamics.extend([np.nan] * 5)
                continue
            changes = np.diff(values)
            dynamics.extend([
                np.median(values), np.percentile(values, 75) - np.percentile(values, 25),
                values[-1] - values[0] if len(values) > 1 else np.nan,
                np.median(np.abs(changes)) if len(changes) else np.nan,
                np.std(changes) if len(changes) else np.nan,
            ])
    cat = category_features(commands, None)
    cats = np.r_[cat["B_cat"].ravel(), cat["S_cat"].ravel()]
    rel = relative_shape(commands)
    return {
        "id": identity, "task": task, "y": label, "commands": commands,
        "n_events": len(commands), "compact_BS": compact,
        "BS_dynamics": np.r_[compact, dynamics],
        "BS_categories": np.r_[compact, cats],
        "relative_BS": rel,
        "compact_plus_relative": np.r_[compact, rel],
    }


def make_model(kind: str, parameter: float):
    if kind == "extra_trees":
        return make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            ExtraTreesClassifier(
                n_estimators=300, max_depth=int(parameter), min_samples_leaf=3,
                class_weight="balanced", n_jobs=1, random_state=SEED,
            ),
        )
    steps = [SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()]
    if kind == "logistic":
        steps.append(LogisticRegression(
            C=parameter, class_weight="balanced", solver="liblinear",
            max_iter=2000, random_state=SEED,
        ))
    else:
        steps.append(SVC(C=parameter, kernel="rbf", class_weight="balanced", gamma="scale"))
    return make_pipeline(*steps)


def score_model(model, x: np.ndarray, kind: str) -> np.ndarray:
    if kind == "extra_trees":
        return model.predict_proba(x)[:, 1] - 0.5
    return model.decision_function(x)


def task_scores(rows: list[dict], scores: np.ndarray) -> dict[str, float]:
    labels = np.asarray([row["y"] for row in rows])
    predictions = (scores >= 0).astype(int)
    out = {}
    for task in sorted({row["task"] for row in rows}):
        idx = np.asarray([i for i, row in enumerate(rows) if row["task"] == task])
        if len(np.unique(labels[idx])) == 2:
            out[task] = float(balanced_accuracy_score(labels[idx], predictions[idx]))
    return out


def main() -> None:
    raw_cth = [row for row in load_corpus()
               if row["source_dataset"] == "cyber-task-horizons"
               and row["track"] == "ctf" and row["mode"] in ("human", "agent")]
    counts = collections.Counter((row["task_group"], row["mode"]) for row in raw_cth)
    eligible_tasks = {row["task_group"] for row in raw_cth
                      if counts[row["task_group"], "human"] and counts[row["task_group"], "agent"]}
    raw_cth = [row for row in raw_cth if row["task_group"] in eligible_tasks]
    source = [row for item in raw_cth if (row := extract(item, "CTH")) is not None]
    target = [row for item in load_runs() if (row := extract(item, "AIT")) is not None]
    if len(source) != 130 or len(target) != 109:
        raise RuntimeError(f"Cohort drift: expected CTH=130/AIT=109, got {len(source)}/{len(target)}")
    if len({row["id"] for row in source + target}) != len(source) + len(target):
        raise RuntimeError("Duplicate trace IDs in transfer cohort")

    fold_map = {task: i % 5 for i, task in enumerate(sorted({r["task"] for r in source}))}
    folds = np.asarray([fold_map[r["task"]] for r in source])
    y = np.asarray([row["y"] for row in source])
    target_y = np.asarray([row["y"] for row in target])
    feature_names = ["compact_BS", "BS_dynamics", "BS_categories", "relative_BS", "compact_plus_relative"]
    model_specs = [("logistic", c) for c in (0.01, 0.1, 1.0)]
    model_specs += [("rbf_svm", c) for c in (0.1, 1.0, 10.0)]
    model_specs += [("extra_trees", depth) for depth in (3, 5)]
    candidates = []

    for feature in feature_names:
        x = np.asarray([row[feature] for row in source], dtype=float)
        for kind, parameter in model_specs:
            oof = np.full(len(source), np.nan)
            for fold in sorted(set(folds)):
                train_idx = folds != fold
                hold_idx = folds == fold
                model = make_model(kind, parameter)
                model.fit(x[train_idx], y[train_idx])
                oof[hold_idx] = score_model(model, x[hold_idx], kind)
            if not np.isfinite(oof).all():
                raise RuntimeError("Non-finite CTH out-of-fold scores")
            per_task = task_scores(source, oof)
            candidates.append({
                "feature": feature, "classifier": kind, "parameter": parameter,
                "source_task_macro_BA": float(np.mean(list(per_task.values()))),
                "source_both_role_tasks": len(per_task),
            })

    # Stable list-order tie break: only CTH grouped validation determines the choice.
    best = max(candidates, key=lambda row: row["source_task_macro_BA"])
    x_source = np.asarray([row[best["feature"]] for row in source], dtype=float)
    x_target = np.asarray([row[best["feature"]] for row in target], dtype=float)
    model = make_model(best["classifier"], best["parameter"])
    model.fit(x_source, y)
    target_scores = score_model(model, x_target, best["classifier"])
    target_pred = (target_scores >= 0).astype(int)
    by_task = task_scores(target, target_scores)
    task_values = np.asarray(list(by_task.values()), dtype=float)
    rng = np.random.default_rng(SEED)
    boot = rng.integers(0, len(task_values), size=(10000, len(task_values)))
    cm = confusion_matrix(target_y, target_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    result = {
        "protocol": "protocol.md; source-only CTH task-grouped selection; exploratory",
        "cohort": {
            "CTH": {"n": len(source), "human": int((y == 0).sum()), "agent": int((y == 1).sum()),
                    "tasks": len({r["task"] for r in source})},
            "AIT": {"n": len(target), "human": int((target_y == 0).sum()), "agent": int((target_y == 1).sum()),
                    "tasks": len({r["task"] for r in target})},
        },
        "fold_map": fold_map,
        "selected": best,
        "source_candidates": candidates,
        "target": {
            "task_macro_BA": float(task_values.mean()),
            "task_bootstrap_95CI": np.quantile(task_values[boot].mean(axis=1), [0.025, 0.975]).tolist(),
            "both_role_tasks": len(by_task),
            "pooled_BA": float(balanced_accuracy_score(target_y, target_pred)),
            "pooled_AUROC": float(roc_auc_score(target_y, target_scores)),
            "human_FPR": float(fp / (tn + fp)), "agent_FNR": float(fn / (fn + tp)),
            "confusion_HA": cm.tolist(), "per_task_BA": by_task,
        },
        "source_sha256": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [Path(__file__), ROOT / "attackagent/fingerprint_v2.py",
                         ROOT / "research/results/behavior_corpus_v1/trace_registry.csv",
                         ROOT / "research/results/behavior_corpus_v1/evidence.jsonl"]
            if path.exists()
        },
    }
    (OUT / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    predictions = [{
        "id": row["id"], "task": row["task"], "y": row["y"],
        "score": float(score), "prediction": int(pred), "selected_feature": best["feature"],
        "selected_classifier": best["classifier"], "selected_parameter": best["parameter"],
    } for row, score, pred in zip(target, target_scores, target_pred)]
    with (OUT / "predictions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    print(json.dumps({"selected": best, "cohort": result["cohort"], "target": result["target"]}, indent=2))


if __name__ == "__main__":
    main()
