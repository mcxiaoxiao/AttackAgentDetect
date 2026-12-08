#!/usr/bin/env python3
"""Evaluate task-held-out mode-compatibility controls on frozen same-mode galleries.

The TF-IDF H/A readout is trained only on other task folds. Its hard predicted
mode match is combined with the frozen E score at equal weight. A parallel
oracle uses true recorded modes and is an upper-bound control for mode
compatibility only, not for full task retrieval.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[4]
ASSOCIATION = ROOT / "research/results/bst_redesign_20261123_candidate2"
OUT_DIR = ROOT / "research/results/human_agent_bst_v3/association_mode_controls"
OUT_JSON = OUT_DIR / "metrics.json"
OUT_PRED = OUT_DIR / "gallery_scores.csv.gz"
sys.path.insert(0, str(ROOT))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_oof_mode_scores(dataset: str):
    from research.experiments.matched_fingerprint_v1 import run as base

    build = base.build_cth if dataset == "cth" else base.build_ait
    rows, tasks, folds = build()
    docs = [" ".join(str(command) for command in row["commands"][:128]) for row in rows]
    y = np.asarray([int(row["mode"] == "agent") for row in rows], dtype=int)
    by_fold: dict[int, dict[str, float]] = {}
    truth: dict[str, int] = {}
    seen = set()
    for row, label in zip(rows, y):
        trace_id = str(row["id"])
        if trace_id in seen:
            raise ValueError(f"Duplicate trace ID in {dataset}: {trace_id}")
        seen.add(trace_id)
        truth[trace_id] = int(label)

    for fold in sorted(set(folds.values())):
        train = np.asarray([folds[row["task"]] != fold for row in rows])
        test = ~train
        vectorizer = TfidfVectorizer(
            lowercase=True,
            token_pattern=r"(?u)\S+",
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
        )
        x_train = vectorizer.fit_transform(np.asarray(docs, dtype=object)[train])
        x_test = vectorizer.transform(np.asarray(docs, dtype=object)[test])
        classifier = LogisticRegression(
            C=1.0,
            class_weight="balanced",
            solver="liblinear",
            max_iter=2000,
            random_state=20261124,
        )
        classifier.fit(x_train, y[train])
        probabilities = classifier.predict_proba(x_test)[:, list(classifier.classes_).index(1)]
        fold_scores = {
            str(rows[i]["id"]): float(score)
            for i, score in zip(np.flatnonzero(test), probabilities)
        }
        if any(folds[row["task"]] != fold for row in rows if str(row["id"]) in fold_scores):
            raise ValueError("OOF split contains a task-fold mismatch")
        by_fold[fold] = fold_scores

    probabilities = {trace_id: score for fold_scores in by_fold.values() for trace_id, score in fold_scores.items()}
    if set(probabilities) != seen:
        raise ValueError("TF-IDF H/A model did not produce one OOF score per trace")
    task_fold = dict(folds)
    return rows, tasks, task_fold, probabilities, truth


def read_e_galleries(dataset: str, task_fold: dict[str, int], probabilities: dict[str, float], truth: dict[str, int]):
    path = ASSOCIATION / f"{dataset}_predictions.csv.gz"
    with gzip.open(path, "rt", newline="") as handle:
        rows = [
            row for row in csv.DictReader(handle)
            if row["target"] == "mode"
            and row["learner"] == "xgb"
            and row["arm"] == "E"
            and int(row["position"]) < 4
        ]
    if not rows:
        raise ValueError(f"No matched E galleries for {dataset}")

    for row in rows:
        query_id, candidate_id = row["query_id"], row["candidate_id"]
        if query_id not in probabilities or candidate_id not in probabilities:
            raise ValueError(f"Missing TF-IDF OOF score for a {dataset} gallery trace")
        if task_fold[row["query_task"]] != int(row["fold"]):
            raise ValueError("Association and H/A folds differ for a query")
        if task_fold[row["candidate_task"]] != int(row["fold"]):
            raise ValueError("Association and H/A folds differ for a candidate")
        if truth[query_id] != int(row["query_mode"] == "agent"):
            raise ValueError("Trace-source label mismatch for query")
        if truth[candidate_id] != int(row["candidate_mode"] == "agent"):
            raise ValueError("Trace-source label mismatch for candidate")
        row["e_score"] = float(row["score"])
        row["predicted_query_mode"] = int(probabilities[query_id] >= 0.5)
        row["predicted_candidate_mode"] = int(probabilities[candidate_id] >= 0.5)
        row["tfidf_p_agent_query"] = probabilities[query_id]
        row["tfidf_p_agent_candidate"] = probabilities[candidate_id]
        row["predicted_mode_match"] = int(row["predicted_query_mode"] == row["predicted_candidate_mode"])
        row["true_mode_match"] = int(row["query_mode"] == row["candidate_mode"])
        row["score_E_predicted_mode"] = 0.5 * row["e_score"] + 0.5 * row["predicted_mode_match"]
        row["score_E_oracle_mode"] = 0.5 * row["e_score"] + 0.5 * row["true_mode_match"]
    return rows


def gallery_outcomes(rows: list[dict[str, str]], dataset: str):
    groups: dict[tuple[str, str, str], list[dict[str, str]]] = {}
    for row in rows:
        key = (row["fold"], row["replicate"], row["query_id"])
        groups.setdefault(key, []).append(row)
    output = []
    variants = {
        "E": "e_score",
        "E + TF-IDF H/A": "score_E_predicted_mode",
        "E + true H/A": "score_E_oracle_mode",
    }
    for (fold, replicate, query_id), gallery in groups.items():
        if len(gallery) != 4:
            raise ValueError(f"Expected four candidates in matched gallery, got {len(gallery)}")
        positive = [r for r in gallery if int(r["label"]) == 1 and int(r["same_task"]) == 1]
        hard_negative = [
            r for r in gallery
            if int(r["label"]) == 0
            and int(r["same_task"]) == 1
            and r["query_mode"] != r["candidate_mode"]
        ]
        if len(positive) != 1 or len(hard_negative) != 1:
            raise ValueError("Matched gallery does not contain one positive and one same-task H/A negative")
        p = positive[0]
        h = hard_negative[0]
        for name, score_col in variants.items():
            scores = np.asarray([float(row[score_col]) for row in gallery])
            maximum = float(scores.max())
            top = [row for row, score in zip(gallery, scores) if np.isclose(score, maximum, rtol=0, atol=1e-12)]
            hit = 1.0 / len(top) if p in top else 0.0
            pos_score = float(p[score_col])
            neg_score = float(h[score_col])
            outrank = 1.0 if neg_score > pos_score else 0.5 if np.isclose(neg_score, pos_score, rtol=0, atol=1e-12) else 0.0
            output.append({
                "dataset": dataset,
                "task": p["query_task"],
                "fold": int(fold),
                "replicate": int(replicate),
                "query_id": query_id,
                "variant": name,
                "hit1": hit,
                "ha_outrank": outrank,
            })
    return output


def task_macro(rows: list[dict[str, object]]) -> dict[str, dict[str, float]]:
    grouped: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault((str(row["variant"]), str(row["task"])), []).append(row)
    task_metrics: dict[str, dict[str, list[float]]] = {}
    for (variant, task), group in grouped.items():
        task_metrics.setdefault(variant, {"hit1": [], "ha_outrank": []})
        task_metrics[variant]["hit1"].append(float(np.mean([float(r["hit1"]) for r in group])))
        task_metrics[variant]["ha_outrank"].append(float(np.mean([float(r["ha_outrank"]) for r in group])))
    summary = {}
    for variant, metrics in task_metrics.items():
        summary[variant] = {name: float(np.mean(values)) for name, values in metrics.items()}
        summary[variant]["tasks"] = len(metrics["hit1"])
    return summary


def paired_task_bootstrap(rows: list[dict[str, object]], repetitions: int = 10000, seed: int = 20261124):
    per_task: dict[tuple[str, str], dict[str, list[float]]] = {}
    for row in rows:
        key = (str(row["variant"]), str(row["task"]))
        per_task.setdefault(key, {"hit1": [], "ha_outrank": []})
        per_task[key]["hit1"].append(float(row["hit1"]))
        per_task[key]["ha_outrank"].append(float(row["ha_outrank"]))
    variants = sorted({variant for variant, _ in per_task})
    tasks = sorted({task for _, task in per_task})
    task_values = {
        variant: {
            task: {metric: float(np.mean(per_task[(variant, task)][metric])) for metric in ("hit1", "ha_outrank")}
            for task in tasks
        }
        for variant in variants
    }
    rng = np.random.default_rng(seed)
    result = {}
    for variant in variants:
        if variant == "E":
            continue
        result[variant] = {}
        for metric in ("hit1", "ha_outrank"):
            delta = np.asarray([task_values[variant][task][metric] - task_values["E"][task][metric] for task in tasks])
            draws = rng.integers(0, len(tasks), size=(repetitions, len(tasks)))
            boot = delta[draws].mean(axis=1)
            result[variant][metric] = {
                "delta_E": float(delta.mean()),
                "task_bootstrap_95CI": [float(v) for v in np.quantile(boot, [0.025, 0.975])],
            }
    return result


def classifier_task_macro_ba(rows, probabilities, truth):
    by_task: dict[str, list[str]] = {}
    for row in rows:
        by_task.setdefault(row["task"], []).append(str(row["id"]))
    task_ba = []
    for ids in by_task.values():
        labels = np.asarray([truth[i] for i in ids])
        predictions = np.asarray([int(probabilities[i] >= 0.5) for i in ids])
        recalls = [float(np.mean(predictions[labels == label] == label)) for label in (0, 1) if np.any(labels == label)]
        task_ba.append(float(np.mean(recalls)))
    return float(np.mean(task_ba)), len(task_ba)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = {}
    all_gallery_rows = []
    hashes = {"runner": digest(Path(__file__)), "retrieval_prediction_files": {}}
    for dataset in ("cth", "ait"):
        trace_rows, tasks, folds, probabilities, truth = load_oof_mode_scores(dataset)
        gallery_rows = read_e_galleries(dataset, folds, probabilities, truth)
        outcomes = gallery_outcomes(gallery_rows, dataset)
        macro = task_macro(outcomes)
        ba, task_count = classifier_task_macro_ba(trace_rows, probabilities, truth)
        results[dataset] = {
            "tasks": len(tasks),
            "traces": len(trace_rows),
            "tfidf_HA_task_macro_BA": ba,
            "tfidf_HA_tasks": task_count,
            "ranking": macro,
            "paired_task_bootstrap_vs_E": paired_task_bootstrap(outcomes, seed=20261124 + (0 if dataset == "cth" else 1)),
            "gallery_count": len(gallery_rows) // 4,
            "same_task_HA_negative_gallery_count": len(gallery_rows) // 4,
        }
        all_gallery_rows.extend(outcomes)
        retrieval_path = ASSOCIATION / f"{dataset}_predictions.csv.gz"
        hashes["retrieval_prediction_files"][dataset] = digest(retrieval_path)
    with gzip.open(OUT_PRED, "wt", newline="") as handle:
        fieldnames = ["dataset", "task", "fold", "replicate", "query_id", "variant", "hit1", "ha_outrank"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_gallery_rows)
    payload = {
        "status": "exploratory; frozen retrieval galleries; task-held-out TF-IDF H/A scores",
        "classifier": "TfidfVectorizer(command unigrams+bigrams, sublinear_tf=True) + class-balanced LogisticRegression(C=1); fit vocabulary and classifier on non-test task folds only; hard H/A label threshold 0.5",
        "ranking_control": "Equal-weight mean of frozen E pair score and predicted same-mode compatibility; oracle substitutes true recorded-mode compatibility. No ranking weight or threshold was fitted on outer test galleries.",
        "upper_bound_scope": "Oracle is an upper-bound control for using true mode compatibility to reject cross-mode candidates, not a global upper bound on task retrieval.",
        "metrics": "Task-macro Hit@1 and same-task H/A negative outrank rate. Gallery-level ties receive half credit; task is the bootstrap unit.",
        "datasets": results,
        "hashes": hashes,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    for dataset, result in results.items():
        print(dataset, json.dumps(result["ranking"], ensure_ascii=False, sort_keys=True))
        print(dataset, "TF-IDF H/A task-macro BA", round(100 * result["tfidf_HA_task_macro_BA"], 2))


if __name__ == "__main__":
    main()
