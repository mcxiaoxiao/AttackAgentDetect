#!/usr/bin/env python3
"""Fill the Table 3 command-TF-IDF baseline under each published split.

The corpus extraction and fold helpers are evaluated from the pooled runner up
through the point where it begins model evaluation. This reuses the recovered
command view and exact 5-fold/source-fold assignments without rerunning the
larger nested model search.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[3]
RUNNER = ROOT / "research/experiments/human_agent_bst_v3/pooled/run.py"
PAPER_OUT = os.environ.get("ATTACKAGENT_PAPER_BST_OUT")
OUT = Path(PAPER_OUT) / "table3_tfidf" if PAPER_OUT else ROOT / "research/results/human_agent_bst_v3/table3_tfidf"
OUT.mkdir(parents=True, exist_ok=True)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_pooled_prefix():
    """Execute only pooled data preparation and split helper definitions."""
    source = RUNNER.read_text()
    tree = ast.parse(source, filename=str(RUNNER))
    prefix = []
    found_boundary = False
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "outer"
            for target in node.targets
        ):
            found_boundary = True
            break
        prefix.append(node)
    if not found_boundary:
        raise RuntimeError("Could not find pooled evaluation boundary at outer folds")
    module = ast.fix_missing_locations(ast.Module(body=prefix, type_ignores=[]))
    namespace = {"__file__": str(RUNNER), "__name__": "table3_tfidf_data"}
    exec(compile(module, str(RUNNER), "exec"), namespace)
    return namespace


def fit_score(train, test, weights_fn):
    if not train or not test or {int(row["y"]) for row in train} != {0, 1}:
        raise ValueError("TF-IDF split must have nonempty train/test and both training labels")
    train_text = [" ".join(row["commands_for_model"]) for row in train]
    test_text = [" ".join(row["commands_for_model"]) for row in test]
    y_train = np.asarray([int(row["y"]) for row in train])
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        token_pattern=r"(?u)\b[\w.+-]+\b",
        lowercase=True,
    )
    x_train = vectorizer.fit_transform(train_text)
    x_test = vectorizer.transform(test_text)
    model = LogisticRegression(C=1.0, solver="liblinear", max_iter=2000, random_state=20261123)
    model.fit(x_train, y_train, sample_weight=weights_fn(train))
    return model.predict_proba(x_test)[:, 1]


def summarize(rows, scores):
    if len(rows) != len(scores):
        raise ValueError("Prediction count does not match the test rows")
    labels = np.asarray([int(row["y"]) for row in rows])
    predicted = (np.asarray(scores) >= 0.5).astype(int)
    per_task = []
    for task in sorted({row["task"] for row in rows}):
        indices = [i for i, row in enumerate(rows) if row["task"] == task]
        task_labels = labels[indices]
        if len(set(task_labels)) == 2:
            per_task.append(balanced_accuracy_score(task_labels, predicted[indices]))
    return {
        "n": int(len(rows)),
        "human": int(np.sum(labels == 0)),
        "agent": int(np.sum(labels == 1)),
        "both_role_tasks": len(per_task),
        "total_tasks": len({row["task"] for row in rows}),
        "task_macro_BA": float(np.mean(per_task)),
        "pooled_BA": float(balanced_accuracy_score(labels, predicted)),
    }


def main():
    ns = load_pooled_prefix()
    data, rows = ns["data"], ns["rows"]
    taskfold, sourcefold, weights = ns["taskfold"], ns["sourcefold"], ns["weights"]
    predictions = []
    results = {}

    def add_predictions(name, records, scores):
        for row, score in zip(records, scores):
            predictions.append({
                "evaluation": name,
                "dataset": row["dataset"],
                "task": row["task"],
                "source": row["source"],
                "id": row["id"],
                "label": int(row["y"]),
                "score": float(score),
                "prediction": int(score >= 0.5),
            })

    # Same five task folds as the pooled task-holdout and ablation results.
    outer = taskfold(rows, 5)
    task_scores = {"CTH": [], "AIT": []}
    for fold in sorted(set(outer)):
        train = [row for i, row in enumerate(rows) if outer[i] != fold]
        test = [row for i, row in enumerate(rows) if outer[i] == fold]
        scores = fit_score(train, test, weights)
        for dataset in ("CTH", "AIT"):
            subset_indices = [i for i, row in enumerate(test) if row["dataset"] == dataset]
            if subset_indices:
                subset = [test[i] for i in subset_indices]
                subset_scores = scores[subset_indices]
                task_scores[dataset].extend(zip(subset, subset_scores))
        add_predictions("task_holdout_pooled", test, scores)
    results["CTH task holdout"] = summarize(
        [row for row, _ in task_scores["CTH"]], [score for _, score in task_scores["CTH"]])
    results["AIT task holdout"] = summarize(
        [row for row, _ in task_scores["AIT"]], [score for _, score in task_scores["AIT"]])

    # AIT timed task and participant/model rows use AIT-only training folds.
    ait = data["AIT"]
    ait_task_folds = taskfold(ait, 5)
    timed_task_predictions = []
    for fold in sorted(set(ait_task_folds)):
        train = [row for i, row in enumerate(ait) if ait_task_folds[i] != fold]
        test = [row for i, row in enumerate(ait) if ait_task_folds[i] == fold]
        scores = fit_score(train, test, weights)
        timed_task_predictions.extend(zip(test, scores))
        add_predictions("AIT_timed_task_holdout", test, scores)
    results["AIT timed task holdout"] = summarize(
        [row for row, _ in timed_task_predictions], [score for _, score in timed_task_predictions])

    ait_source_folds = sourcefold(ait, 3)
    source_predictions = []
    for fold in sorted(set(ait_source_folds)):
        train = [row for i, row in enumerate(ait) if ait_source_folds[i] != fold]
        test = [row for i, row in enumerate(ait) if ait_source_folds[i] == fold]
        scores = fit_score(train, test, weights)
        source_predictions.extend(zip(test, scores))
        add_predictions("AIT_participant_model_holdout", test, scores)
    results["AIT participant/model holdout"] = summarize(
        [row for row, _ in source_predictions], [score for _, score in source_predictions])
    # The fixed and nested timed rows share this exact source split and text model.
    results["AIT timed participant/model holdout"] = results["AIT participant/model holdout"]

    # Leave one CTH benchmark family out, training on AIT plus the other families.
    family_predictions = []
    cth = data["CTH"]
    for family in sorted({row["task"].split("/")[1] for row in cth}):
        train = data["AIT"] + [row for row in cth if row["task"].split("/")[1] != family]
        test = [row for row in cth if row["task"].split("/")[1] == family]
        scores = fit_score(train, test, weights)
        family_predictions.extend(zip(test, scores))
        add_predictions(f"CTH_family_{family}", test, scores)
    results["CTH family holdout"] = summarize(
        [row for row, _ in family_predictions], [score for _, score in family_predictions])

    # Reuse the fixed 3x3 task/source test cells from the joint holdout artifact.
    joint_splits = ROOT / "research/results/human_agent_bst_v3/joint_task_source_holdout/folds.csv"
    joint_predictions = []
    with joint_splits.open(newline="") as handle:
        for split in csv.DictReader(handle):
            held_tasks = set(ast.literal_eval(split["test_tasks"]))
            held_humans = set(ast.literal_eval(split["test_human_sources"]))
            held_agents = set(ast.literal_eval(split["test_agent_sources"]))
            test = [row for row in ait if row["task"] in held_tasks and
                    row["source"] in (held_humans if row["y"] == 0 else held_agents)]
            train_ids = {row["id"] for row in test}
            if len(test) != int(split["test_n"]):
                raise ValueError("Joint holdout test support does not match the frozen split file")
            train = data["CTH"] + [row for row in ait if row["id"] not in train_ids]
            scores = fit_score(train, test, weights)
            joint_predictions.extend(zip(test, scores))
            add_predictions(f"AIT_joint_task_source_{split['task_fold']}_{split['source_fold']}", test, scores)
    results["AIT joint task/source holdout"] = summarize(
        [row for row, _ in joint_predictions], [score for _, score in joint_predictions])

    # Strict transfer uses the already rerun, frozen fixed-readout experiment.
    transfer = json.loads((ROOT / "research/results/human_agent_bst_v3/cross_dataset/metrics.json").read_text())
    for direction, target_dataset in (("AIT_to_CTH", "CTH"), ("CTH_to_AIT", "AIT")):
        results[f"{direction} transfer"] = {
            "n": transfer["corpora"][target_dataset]["n"],
            "human": transfer["corpora"][target_dataset]["human"],
            "agent": transfer["corpora"][target_dataset]["agent"],
            "both_role_tasks": transfer["metrics"][direction]["command TF-IDF"]["both_role_tasks"],
            "total_tasks": transfer["metrics"][direction]["command TF-IDF"]["total_tasks"],
            "task_macro_BA": transfer["metrics"][direction]["command TF-IDF"]["task_macro_BA"],
            "pooled_BA": transfer["metrics"][direction]["command TF-IDF"]["pooled_BA"],
        }

    output = {
        "protocol": "Unigram/bigram TF-IDF + class-weight-equivalent logistic regression (C=1), fixed threshold 0.5; fit vocabulary and classifier on training records only.",
        "split_sources": {
            "pooled_task_holdout": str(RUNNER.relative_to(ROOT)),
            "CTH_family_holdout": str(RUNNER.relative_to(ROOT)),
            "AIT_joint_task_source_holdout": str(joint_splits.relative_to(ROOT)),
            "strict_transfer": "research/experiments/human_agent_bst_v3/cross_dataset_protocol.md",
        },
        "results": results,
        "hashes": {
            str(RUNNER.relative_to(ROOT)): sha256(RUNNER),
            str(joint_splits.relative_to(ROOT)): sha256(joint_splits),
            "research/experiments/human_agent_bst_v3/cross_dataset_protocol.md": sha256(ROOT / "research/experiments/human_agent_bst_v3/cross_dataset_protocol.md"),
        },
    }
    (OUT / "metrics.json").write_text(json.dumps(output, indent=2) + "\n")
    with (OUT / "predictions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    print(json.dumps({name: round(item["task_macro_BA"] * 100, 1)
                      for name, item in results.items()}, indent=2))


if __name__ == "__main__":
    main()
