#!/usr/bin/env python3
"""Nested, same-task H/A pairwise ranking using frozen B/S(/T) feature arms."""
from __future__ import annotations

import collections
import csv
import gzip
import hashlib
import io
import json
import math
import pathlib
import re
import shlex
import sys
import time
import zipfile

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = pathlib.Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from attackagent.fingerprint_v2 import fingerprint_matrix, summarize, command_composition_profile
from attackagent.traces import ATOM_GROUP, ASSIGNMENT, WRAPPERS, command_heads, terminal_lines
from research.experiments.behavioral_fingerprint_v2.command_categories import CATEGORY_LIST, categorize_sequence
from research.experiments.log_fingerprint_pilot_v1.run import ARCHIVE_SHA, RAW as AIT_RAW, load_runs
from research.experiments.overnight_fingerprint_v1.run import load_corpus
from research.scripts.build_behavior_corpus_v1 import shell_inputs

EXP = pathlib.Path(__file__).resolve().parent
OUT = ROOT / "research/results/human_agent_bst_v3/paired_task_ranking"
SEED = 20261123
MAX_EVENTS = 128
WINDOW = 8
MIN_EVENTS = 2
CS = (0.1, 1.0, 10.0)


def rel(commands: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Exact compact B/S trace summary used by the pooled H/A classifier."""
    n = len(commands)
    counts = collections.Counter(commands)
    actions = [ATOM_GROUP.get(v) for v in commands]
    known = [v for v in actions if v is not None]
    action_counts = collections.Counter(known)
    repeat = [commands[i] == commands[i - 1] for i in range(1, n)]
    lag2 = [commands[i] == commands[i - 2] for i in range(2, n)]
    aba = [commands[i] == commands[i - 2] and commands[i] != commands[i - 1]
           for i in range(2, n)]
    gaps, latest, novelty = [], {}, []
    for i, value in enumerate(commands):
        novelty.append(value not in latest)
        if value in latest:
            gaps.append((i - latest[value]) / max(1, n - 1))
        latest[value] = i
    runs, run, previous = [], 0, None
    for value in commands:
        run = run + 1 if value == previous else 1
        if value != previous and previous is not None:
            runs.append(last)
        previous, last = value, run
    if n:
        runs.append(last)
    b = [
        len(counts) / n,
        _entropy(commands) / math.log2(n) if n > 1 else np.nan,
        max(counts.values()) / n,
        sum(value == 1 for value in counts.values()) / max(1, len(counts)),
        sum(value * value for value in counts.values()) / (n * n),
        len(action_counts) / len(known) if known else np.nan,
        _entropy(known) / math.log2(len(known)) if len(known) > 1 else np.nan,
        max(action_counts.values()) / len(known) if known else np.nan,
        np.mean(repeat) if repeat else np.nan,
        max(runs) / n if runs else np.nan,
    ]
    s = [
        np.mean(novelty),
        np.mean(novelty[:max(1, (n + 1) // 2)]),
        np.mean(novelty[n // 2:]),
        float(np.median(gaps)) if gaps else np.nan,
        float(np.mean(gaps)) if gaps else np.nan,
        np.mean(lag2) if lag2 else np.nan,
        np.mean(aba) if aba else np.nan,
        np.mean([actions[i] != actions[i - 1] for i in range(1, n)
                 if actions[i] is not None and actions[i - 1] is not None])
        if any(actions[i] is not None and actions[i - 1] is not None for i in range(1, n)) else np.nan,
        len(set(zip(commands, commands[1:]))) / (n - 1) if n > 1 else np.nan,
        _entropy([(actions[i - 1], actions[i]) for i in range(1, n)
                  if actions[i] is not None and actions[i - 1] is not None]) /
        math.log2(sum(actions[i] is not None and actions[i - 1] is not None
                      for i in range(1, n)))
        if sum(actions[i] is not None and actions[i - 1] is not None
               for i in range(1, n)) > 1 else np.nan,
    ]
    return np.asarray(b, float), np.asarray(s, float)


def _entropy(values) -> float:
    counts = collections.Counter(values)
    n = len(values)
    return -sum((v / n) * math.log2(v / n) for v in counts.values()) if n else np.nan


def compact_bs(commands: list[str]) -> np.ndarray:
    commands = commands[:MAX_EVENTS]
    b, s = rel(commands)
    bmat, smat = [b], [s]
    for width in (4, 8, 16):
        parts = [commands[i:i + width] for i in range(0, len(commands), width)
                 if len(commands[i:i + width]) >= MIN_EVENTS]
        if not parts:
            parts = [commands]
        for source, target in (([rel(part)[0] for part in parts], bmat),
                               ([rel(part)[1] for part in parts], smat)):
            matrix = np.stack(source)
            reduced = []
            for col in matrix.T:
                col = col[np.isfinite(col)]
                reduced.append(float(np.mean(col)) if len(col) else np.nan)
            target.append(np.asarray(reduced, dtype=float))
            reduced = []
            for col in matrix.T:
                col = col[np.isfinite(col)]
                reduced.append(float(np.std(col)) if len(col) else np.nan)
            target.append(np.asarray(reduced, dtype=float))
    return np.concatenate([*bmat, *smat])


def category_profile(commands: list[str]) -> np.ndarray:
    categories = [value for value in CATEGORY_LIST if value != "agent_tools"]
    lookup = {name: i for i, name in enumerate(categories)}
    ids = [lookup[name] for name in categorize_sequence(commands) if name in lookup]
    freq = np.zeros(len(categories), dtype=float)
    trans = np.zeros((len(categories), len(categories)), dtype=float)
    for value in ids:
        freq[value] += 1
    if ids:
        freq /= len(ids)
    for left, right in zip(ids, ids[1:]):
        trans[left, right] += 1
    if len(ids) > 1:
        trans /= len(ids) - 1
    return np.r_[freq, trans.ravel()]


def command_heads_all(text: str) -> list[str]:
    names, heredoc_end = [], None
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if heredoc_end is not None:
            if line == heredoc_end:
                heredoc_end = None
            continue
        marker = re.search(r"<<-?\s*['\"]?([A-Za-z_][A-Za-z0-9_]*)", line)
        if marker:
            heredoc_end = marker.group(1)
        try:
            lexer = shlex.shlex(line, posix=True, punctuation_chars=";&|")
            lexer.whitespace_split = True
            lexer.commenters = "#"
            tokens = list(lexer)
        except ValueError:
            continue
        at_start = True
        for token in tokens:
            if token and all(ch in ";&|" for ch in token):
                at_start = True
                continue
            if not at_start:
                continue
            base = pathlib.Path(token).name.lower()
            if ASSIGNMENT.match(token) or base in WRAPPERS:
                continue
            if base:
                names.append(base)
            at_start = False
    return names


def recover_cth_commands(records: list[dict]) -> list[dict]:
    raw_root = ROOT / "research/data/raw/cyber-task-horizons"
    by_path = collections.defaultdict(list)
    for record in records:
        raw_path, member = record["record_locator"].split("#", 1)
        by_path[raw_path].append((record, member))
    recovered = []
    for raw_path, members in sorted(by_path.items()):
        path = raw_root / raw_path
        if path.name.endswith(".gz"):
            with gzip.open(path, "rb") as fh:
                archive = zipfile.ZipFile(io.BytesIO(fh.read()))
        else:
            archive = zipfile.ZipFile(path)
        with archive:
            for record, member in members:
                sample = json.loads(archive.read(member))
                if record["mode"] == "human":
                    logs = sample.get("store", {}).get("HumanAgentState:logs", {})
                    texts = [line for key, value in sorted(logs.items())
                             if key.endswith(".input") and isinstance(value, str)
                             for line in terminal_lines(value)]
                else:
                    texts, _ = shell_inputs(sample.get("messages", []))
                heads = command_heads_all("\n".join(texts))
                if [v for v in heads if v in ATOM_GROUP] != record["commands"]:
                    raise AssertionError(f"Stored-command projection mismatch: {record['trace_id']}")
                if command_heads("\n".join(texts)) != record["commands"]:
                    raise AssertionError(f"Original command parser mismatch: {record['trace_id']}")
                recovered.append({**record, "commands": heads,
                                  "actions": [ATOM_GROUP.get(v) for v in heads]})
    return recovered


def make_row(record: dict, dataset: str) -> dict | None:
    if dataset == "AIT":
        events = [event for event in record["events"] if event["login"]][:MAX_EVENTS]
        commands = [event["command"] for event in events]
        timestamps = [event.get("time") for event in events]
        task, label, identity = record["task"], int(record["y"]), record["id"]
    else:
        commands = record["commands"][:MAX_EVENTS]
        timestamps = [None] * len(commands)
        task, label, identity = record["task_group"], int(record["mode"] == "agent"), record["trace_id"]
    if len(commands) < MIN_EVENTS:
        return None
    actions = [ATOM_GROUP.get(command) for command in commands]
    blocks, _ = fingerprint_matrix(commands, actions=actions, timestamps=timestamps,
                                   window=WINDOW, min_window_events=MIN_EVENTS,
                                   max_events=MAX_EVENTS)
    if blocks is None:
        return None
    bs = compact_bs(commands)
    categories = category_profile(commands)
    repertoire = command_composition_profile(commands)
    timing = summarize(blocks["T"])
    features = {
        "compact_BS": bs,
        "command_repertoire": repertoire,
        "BS_plus_repertoire": np.r_[bs, repertoire],
        "BS_plus_categories": np.r_[bs, categories],
        "expanded_BS": np.r_[bs, categories, repertoire],
    }
    if dataset == "AIT":
        features["compact_BST"] = np.r_[bs, timing]
        features["expanded_BST"] = np.r_[bs, categories, repertoire, timing]
    return {"dataset": dataset, "id": identity, "task": task, "y": label,
            "n_events": len(commands), **features}


def task_fold_ids(rows: list[dict], n_splits: int) -> np.ndarray:
    tasks = sorted({row["task"] for row in rows})
    task_to_fold = {task: i % n_splits for i, task in enumerate(tasks)}
    return np.asarray([task_to_fold[row["task"]] for row in rows], dtype=int)


def task_pair_scores(rows: list[dict], scores: np.ndarray) -> dict[str, float]:
    by_task = collections.defaultdict(lambda: {0: [], 1: []})
    for i, row in enumerate(rows):
        by_task[row["task"]][row["y"]].append(float(scores[i]))
    result = {}
    for task, classes in sorted(by_task.items()):
        if not classes[0] or not classes[1]:
            continue
        comparisons = [float(agent > human) + 0.5 * float(agent == human)
                       for agent in classes[1] for human in classes[0]]
        result[task] = float(np.mean(comparisons))
    return result


def fit_ranker(rows: list[dict], feature: str, c_value: float):
    x_raw = np.asarray([row[feature] for row in rows], dtype=float)
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    x_imp = imputer.fit_transform(x_raw)
    scaler = StandardScaler()
    x = scaler.fit_transform(x_imp)
    by_task = collections.defaultdict(lambda: {0: [], 1: []})
    for i, row in enumerate(rows):
        by_task[row["task"]][row["y"]].append(i)
    pair_x, pair_y, pair_weight = [], [], []
    eligible_tasks = [task for task, cls in by_task.items() if cls[0] and cls[1]]
    for task in eligible_tasks:
        human, agent = by_task[task][0], by_task[task][1]
        weight = 1.0 / (2 * len(eligible_tasks) * len(human) * len(agent))
        for hi in human:
            for ai in agent:
                diff = x[ai] - x[hi]
                pair_x.extend((diff, -diff))
                pair_y.extend((1, 0))
                pair_weight.extend((weight, weight))
    pair_weight = np.asarray(pair_weight, dtype=float)
    pair_weight *= len(pair_weight) / pair_weight.sum()
    model = LogisticRegression(C=c_value, fit_intercept=False, solver="liblinear",
                               max_iter=2000, random_state=SEED)
    model.fit(np.asarray(pair_x), np.asarray(pair_y), sample_weight=pair_weight)
    return imputer, scaler, model


def predict_scores(fitted, rows: list[dict], feature: str) -> np.ndarray:
    imputer, scaler, model = fitted
    x = scaler.transform(imputer.transform(np.asarray([row[feature] for row in rows], dtype=float)))
    return model.decision_function(x)


def nested_for_arm(rows: list[dict], feature: str, n_outer: int = 5):
    n_outer = min(n_outer, len({row["task"] for row in rows}))
    outer_folds = task_fold_ids(rows, n_outer)
    predictions, selections = [], []
    for outer in range(n_outer):
        train_idx = np.flatnonzero(outer_folds != outer)
        test_idx = np.flatnonzero(outer_folds == outer)
        train = [rows[i] for i in train_idx]
        test = [rows[i] for i in test_idx]
        n_inner = min(3, len({row["task"] for row in train}))
        inner_folds = task_fold_ids(train, n_inner)
        candidate_scores = {}
        for c_value in CS:
            per_task = []
            for inner in range(n_inner):
                itr = [row for i, row in enumerate(train) if inner_folds[i] != inner]
                iva = [row for i, row in enumerate(train) if inner_folds[i] == inner]
                fitted = fit_ranker(itr, feature, c_value)
                score = predict_scores(fitted, iva, feature)
                per_task.extend(task_pair_scores(iva, score).values())
            candidate_scores[c_value] = float(np.mean(per_task))
        selected_c = max(CS, key=lambda c_value: (candidate_scores[c_value], -c_value))
        fitted = fit_ranker(train, feature, selected_c)
        score = predict_scores(fitted, test, feature)
        per_task = task_pair_scores(test, score)
        selections.append({"outer_fold": outer, "selected_C": selected_c,
                           "inner_task_pair_accuracy": candidate_scores[selected_c],
                           "inner_candidates": {str(k): v for k, v in candidate_scores.items()},
                           "train_tasks": len({row["task"] for row in train}),
                           "test_tasks": len({row["task"] for row in test})})
        for row, value in zip(test, score):
            predictions.append({"dataset": row["dataset"], "feature": feature,
                                "outer_fold": outer, "task": row["task"], "trace_id": row["id"],
                                "label": row["y"], "n_events": row["n_events"],
                                "trace_score": float(value), "selected_C": selected_c})
    per_task = {}
    by_task_predictions = collections.defaultdict(list)
    for row in predictions:
        by_task_predictions[row["task"]].append(row)
    for task, task_rows in sorted(by_task_predictions.items()):
        labels = [row["label"] for row in task_rows]
        scores = [row["trace_score"] for row in task_rows]
        per_task[task] = task_pair_scores(
            [{"task": task, "y": label} for label in labels], np.asarray(scores)
        )[task]
    return predictions, selections, per_task


def bootstrap_mean(values: list[float], seed: int, draws: int = 10000):
    array = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(array), size=(draws, len(array)))
    means = array[index].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def paired_bootstrap_delta(left: dict[str, float], right: dict[str, float], seed: int):
    tasks = sorted(set(left) & set(right))
    delta = np.asarray([left[task] - right[task] for task in tasks], float)
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(delta), size=(10000, len(delta)))
    draws = delta[index].mean(axis=1)
    return {"tasks": len(tasks), "mean_delta": float(delta.mean()),
            "ci95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]}


def strict_transfer(data: dict[str, list[dict]]):
    common_arms = ["compact_BS", "command_repertoire", "BS_plus_repertoire",
                   "BS_plus_categories", "expanded_BS"]
    transfer, predictions = {}, []
    for source, target in (("AIT", "CTH"), ("CTH", "AIT")):
        train, test = data[source], data[target]
        n_folds = 3 if source == "AIT" else 5
        folds = task_fold_ids(train, n_folds)
        transfer[source + "_to_" + target] = {"source_folds": n_folds, "arms": {}}
        for feature in common_arms:
            candidates = {}
            for c_value in CS:
                per_task = []
                for fold in range(n_folds):
                    fit_rows = [row for i, row in enumerate(train) if folds[i] != fold]
                    val_rows = [row for i, row in enumerate(train) if folds[i] == fold]
                    fitted = fit_ranker(fit_rows, feature, c_value)
                    val_scores = predict_scores(fitted, val_rows, feature)
                    per_task.extend(task_pair_scores(val_rows, val_scores).values())
                candidates[c_value] = float(np.mean(per_task))
            selected_c = max(CS, key=lambda value: (candidates[value], -value))
            fitted = fit_ranker(train, feature, selected_c)
            target_scores = predict_scores(fitted, test, feature)
            per_task = task_pair_scores(test, target_scores)
            arm_result = {
                "selected_C": selected_c,
                "source_grouped_task_pair_accuracy": candidates[selected_c],
                "source_candidates": {str(k): v for k, v in candidates.items()},
                "target_task_pairwise_accuracy": float(np.mean(list(per_task.values()))),
                "target_task_bootstrap_ci95": bootstrap_mean(list(per_task.values()), SEED + 10),
                "target_tasks": len(per_task),
                "target_traces": len(test),
                "target_per_task": per_task,
            }
            transfer[source + "_to_" + target]["arms"][feature] = arm_result
            for row, score in zip(test, target_scores):
                predictions.append({"train_dataset": source, "test_dataset": target,
                                    "feature": feature, "task": row["task"],
                                    "trace_id": row["id"], "label_for_scoring_only": row["y"],
                                    "trace_score": float(score), "selected_C": selected_c})
    return transfer, predictions


def dataset_rows():
    raw = [row for row in load_corpus()
           if row["source_dataset"] == "cyber-task-horizons"
           and row["track"] in ("ctf", "security") and row["mode"] in ("human", "agent")]
    counts = collections.Counter((row["task_group"], row["mode"]) for row in raw)
    raw = [row for row in raw if counts[row["task_group"], "human"] and
           counts[row["task_group"], "agent"]]
    cth = recover_cth_commands(raw)
    out = {}
    for dataset, records in (("CTH", cth), ("AIT", load_runs())):
        rows = [value for record in records if (value := make_row(record, dataset)) is not None]
        counts = collections.Counter((row["task"], row["y"]) for row in rows)
        rows = [row for row in rows if counts[row["task"], 0] and counts[row["task"], 1]]
        assert {row["y"] for row in rows} == {0, 1}
        out[dataset] = rows
    return out


def main():
    started = time.monotonic()
    data = dataset_rows()
    arms = {
        "CTH": ["compact_BS", "command_repertoire", "BS_plus_repertoire",
                "BS_plus_categories", "expanded_BS"],
        "AIT": ["compact_BS", "command_repertoire", "BS_plus_repertoire",
                "BS_plus_categories", "expanded_BS", "compact_BST", "expanded_BST"],
    }
    all_predictions, selections, metrics = [], {}, {}
    for dataset, rows in data.items():
        dataset_metrics, dataset_predictions, dataset_selections = {}, [], {}
        for feature in arms[dataset]:
            pred, selected, per_task = nested_for_arm(rows, feature)
            mean = float(np.mean(list(per_task.values())))
            result = {"task_pairwise_accuracy": mean,
                      "task_bootstrap_ci95": bootstrap_mean(list(per_task.values()), SEED),
                      "tasks": len(per_task), "traces": len(rows),
                      "human_traces": sum(row["y"] == 0 for row in rows),
                      "agent_traces": sum(row["y"] == 1 for row in rows),
                      "per_task": per_task}
            dataset_metrics[feature] = result
            dataset_selections[feature] = selected
            dataset_predictions.extend(pred)
            all_predictions.extend(pred)
        compact_name = "compact_BS"
        delta_name = "expanded_BS"
        deltas = {delta_name: paired_bootstrap_delta(
            dataset_metrics[delta_name]["per_task"],
            dataset_metrics[compact_name]["per_task"], SEED + 1)}
        if dataset == "AIT":
            deltas["expanded_BST_vs_compact_BST"] = paired_bootstrap_delta(
                dataset_metrics["expanded_BST"]["per_task"],
                dataset_metrics["compact_BST"]["per_task"], SEED + 2)
        metrics[dataset] = {"cohort": {"traces": len(rows),
                                      "human_traces": sum(row["y"] == 0 for row in rows),
                                      "agent_traces": sum(row["y"] == 1 for row in rows),
                                      "tasks": len({row["task"] for row in rows})},
                           "arms": dataset_metrics, "paired_deltas": deltas,
                           "outer_selection": dataset_selections}
    OUT.mkdir(parents=True, exist_ok=True)
    transfer_results, transfer_predictions = strict_transfer(data)
    source_paths = [
        ROOT / "research/results/behavior_corpus_v1/trace_registry.csv",
        ROOT / "research/results/behavior_corpus_v1/evidence.jsonl",
        ROOT / "research/data/raw/cyber-task-horizons/download_manifest.json",
        AIT_RAW / "data.zip",
    ]
    input_hashes = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in source_paths}
    (OUT / "metrics.json").write_text(json.dumps({
        "status": "post-hoc exploratory; all included sources and prior results inspected",
        "protocol_sha256": hashlib.sha256((EXP / "PROTOCOL.md").read_bytes()).hexdigest(),
        "runner_sha256": hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),
        "seed": SEED, "outer_folds": 5, "inner_folds": 3,
        "regularization_candidates": CS, "event_cap": MAX_EVENTS,
        "window": WINDOW, "minimum_events": MIN_EVENTS,
        "training_unit": "task-matched H/A pair; equal task and within-task pair weights",
        "test_unit": "task-level mean pairwise ranking accuracy; bootstrap tasks",
        "strict_cross_dataset_pairwise_ranking": transfer_results,
        "data_manifest_hashes": input_hashes,
        "ait_archive_sha256_pinned": ARCHIVE_SHA,
        "results": metrics, "elapsed_seconds": time.monotonic() - started,
    }, indent=2, ensure_ascii=False) + "\n")
    with (OUT / "predictions.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(all_predictions[0]))
        writer.writeheader()
        writer.writerows(all_predictions)
    with (OUT / "cross_dataset_predictions.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(transfer_predictions[0]))
        writer.writeheader()
        writer.writerows(transfer_predictions)
    compacted = {key: {name: {"task_pairwise_accuracy": value["task_pairwise_accuracy"],
                              "task_bootstrap_ci95": value["task_bootstrap_ci95"],
                              "tasks": value["tasks"]}
                       for name, value in item["arms"].items()}
                 for key, item in metrics.items()}
    print(json.dumps(compacted, indent=2))


if __name__ == "__main__":
    main()
