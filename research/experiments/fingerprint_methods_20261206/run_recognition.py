#!/usr/bin/env python3
"""Explore small sequence models and frozen CodeBERT for source-label recognition."""
from __future__ import annotations

import collections
import csv
import gzip
import hashlib
import io
import json
import math
import re
import shlex
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from attackagent.fingerprint_v2 import fingerprint_matrix, summarize, command_composition_profile
from attackagent.traces import ATOM_GROUP, ASSIGNMENT, WRAPPERS, terminal_lines
from research.experiments.bst_dimension_selection.paper_config import SCALAR_LEGACY_IDS
from research.experiments.log_fingerprint_pilot_v1.run import load_runs
from research.experiments.overnight_fingerprint_v1.run import load_corpus
from research.scripts.build_behavior_corpus_v1 import shell_inputs

OUT = ROOT / "research/results/fingerprint_methods_20261206/recognition"
RAW = ROOT / "research/data/raw/cyber-task-horizons"
SEED = 20261206
NN_SEEDS = (20261206, 20261207, 20261208)
N_OUTER = 5
MODEL_ID = "microsoft/codebert-base"
MODEL_REVISION = "3b0952feddeffad0063f274080e3c23d75e7eb39"
MAX_EVENTS = 128
MAX_TOKENS = 512


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(json_safe(obj), indent=2, ensure_ascii=False,
                               allow_nan=False) + "\n")
    tmp.replace(path)


def json_safe(x):
    if isinstance(x, dict):
        return {str(k): json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    if isinstance(x, np.ndarray):
        return json_safe(x.tolist())
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def command_heads_all(text):
    """Extract first command tokens only, matching the current pooled classifier."""
    names = []
    heredoc_end = None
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
            base = Path(token).name.lower()
            if ASSIGNMENT.match(token) or base in WRAPPERS:
                continue
            if base:
                names.append(base)
            at_start = False
    return names


def reconstruct_cth_commands(records):
    grouped = collections.defaultdict(list)
    for row in records:
        raw_path, member = row["record_locator"].split("#", 1)
        grouped[raw_path].append((row, member))
    parsed = {}
    for raw_path, items in sorted(grouped.items()):
        path = RAW / raw_path
        if path.name.endswith(".gz"):
            with gzip.open(path, "rb") as fh:
                archive = zipfile.ZipFile(io.BytesIO(fh.read()))
        else:
            archive = zipfile.ZipFile(path)
        with archive:
            for row, member in items:
                sample = json.loads(archive.read(member))
                if row["mode"] == "human":
                    logs = sample.get("store", {}).get("HumanAgentState:logs", {})
                    texts = [line for key, value in sorted(logs.items())
                             if key.endswith(".input") and isinstance(value, str)
                             for line in terminal_lines(value)]
                else:
                    texts, _ = shell_inputs(sample.get("messages", []))
                all_commands = command_heads_all("\n".join(texts))
                known_projection = [name for name in all_commands if name in ATOM_GROUP]
                if known_projection != row["commands"]:
                    raise ValueError("The reconstructed CTH command projection differs from the frozen corpus")
                commands = all_commands[:MAX_EVENTS]
                parsed[row["trace_id"]] = commands
    return parsed


def scalar_profile(commands, timestamps, dataset):
    commands = commands[:MAX_EVENTS]
    actions = [ATOM_GROUP.get(command) for command in commands]
    minimum = 2 if dataset == "CTH" else 4
    blocks, _ = fingerprint_matrix(commands, actions=actions, timestamps=timestamps,
                                   window=8, min_window_events=minimum, max_events=MAX_EVENTS)
    if blocks is None:
        scalar = np.full(3 * len(SCALAR_LEGACY_IDS), np.nan)
    else:
        values = []
        for feature in SCALAR_LEGACY_IDS:
            block = feature[0]
            col = int(feature[1:]) - 1
            values.extend(summarize(blocks[block][:, [col]]).tolist())
        scalar = np.asarray(values, dtype=float)
    presence = command_composition_profile(commands)
    return scalar, np.r_[scalar, presence], np.r_[scalar[[3 * i + j for i, f in enumerate(SCALAR_LEGACY_IDS)
                                                             if f[0] in "BS" for j in range(3)]], presence]


def load_source_rows():
    started = time.time()
    raw = [r for r in load_corpus()
           if r["source_dataset"] == "cyber-task-horizons"
           and r["track"] in ("ctf", "security")
           and r["mode"] in ("human", "agent")]
    task_modes = collections.Counter((r["task_group"], r["mode"]) for r in raw)
    raw = [r for r in raw if task_modes[r["task_group"], "human"]
           and task_modes[r["task_group"], "agent"]]
    cth_commands = reconstruct_cth_commands(raw)
    records = []
    for row in raw:
        commands = cth_commands[row["trace_id"]]
        if len(commands) < 2:
            continue
        scalar, profile, bs_profile = scalar_profile(commands, [None] * len(commands), "CTH")
        records.append({"id": row["trace_id"], "dataset": "CTH", "task": row["task_group"],
                        "source": "unobserved", "y": int(row["mode"] == "agent"),
                        "commands": commands, "actions": [ATOM_GROUP.get(c, "<UNK>") for c in commands],
                        "scalar": scalar, "profile": profile, "bs_profile": bs_profile,
                        "text": " ; ".join(commands) if commands else "EMPTYTOKEN"})

    for source_row in load_runs():
        events = [e for e in source_row["events"] if e["login"]][:MAX_EVENTS]
        commands = [e["command"] for e in events]
        if len(commands) < 2:
            continue
        timestamps = [e["time"] for e in events]
        scalar, profile, bs_profile = scalar_profile(commands, timestamps, "AIT")
        records.append({"id": source_row["id"], "dataset": "AIT", "task": source_row["task"],
                        "source": source_row["source"], "y": int(source_row["y"]),
                        "commands": commands, "actions": [ATOM_GROUP.get(c, "<UNK>") for c in commands],
                        "scalar": scalar, "profile": profile, "bs_profile": bs_profile,
                        "text": " ; ".join(commands) if commands else "EMPTYTOKEN"})
    audit = {"cth_records": sum(r["dataset"] == "CTH" for r in records),
             "ait_records": sum(r["dataset"] == "AIT" for r in records),
             "cth_tasks": len({r["task"] for r in records if r["dataset"] == "CTH"}),
             "ait_tasks": len({r["task"] for r in records if r["dataset"] == "AIT"}),
             "cth_human": sum(r["y"] == 0 for r in records if r["dataset"] == "CTH"),
             "cth_agent": sum(r["y"] == 1 for r in records if r["dataset"] == "CTH"),
             "ait_human": sum(r["y"] == 0 for r in records if r["dataset"] == "AIT"),
             "ait_agent": sum(r["y"] == 1 for r in records if r["dataset"] == "AIT"),
             "ait_human_source_groups": len({r["source"] for r in records if r["dataset"] == "AIT" and r["y"] == 0}),
             "ait_agent_source_groups": len({r["source"] for r in records if r["dataset"] == "AIT" and r["y"] == 1}),
             "elapsed_seconds": time.time() - started,
             "inputs": "command-head sequences from the frozen CTH evidence adapter and AIT login-attributable executable events",
             "excluded_inputs": ["labels", "task identifiers", "source identifiers", "prompts", "shell outputs", "arguments"]}
    return records, audit


def group_keys(rows, panel):
    if panel == "task_holdout":
        return [(r["dataset"], r["task"]) for r in rows]
    if panel == "source_holdout":
        return [r["task"] if r["dataset"] == "CTH" else (r["y"], r["source"]) for r in rows]
    raise ValueError(panel)


def fold_assignment(keys, n):
    unique = set(keys)
    if any(isinstance(key, tuple) and len(key) == 2 and isinstance(key[0], (int, np.integer))
           for key in unique):
        mapping = {}
        task_groups = sorted((key for key in unique if isinstance(key, str)))
        mapping.update({key: i % n for i, key in enumerate(task_groups)})
        for role in (0, 1):
            role_groups = sorted((key for key in unique
                                  if isinstance(key, tuple) and key[0] == role), key=lambda x: x[1])
            mapping.update({key: i % n for i, key in enumerate(role_groups)})
    elif any(isinstance(key, tuple) and len(key) == 2 and isinstance(key[0], str)
             for key in unique):
        mapping = {}
        for dataset in sorted({key[0] for key in unique if isinstance(key, tuple)}):
            groups = sorted((key for key in unique
                             if isinstance(key, tuple) and key[0] == dataset),
                            key=lambda x: str(x[1]))
            mapping.update({key: i % n for i, key in enumerate(groups)})
    else:
        ordered = sorted(unique, key=lambda x: str(x))
        mapping = {key: i % n for i, key in enumerate(ordered)}
    return np.asarray([mapping[key] for key in keys], dtype=int)


def inner_splits(train_indices, keys, y, n_splits=3):
    local_keys = [keys[i] for i in train_indices]
    assignment = fold_assignment(local_keys, n_splits)
    for fold in range(n_splits):
        valid = np.asarray(train_indices)[assignment == fold]
        fit = np.asarray(train_indices)[assignment != fold]
        if len(valid) and len(fit) and len(np.unique(y[fit])) == 2 and len(np.unique(y[valid])) == 2:
            yield fit, valid


def estimator(rep, kind, parameter):
    if rep == "command_tfidf":
        feature = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True,
                                  token_pattern=r"(?u)\b[\w.+-]+\b", lowercase=True,
                                  min_df=1, max_features=50000)
        steps = [("features", feature)]
    elif rep in {"bst_profile", "common_bs_profile"}:
        core_dims = 39 if rep == "bst_profile" else 27
        core_steps = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
        if kind == "lr":
            core_steps.append(("scale", StandardScaler()))
        transformer = ColumnTransformer([
            ("continuous", Pipeline(core_steps), slice(0, core_dims)),
            ("B_entity_presence", "passthrough", slice(core_dims, None)),
        ], remainder="drop")
        steps = [("features", transformer)]
    else:
        steps = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
        if rep == "codebert_pca16":
            steps.extend([("scale", StandardScaler()),
                          ("pca", PCA(n_components=16, svd_solver="randomized",
                                       random_state=SEED))])
        elif kind == "lr":
            steps.append(("scale", StandardScaler()))
    if kind == "lr":
        clf = LogisticRegression(C=float(parameter), solver="liblinear", max_iter=2000,
                                 random_state=SEED)
    else:
        clf = ExtraTreesClassifier(n_estimators=120, max_depth=int(parameter),
                                   min_samples_leaf=3,
                                   n_jobs=1, random_state=SEED)
    steps.append(("clf", clf))
    return Pipeline(steps)


def matrix_for(rows, rep, indices):
    if rep == "command_tfidf":
        return [rows[i]["text"] for i in indices]
    if rep == "bst_profile":
        return np.vstack([rows[i]["profile"] for i in indices])
    if rep == "common_bs_profile":
        return np.vstack([rows[i]["bs_profile"] for i in indices])
    if rep == "codebert_pca16":
        return np.vstack([rows[i]["codebert"] for i in indices])
    raise ValueError(rep)


def balanced_cell_weights(rows, indices):
    cells = [(rows[int(i)]["dataset"], int(rows[int(i)]["y"])) for i in indices]
    counts = collections.Counter(cells)
    return np.asarray([len(indices) / (len(counts) * counts[cell]) for cell in cells], dtype=float)


def score_estimator(model, train_x, train_y, test_x, sample_weight=None):
    fit_kwargs = {"clf__sample_weight": sample_weight} if sample_weight is not None else {}
    model.fit(train_x, train_y, **fit_kwargs)
    if len(model.classes_) == 1:
        return np.full(len(test_x), float(model.classes_[0]))
    return model.predict_proba(test_x)[:, 1]


def select_candidate(rows, rep, train_idx, groups, *, candidates=None):
    y = np.asarray([r["y"] for r in rows], dtype=int)
    candidates = candidates or (("lr", .1), ("lr", 1.), ("et", 3), ("et", 5))
    splits = list(inner_splits(train_idx, groups, y))
    if not splits:
        return ("lr", .1), {"selection": "fallback_no_valid_inner_fold"}
    evaluations = []
    for kind, parameter in candidates:
        scores = []
        for fit_idx, valid_idx in splits:
            try:
                model = estimator(rep, kind, parameter)
                train_x = matrix_for(rows, rep, fit_idx)
                valid_x = matrix_for(rows, rep, valid_idx)
                pred = score_estimator(model, train_x, y[fit_idx], valid_x,
                                       balanced_cell_weights(rows, fit_idx))
                scores.append(float(balanced_accuracy_score(y[valid_idx], pred >= .5)))
            except Exception as exc:
                scores.append(None)
                failure = f"{type(exc).__name__}: {exc}"
            else:
                failure = None
        valid_scores = [x for x in scores if x is not None]
        if valid_scores:
            evaluations.append((float(np.mean(valid_scores)), -float(parameter), kind,
                                float(parameter), scores, failure))
    if not evaluations:
        raise RuntimeError(f"No model candidate fit successfully for {rep}")
    best = max(evaluations)
    return (best[2], best[3]), {"inner_task_macro_ba": best[0],
                                "candidate_scores": [
                                    {"kind": x[2], "parameter": x[3], "fold_ba": x[4],
                                     "mean_ba": x[0], "last_error": x[5]}
                                    for x in evaluations]}


def task_fold_assignment(rows, n):
    mapping = {}
    for dataset in ("CTH", "AIT"):
        tasks = sorted({r["task"] for r in rows if r["dataset"] == dataset})
        mapping.update({(dataset, task): i % n for i, task in enumerate(tasks)})
    return np.asarray([mapping[(r["dataset"], r["task"])] for r in rows], dtype=int)


def pooled_task_macro_ba(rows, indices, scores):
    by_dataset = {}
    for dataset in ("CTH", "AIT"):
        task_values = collections.defaultdict(list)
        for i, score in zip(indices, scores):
            row = rows[int(i)]
            if row["dataset"] == dataset:
                task_values[row["task"]].append((row["y"], int(score >= .5)))
        values = [balanced_accuracy_score([x[0] for x in items], [x[1] for x in items])
                  for items in task_values.values() if len({x[0] for x in items}) == 2]
        if values:
            by_dataset[dataset] = float(np.mean(values))
    return by_dataset, float(np.mean(list(by_dataset.values()))) if by_dataset else float("nan")


def select_pooled_task_candidate(rows, rep, train_idx, groups=None):
    y = np.asarray([r["y"] for r in rows], dtype=int)
    groups = groups or group_keys(rows, "task_holdout")
    candidates = (("lr", .1), ("lr", 1.), ("et", 3), ("et", 5))
    splits = list(inner_splits(train_idx, groups, y))
    if not splits:
        return ("lr", .1), {"selection": "fallback_no_valid_inner_fold"}
    evaluations = []
    for kind, parameter in candidates:
        scores, by_fold, errors = [], [], []
        for fit_idx, valid_idx in splits:
            try:
                model = estimator(rep, kind, parameter)
                pred = score_estimator(model, matrix_for(rows, rep, fit_idx), y[fit_idx],
                                       matrix_for(rows, rep, valid_idx),
                                       balanced_cell_weights(rows, fit_idx))
                per_dataset, score = pooled_task_macro_ba(rows, valid_idx, pred)
                scores.append(score)
                by_fold.append(per_dataset)
                errors.append(None)
            except Exception as exc:
                errors.append(f"{type(exc).__name__}: {exc}")
        valid_scores = [value for value in scores if np.isfinite(value)]
        if valid_scores:
            evaluations.append((float(np.mean(valid_scores)), -float(parameter), kind,
                                float(parameter), scores, by_fold, errors))
    if not evaluations:
        raise RuntimeError(f"No pooled task candidate fit successfully for {rep}")
    best = max(evaluations)
    return (best[2], best[3]), {"inner_mean_dataset_task_macro_ba": best[0],
                                "candidate_scores": [
                                    {"kind": x[2], "parameter": x[3], "fold_mean_ba": x[4],
                                     "fold_by_dataset": x[5], "errors": x[6]}
                                    for x in evaluations]}


def fit_pooled_task_panels(rows, reps):
    y = np.asarray([r["y"] for r in rows], dtype=int)
    outer = task_fold_assignment(rows, N_OUTER)
    results = {dataset: {} for dataset in ("CTH", "AIT")}
    for rep in reps:
        predictions = []
        selections = []
        for fold in range(N_OUTER):
            train_idx = np.flatnonzero(outer != fold)
            test_idx = np.flatnonzero(outer == fold)
            candidate, info = select_pooled_task_candidate(rows, rep, train_idx)
            model = estimator(rep, *candidate)
            score = score_estimator(model, matrix_for(rows, rep, train_idx), y[train_idx],
                                    matrix_for(rows, rep, test_idx),
                                    balanced_cell_weights(rows, train_idx))
            selections.append({"outer_fold": fold, "candidate": candidate, "selection": info})
            for i, value in zip(test_idx, score):
                row = rows[int(i)]
                predictions.append({"method": rep, "dataset": row["dataset"],
                                    "panel": "task_holdout", "fold": fold,
                                    "trace_id": row["id"], "task": row["task"],
                                    "y": int(row["y"]), "score": float(value)})
        for dataset in ("CTH", "AIT"):
            subset = [row for row in predictions if row["dataset"] == dataset]
            results[dataset][rep] = {"metrics": summarize_predictions(subset),
                                     "predictions": subset,
                                     "model_selection": selections}
            print(f"{dataset} pooled task_holdout {rep}: BA="
                  f"{results[dataset][rep]['metrics']['task_macro_balanced_accuracy']*100:.2f}%",
                  flush=True)
    return results


def summarize_predictions(records, draw=3000):
    y = np.asarray([r["y"] for r in records], dtype=int)
    score = np.asarray([r["score"] for r in records], dtype=float)
    pred = score >= .5
    groups = collections.defaultdict(list)
    for row, p in zip(records, pred):
        groups[row["task"]].append((row["y"], int(p)))
    per_task = [balanced_accuracy_score([x[0] for x in values], [x[1] for x in values])
                for values in groups.values() if len({x[0] for x in values}) == 2]
    rng = np.random.default_rng(SEED)
    if per_task:
        idx = rng.integers(0, len(per_task), size=(draw, len(per_task)))
        ci = np.quantile(np.asarray(per_task)[idx].mean(axis=1), [.025, .975]).tolist()
    else:
        ci = None
    return {"n": len(y), "human": int(np.sum(y == 0)), "agent": int(np.sum(y == 1)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "task_macro_balanced_accuracy": float(np.mean(per_task)) if per_task else None,
            "task_macro_ba_cluster_bootstrap_95ci": ci,
            "human_recall": float(recall_score(y, pred, pos_label=0)),
            "agent_recall": float(recall_score(y, pred, pos_label=1)),
            "roc_auc": float(roc_auc_score(y, score)) if len(np.unique(y)) == 2 else None,
            "tasks_with_both_labels": len(per_task)}


def fit_outer_panel(rows, dataset, panel, reps):
    if panel != "task_holdout":
        raise ValueError("Single-dataset outer CV is reserved for task holdout")
    subset = [r for r in rows if r["dataset"] == dataset]
    y = np.asarray([r["y"] for r in subset], dtype=int)
    keys = group_keys(subset, panel)
    outer = fold_assignment(keys, N_OUTER)
    results = {}
    selections = {}
    for rep in reps:
        predictions = []
        selections[rep] = []
        for fold in range(N_OUTER):
            train_idx = np.flatnonzero(outer != fold)
            test_idx = np.flatnonzero(outer == fold)
            if not len(test_idx) or len(np.unique(y[train_idx])) != 2:
                continue
            candidate, select_info = select_candidate(subset, rep, train_idx, keys)
            model = estimator(rep, *candidate)
            score = score_estimator(model, matrix_for(subset, rep, train_idx), y[train_idx],
                                    matrix_for(subset, rep, test_idx),
                                    balanced_cell_weights(subset, train_idx))
            selections[rep].append({"outer_fold": fold, "candidate": candidate,
                                    "selection": select_info})
            for i, value in zip(test_idx, score):
                row = subset[i]
                predictions.append({"method": rep, "dataset": dataset, "panel": panel,
                                    "fold": fold, "trace_id": row["id"], "task": row["task"],
                                    "y": int(row["y"]), "score": float(value)})
        results[rep] = {"metrics": summarize_predictions(predictions),
                        "predictions": predictions, "model_selection": selections[rep]}
        print(f"{dataset} {panel} {rep}: BA="
              f"{results[rep]['metrics']['task_macro_balanced_accuracy']*100:.2f}% "
              f"(n={results[rep]['metrics']['n']})", flush=True)
    return results


def fit_ait_source_panel(rows, reps):
    """Hold out two AIT Human participants and one Agent model family per fold."""
    combined = [r for r in rows if r["dataset"] in ("CTH", "AIT")]
    ait = [r for r in combined if r["dataset"] == "AIT"]
    humans = sorted({r["source"] for r in ait if r["y"] == 0})
    agents = sorted({r["source"] for r in ait if r["y"] == 1})
    source_fold = {(0, source): i % 3 for i, source in enumerate(humans)}
    source_fold.update({(1, source): i % 3 for i, source in enumerate(agents)})
    test_fold = np.full(len(combined), -1, dtype=int)
    for i, row in enumerate(combined):
        if row["dataset"] == "AIT":
            test_fold[i] = source_fold[row["y"], row["source"]]
    groups = group_keys(combined, "source_holdout")
    y = np.asarray([r["y"] for r in combined], dtype=int)
    results = {}
    for rep in reps:
        predictions = []
        selections = []
        for fold in range(3):
            test_idx = np.flatnonzero(test_fold == fold)
            train_idx = np.flatnonzero(test_fold != fold)
            candidate, select_info = select_pooled_task_candidate(combined, rep, train_idx,
                                                                   groups=groups)
            model = estimator(rep, *candidate)
            scores = score_estimator(model, matrix_for(combined, rep, train_idx), y[train_idx],
                                     matrix_for(combined, rep, test_idx),
                                     balanced_cell_weights(combined, train_idx))
            selections.append({"outer_source_fold": fold, "held_human_sources":
                               [s for s in humans if source_fold[0, s] == fold],
                               "held_agent_sources": [s for s in agents
                                                      if source_fold[1, s] == fold],
                               "candidate": candidate, "selection": select_info})
            for i, score in zip(test_idx, scores):
                row = combined[i]
                predictions.append({"method": rep, "dataset": "AIT", "panel": "source_holdout",
                                    "fold": fold, "trace_id": row["id"], "task": row["task"],
                                    "y": int(row["y"]), "score": float(score)})
        results[rep] = {"metrics": summarize_predictions(predictions),
                        "predictions": predictions, "model_selection": selections,
                        "source_group_counts": {"human": len(humans), "agent": len(agents),
                                                "outer_folds": 3}}
        print(f"AIT source_holdout {rep}: BA="
              f"{results[rep]['metrics']['task_macro_balanced_accuracy']*100:.2f}% "
              f"(n={results[rep]['metrics']['n']})", flush=True)
    return results


def load_torch():
    import torch
    from torch import nn
    return torch, nn


def action_tensor(rows, torch):
    categories = tuple(sorted(set(ATOM_GROUP.values())))
    index = {"<PAD>": 0, "<UNK>": 1, **{name: i + 2 for i, name in enumerate(categories)}}
    values = np.zeros((len(rows), MAX_EVENTS), dtype=np.int64)
    for i, row in enumerate(rows):
        for j, action in enumerate(row["actions"][:MAX_EVENTS]):
            values[i, j] = index.get(action, 1)
    return torch.as_tensor(values, dtype=torch.long), index


def make_sequence_model(nn, kind, vocabulary_size, torch):
    class BiGRU(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(vocabulary_size, 16, padding_idx=0)
            self.encoder = nn.GRU(16, 16, num_layers=1, batch_first=True,
                                  bidirectional=True, dropout=0.0)
            self.head = nn.Sequential(nn.Linear(32, 24), nn.ReLU(), nn.Dropout(.2), nn.Linear(24, 1))

        def forward(self, tokens):
            mask = tokens.ne(0)
            hidden, _ = self.encoder(self.embedding(tokens))
            pooled = (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
            return self.head(pooled).squeeze(-1)

    class SmallTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(vocabulary_size, 32, padding_idx=0)
            self.position = nn.Embedding(MAX_EVENTS, 32)
            layer = nn.TransformerEncoderLayer(d_model=32, nhead=4, dim_feedforward=64,
                                               dropout=.2, batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
            self.head = nn.Sequential(nn.Linear(32, 24), nn.ReLU(), nn.Dropout(.2), nn.Linear(24, 1))

        def forward(self, tokens):
            mask = tokens.ne(0)
            pos = torch.arange(tokens.shape[1], device=tokens.device).unsqueeze(0)
            x = self.embedding(tokens) + self.position(pos)
            hidden = self.encoder(x, src_key_padding_mask=~mask)
            pooled = (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
            return self.head(pooled).squeeze(-1)

    if kind == "bigru":
        return BiGRU()
    if kind == "transformer":
        return SmallTransformer()
    raise ValueError(kind)


def neural_predict(rows, dataset, panel, kind, *, seeds=NN_SEEDS, max_epochs=40, patience=6):
    torch, nn = load_torch()
    if panel == "source_holdout" and dataset == "AIT":
        subset = [r for r in rows if r["dataset"] in ("CTH", "AIT")]
        ait_indices = [i for i, r in enumerate(subset) if r["dataset"] == "AIT"]
    elif panel == "task_holdout" and dataset == "BOTH":
        subset = list(rows)
    else:
        subset = [r for r in rows if r["dataset"] == dataset]
    y_np = np.asarray([r["y"] for r in subset], dtype=np.float32)
    keys = group_keys(subset, panel)
    if panel == "source_holdout" and dataset == "AIT":
        ait = [subset[i] for i in ait_indices]
        humans = sorted({r["source"] for r in ait if r["y"] == 0})
        agents = sorted({r["source"] for r in ait if r["y"] == 1})
        source_fold = {(0, source): i % 3 for i, source in enumerate(humans)}
        source_fold.update({(1, source): i % 3 for i, source in enumerate(agents)})
        outer = np.full(len(subset), -1, dtype=int)
        for i in ait_indices:
            outer[i] = source_fold[subset[i]["y"], subset[i]["source"]]
        outer_folds = 3
    elif panel == "task_holdout" and dataset == "BOTH":
        outer = task_fold_assignment(subset, N_OUTER)
        outer_folds = N_OUTER
    else:
        outer = fold_assignment(keys, N_OUTER)
        outer_folds = N_OUTER
    tokens_cpu, vocab = action_tensor(subset, torch)
    use_mps = bool(torch.backends.mps.is_available())
    device = torch.device("mps" if use_mps else "cpu")
    predictions = []
    fit_details = []
    for fold in range(outer_folds):
        if panel == "source_holdout" and dataset == "AIT":
            test_idx = np.flatnonzero((outer == fold) &
                                      np.asarray([r["dataset"] == "AIT" for r in subset]))
            train_idx = np.flatnonzero(outer != fold)
        else:
            train_idx = np.flatnonzero(outer != fold)
            test_idx = np.flatnonzero(outer == fold)
        if not len(test_idx) or len(np.unique(y_np[train_idx])) != 2:
            continue
        train_keys = [keys[i] for i in train_idx]
        assignments = fold_assignment(train_keys, 3)
        val_local_fold = next((k for k in range(3)
                               if len(np.unique(y_np[train_idx[assignments == k]])) == 2
                               and len(np.unique(y_np[train_idx[assignments != k]])) == 2), None)
        if val_local_fold is None:
            val_local_fold = 0
        val_idx = train_idx[assignments == val_local_fold]
        fit_idx = train_idx[assignments != val_local_fold]
        if not len(val_idx) or not len(fit_idx):
            raise RuntimeError("Could not form an inner task validation split")
        seed_scores = []
        seed_epochs = []
        for seed in seeds:
            torch.manual_seed(seed + fold)
            np.random.seed(seed + fold)
            model = make_sequence_model(nn, kind, len(vocab), torch).to(device)
            x = tokens_cpu.to(device)
            y = torch.as_tensor(y_np, dtype=torch.float32, device=device)
            fit_t = torch.as_tensor(fit_idx, dtype=torch.long, device=device)
            val_t = torch.as_tensor(val_idx, dtype=torch.long, device=device)
            test_t = torch.as_tensor(test_idx, dtype=torch.long, device=device)
            cell_counts = collections.Counter((subset[i]["dataset"], int(y_np[i]))
                                              for i in fit_idx)
            raw_weight = {cell: len(fit_idx) / (len(cell_counts) * count)
                          for cell, count in cell_counts.items()}
            fit_sample_weight = torch.zeros(len(subset), dtype=torch.float32,
                                            device=device)
            for i in fit_idx:
                cell = (subset[i]["dataset"], int(y_np[i]))
                fit_sample_weight[int(i)] = raw_weight[cell]
            criterion = nn.BCEWithLogitsLoss(reduction="none")
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.001)
            rng = np.random.default_rng(seed + fold)
            best_ba, best_epoch, stale = -1., 0, 0
            for epoch in range(1, max_epochs + 1):
                model.train()
                order = rng.permutation(fit_idx)
                for start in range(0, len(order), 16):
                    batch = torch.as_tensor(order[start:start + 16], dtype=torch.long, device=device)
                    optimizer.zero_grad(set_to_none=True)
                    loss = (criterion(model(x[batch]), y[batch]) *
                            fit_sample_weight[batch]).mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                model.eval()
                with torch.no_grad():
                    val_scores = torch.sigmoid(model(x[val_t])).detach().cpu().numpy()
                _, val_ba = pooled_task_macro_ba(subset, val_idx, val_scores)
                if val_ba > best_ba + 1e-9:
                    best_ba, best_epoch, stale = float(val_ba), epoch, 0
                else:
                    stale += 1
                    if stale >= patience:
                        break
            if best_epoch == 0:
                raise RuntimeError(f"No valid checkpoint for {kind}, fold {fold}, seed {seed}")

            # Select the epoch on the grouped inner validation split, then
            # refit on the full outer training fold before scoring the test fold.
            refit_counts = collections.Counter((subset[i]["dataset"], int(y_np[i]))
                                               for i in train_idx)
            refit_weights = {cell: len(train_idx) / (len(refit_counts) * count)
                             for cell, count in refit_counts.items()}
            refit_sample_weight = torch.zeros(len(subset), dtype=torch.float32,
                                              device=device)
            for i in train_idx:
                refit_sample_weight[int(i)] = refit_weights[
                    (subset[int(i)]["dataset"], int(y_np[int(i)]))]
            torch.manual_seed(seed + fold)
            model = make_sequence_model(nn, kind, len(vocab), torch).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.002,
                                          weight_decay=0.001)
            refit_rng = np.random.default_rng(seed + fold + 10000)
            for _ in range(best_epoch):
                model.train()
                order = refit_rng.permutation(train_idx)
                for start in range(0, len(order), 16):
                    batch = torch.as_tensor(order[start:start + 16], dtype=torch.long,
                                            device=device)
                    optimizer.zero_grad(set_to_none=True)
                    loss = (criterion(model(x[batch]), y[batch]) *
                            refit_sample_weight[batch]).mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
            model.eval()
            with torch.no_grad():
                test_score = torch.sigmoid(model(x[test_t])).detach().cpu().numpy()
            seed_scores.append(test_score)
            seed_epochs.append(best_epoch)
        mean_scores = np.mean(np.stack(seed_scores), axis=0)
        for i, value in zip(test_idx, mean_scores):
            row = subset[i]
            predictions.append({"method": kind, "dataset": row["dataset"], "panel": panel,
                                "fold": fold, "trace_id": row["id"], "task": row["task"],
                                "y": int(row["y"]), "score": float(value)})
        fit_details.append({"fold": fold, "inner_validation_groups": len(set(keys[i] for i in val_idx)),
                            "selection_fit_samples": len(fit_idx),
                            "selection_validation_samples": len(val_idx),
                            "refit_samples": len(train_idx),
                            "seed_epochs": seed_epochs, "mean_validation_ba": best_ba,
                            "seeds": list(seeds)})
        print(f"{dataset} {panel} {kind} fold {fold}: early-stop epochs {seed_epochs}", flush=True)
    by_dataset = {}
    for ds in ("CTH", "AIT"):
        subset_predictions = [p for p in predictions if p["dataset"] == ds]
        if subset_predictions:
            by_dataset[ds] = summarize_predictions(subset_predictions)
    return {"metrics": summarize_predictions(predictions), "by_dataset": by_dataset,
            "predictions": predictions, "training": fit_details,
            "device": str(device), "action_vocab": vocab}


def codebert_embeddings(rows):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer
    started = time.time()
    local = snapshot_download(MODEL_ID, revision=MODEL_REVISION)
    tokenizer = AutoTokenizer.from_pretrained(local)
    model = AutoModel.from_pretrained(local)
    model.eval()
    use_mps = bool(torch.backends.mps.is_available())
    device = torch.device("mps" if use_mps else "cpu")
    model.to(device)
    docs = [row["text"] for row in rows]
    token_counts = [len(tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"])
                    for text in docs]
    embeddings = []
    batch_size = 8
    try:
        with torch.inference_mode():
            for start in range(0, len(docs), batch_size):
                batch = tokenizer(docs[start:start + batch_size], max_length=MAX_TOKENS,
                                  truncation=True, padding=True, return_tensors="pt")
                batch = {k: v.to(device) for k, v in batch.items()}
                hidden = model(**batch).last_hidden_state
                mask = batch["attention_mask"].bool().clone()
                for i in range(mask.shape[0]):
                    length = int(mask[i].sum().item())
                    if length:
                        mask[i, 0] = False
                        mask[i, length - 1] = False
                weight = mask.unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * weight).sum(1) / weight.sum(1).clamp_min(1)
                embeddings.extend(pooled.detach().cpu().numpy())
    except Exception:
        if device.type != "mps":
            raise
        # Keep the frozen model and exact inputs, retry inference on CPU.
        device = torch.device("cpu")
        model.to(device)
        embeddings = []
        with torch.inference_mode():
            for start in range(0, len(docs), batch_size):
                batch = tokenizer(docs[start:start + batch_size], max_length=MAX_TOKENS,
                                  truncation=True, padding=True, return_tensors="pt")
                hidden = model(**batch).last_hidden_state
                mask = batch["attention_mask"].bool().clone()
                for i in range(mask.shape[0]):
                    length = int(mask[i].sum().item())
                    if length:
                        mask[i, 0] = False
                        mask[i, length - 1] = False
                weight = mask.unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * weight).sum(1) / weight.sum(1).clamp_min(1)
                embeddings.extend(pooled.detach().cpu().numpy())
    values = np.asarray(embeddings, dtype=np.float32)
    if values.shape != (len(rows), int(model.config.hidden_size)):
        raise ValueError(f"Unexpected CodeBERT embedding matrix shape: {values.shape}")
    for row, embedding in zip(rows, values):
        row["codebert"] = embedding
    return {"model_id": MODEL_ID, "revision": MODEL_REVISION,
            "hidden_size": int(model.config.hidden_size),
            "max_position_embeddings": int(model.config.max_position_embeddings),
            "max_tokens": MAX_TOKENS, "device": str(device),
            "n_records": len(rows), "truncated_records": int(sum(n > MAX_TOKENS for n in token_counts)),
            "truncation_rate": float(np.mean(np.asarray(token_counts) > MAX_TOKENS)),
            "token_count_p50": float(np.median(token_counts)),
            "token_count_p95": float(np.quantile(token_counts, .95)),
            "elapsed_seconds": time.time() - started,
            "pooling": "mean of final hidden states excluding first and final non-padding tokens"}


def save_predictions(path, results):
    fields = ("method", "dataset", "panel", "fold", "trace_id", "task", "y", "score", "prediction")
    with gzip.open(path, "wt", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for result in results:
            for row in result["predictions"]:
                writer.writerow({**row, "prediction": int(row["score"] >= .5)})


def run_transfer(rows, *, use_codebert):
    output = {}
    for source, target in (("CTH", "AIT"), ("AIT", "CTH")):
        source_rows = [r for r in rows if r["dataset"] == source]
        target_rows = [r for r in rows if r["dataset"] == target]
        combined = source_rows + target_rows
        source_count = len(source_rows)
        selection_panel = "source_holdout" if source == "AIT" else "task_holdout"
        source_groups = group_keys(source_rows, selection_panel)
        train_idx = np.arange(source_count)
        test_idx = np.arange(source_count, len(combined))
        methods = ["common_bs_profile", "command_tfidf"] + (["codebert_pca16"] if use_codebert else [])
        output[source + "_to_" + target] = {}
        for rep in methods:
            candidate, selection = select_pooled_task_candidate(source_rows, rep, train_idx,
                                                                 groups=source_groups)
            model = estimator(rep, *candidate)
            score = score_estimator(model, matrix_for(combined, rep, train_idx),
                                    np.asarray([r["y"] for r in source_rows]),
                                    matrix_for(combined, rep, test_idx),
                                    balanced_cell_weights(source_rows, train_idx))
            preds = [{"method": rep, "dataset": target, "panel": "cross_dataset_transfer",
                      "fold": -1, "trace_id": row["id"], "task": row["task"],
                      "y": int(row["y"]), "score": float(value)}
                     for row, value in zip(target_rows, score)]
            output[source + "_to_" + target][rep] = {
                "metrics": summarize_predictions(preds), "predictions": preds,
                "source_model_selection": selection, "selected_candidate": candidate}
            print(f"transfer {source}->{target} {rep}: BA="
                  f"{output[source + '_to_' + target][rep]['metrics']['task_macro_balanced_accuracy']*100:.2f}%",
                  flush=True)
    return output


def main():
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    rows, audit = load_source_rows()
    write_json(OUT / "input_audit.json", audit)
    results = {"provenance": {"seed": SEED, "neural_seeds": NN_SEEDS,
                              "outer_task_or_source_folds": N_OUTER,
                              "max_events": MAX_EVENTS,
                              "features": ["selected common B/S scalars",
                                           "fixed command-presence profile", "command-name sequence"],
                              "neural_training": "training-only grouped inner folds select the epoch count; neural models are reinitialized and refit on the full outer training fold before test scoring",
                              "inputs": audit,
                              "codebert": None}, "datasets": {}}
    prediction_rows = []
    try:
        codebert_info = codebert_embeddings(rows)
        results["provenance"]["codebert"] = codebert_info
        (OUT / "environment.json").write_text(json.dumps({
            "python": sys.version,
            "torch": __import__("torch").__version__,
            "scikit_learn": __import__("sklearn").__version__,
            "numpy": np.__version__, "transformers": __import__("transformers").__version__,
            "codebert": codebert_info,
        }, indent=2, ensure_ascii=False) + "\n")
    except Exception as exc:
        results["provenance"]["codebert"] = {"status": "unavailable",
                                              "error": f"{type(exc).__name__}: {exc}"}
        print("CodeBERT unavailable:", results["provenance"]["codebert"]["error"], flush=True)

    for dataset in ("CTH", "AIT"):
        results["datasets"][dataset] = {"task_holdout": {}}
    task_reps = ["common_bs_profile", "command_tfidf"]
    if results["provenance"]["codebert"].get("status") != "unavailable":
        task_reps.append("codebert_pca16")
    task_results = fit_pooled_task_panels(rows, task_reps)
    for dataset, methods in task_results.items():
        for rep, value in methods.items():
            prediction_rows.append({"predictions": value["predictions"]})
            results["datasets"][dataset]["task_holdout"][rep] = {
                "metrics": value["metrics"], "model_selection": value["model_selection"]}
    write_json(OUT / "recognition_results.partial.json", results)
    for kind in ("bigru", "transformer"):
        deep = neural_predict(rows, "BOTH", "task_holdout", kind)
        prediction_rows.append({"predictions": deep["predictions"]})
        for dataset in ("CTH", "AIT"):
            results["datasets"][dataset]["task_holdout"][kind] = {
                "metrics": deep["by_dataset"][dataset], "training": deep["training"],
                "device": deep["device"], "action_vocab": deep["action_vocab"]}
        write_json(OUT / "recognition_results.partial.json", results)
    source_reps = ["common_bs_profile", "command_tfidf"]
    if results["provenance"]["codebert"].get("status") != "unavailable":
        source_reps.append("codebert_pca16")
    ait_source = fit_ait_source_panel(rows, source_reps)
    results["datasets"]["AIT"]["source_holdout"] = {}
    for rep, value in ait_source.items():
        prediction_rows.append({"predictions": value["predictions"]})
        results["datasets"]["AIT"]["source_holdout"][rep] = {
            "metrics": value["metrics"], "model_selection": value["model_selection"],
            "source_group_counts": value["source_group_counts"]}
    for kind in ("bigru", "transformer"):
        deep = neural_predict(rows, "AIT", "source_holdout", kind)
        prediction_rows.append({"predictions": deep["predictions"]})
        results["datasets"]["AIT"]["source_holdout"][kind] = {
            "metrics": deep["metrics"], "training": deep["training"],
            "device": deep["device"], "action_vocab": deep["action_vocab"]}
    write_json(OUT / "recognition_results.partial.json", results)
    transfer = run_transfer(rows, use_codebert=results["provenance"]["codebert"].get("status") != "unavailable")
    results["transfer"] = {}
    for direction, methods in transfer.items():
        results["transfer"][direction] = {}
        for rep, value in methods.items():
            prediction_rows.append({"predictions": value["predictions"]})
            results["transfer"][direction][rep] = {
                "metrics": value["metrics"], "source_model_selection": value["source_model_selection"],
                "selected_candidate": value["selected_candidate"]}
    results["provenance"]["elapsed_seconds"] = time.time() - started
    save_predictions(OUT / "oof_predictions.csv.gz", prediction_rows)
    write_json(OUT / "recognition_results.json", results)
    (OUT / "recognition_results.partial.json").unlink(missing_ok=True)
    print(f"Recognition exploration completed in {time.time()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
