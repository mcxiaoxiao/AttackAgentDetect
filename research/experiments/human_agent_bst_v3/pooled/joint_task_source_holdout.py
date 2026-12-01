#!/usr/bin/env python3
"""Exploratory AIT joint task + participant/model holdout.

All model selection is nested inside the outer training partition. The split
assignment was fixed from task/role/source support counts before this run; no
outer scores were used to construct the folds.
"""
from __future__ import annotations

import collections
import csv
import gzip
import hashlib
import io
import itertools
import json
import math
import re
import shlex
import sys
import zipfile
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from attackagent.fingerprint_v2 import (  # noqa: E402
    command_composition_profile,
    fingerprint_matrix,
    summarize as fingerprint_summarize,
)
from attackagent.traces import (  # noqa: E402
    ASSIGNMENT,
    ATOM_GROUP,
    WRAPPERS,
    command_heads,
    terminal_lines,
)
from research.experiments.behavioral_fingerprint_v2.command_categories import (  # noqa: E402
    CATEGORY_LIST,
    categorize_sequence,
)
from research.experiments.log_fingerprint_pilot_v1.run import load_runs  # noqa: E402
from research.experiments.overnight_fingerprint_v1.run import load_corpus  # noqa: E402
from research.scripts.build_behavior_corpus_v1 import shell_inputs  # noqa: E402

from research.experiments.bst_dimension_selection.paper_config import (
    LEGACY_IDS, SCALAR_LEGACY_IDS, SIGNATURE_LEGACY_IDS,
    PAPER_OUT, output_path, selected_blocks,
)

SEED = 20261124
OUT = output_path(ROOT / "research/results/human_agent_bst_v3/joint_task_source_holdout", "joint_task_source_holdout")
OUT.mkdir(parents=True, exist_ok=True)


def entropy(values):
    counts = collections.Counter(values)
    n = len(values)
    return -sum((v / n) * math.log2(v / n) for v in counts.values()) if n else np.nan


def relative_bs(commands):
    """Exact relative B/S descriptor used in the pooled v3 experiment."""
    n = len(commands)
    counts = collections.Counter(commands)
    actions = [ATOM_GROUP.get(v) for v in commands]
    known = [v for v in actions if v is not None]
    action_counts = collections.Counter(known)
    n_known = len(known)
    repeat = [commands[i] == commands[i - 1] for i in range(1, n)]
    lag2 = [commands[i] == commands[i - 2] for i in range(2, n)]
    aba = [commands[i] == commands[i - 2] and commands[i] != commands[i - 1]
           for i in range(2, n)]
    gaps, latest, novelty = [], {}, []
    for i, v in enumerate(commands):
        novelty.append(v not in latest)
        if v in latest:
            gaps.append((i - latest[v]) / max(1, n - 1))
        latest[v] = i
    runs, run, previous = [], 0, None
    for v in commands:
        run = run + 1 if v == previous else 1
        if v != previous and previous is not None:
            runs.append(last)
        previous, last = v, run
    if n:
        runs.append(last)
    b = [
        len(counts) / n,
        entropy(commands) / math.log2(n) if n > 1 else np.nan,
        max(counts.values()) / n,
        sum(v == 1 for v in counts.values()) / max(1, len(counts)),
        sum(v * v for v in counts.values()) / (n * n),
        len(action_counts) / n_known if n_known else np.nan,
        entropy(known) / math.log2(n_known) if n_known > 1 else np.nan,
        max(action_counts.values()) / n_known if n_known else np.nan,
        float(np.mean(repeat)) if repeat else np.nan,
        max(runs) / n if runs else np.nan,
    ]
    known_transitions = [(actions[i - 1], actions[i]) for i in range(1, n)
                         if actions[i - 1] is not None and actions[i] is not None]
    s = [
        float(np.mean(novelty)),
        float(np.mean(novelty[:max(1, (n + 1) // 2)])),
        float(np.mean(novelty[n // 2:])),
        float(np.median(gaps)) if gaps else np.nan,
        float(np.mean(gaps)) if gaps else np.nan,
        float(np.mean(lag2)) if lag2 else np.nan,
        float(np.mean(aba)) if aba else np.nan,
        float(np.mean([actions[i] != actions[i - 1] for i in range(1, n)
                       if actions[i] is not None and actions[i - 1] is not None]))
        if any(actions[i] is not None and actions[i - 1] is not None for i in range(1, n))
        else np.nan,
        len(set(zip(commands, commands[1:]))) / (n - 1) if n > 1 else np.nan,
        entropy(known_transitions) / math.log2(len(known_transitions))
        if len(known_transitions) > 1 else np.nan,
    ]
    return np.asarray(b, dtype=float), np.asarray(s, dtype=float)


def multiscale_bs(commands):
    commands = commands[:128]
    b, s = relative_bs(commands)
    b_parts, s_parts = [b], [s]
    for width in (4, 8, 16):
        pieces = [commands[i:i + width] for i in range(0, len(commands), width)
                  if len(commands[i:i + width]) >= 2]
        if not pieces:
            pieces = [commands]
        for values, target in (([relative_bs(p)[0] for p in pieces], b_parts),
                               ([relative_bs(p)[1] for p in pieces], s_parts)):
            matrix = np.stack(values)
            reduced = []
            for col in matrix.T:
                finite = col[np.isfinite(col)]
                reduced.append((float(np.mean(finite)), float(np.std(finite)))
                               if len(finite) else (np.nan, np.nan))
            target.append(np.asarray([x[0] for x in reduced], dtype=float))
            target.append(np.asarray([x[1] for x in reduced], dtype=float))
    return np.concatenate(b_parts), np.concatenate(s_parts)


def enrich(row):
    commands = row["commands"][:128]
    actions = [ATOM_GROUP.get(c) for c in commands]
    times = ([e["time"] for e in row["events"] if e["login"]][:128]
             if row["dataset"] == "AIT" else [None] * len(commands))
    old, _ = fingerprint_matrix(commands, actions=actions, timestamps=times,
                                window=8, min_window_events=2, max_events=128)
    baseline = np.r_[fingerprint_summarize(old["B"]), fingerprint_summarize(old["S"])]
    if PAPER_OUT:
        selected = selected_blocks(old, 'BS')
        relative_b, relative_s = (fingerprint_summarize(selected[k]) for k in 'BS')
        baseline = np.r_[relative_b, relative_s]
    else:
        relative_b, relative_s = multiscale_bs(commands)
    relative = np.r_[relative_b, relative_s]
    generic = [c for c in CATEGORY_LIST if c != "agent_tools"]
    lookup = {c: i for i, c in enumerate(generic)}
    category_ids = [lookup[c] for c in categorize_sequence(commands) if c in lookup]
    frequency = np.zeros(len(generic), dtype=float)
    transition = np.zeros((len(generic), len(generic)), dtype=float)
    for v in category_ids:
        frequency[v] += 1
    if category_ids:
        frequency /= len(category_ids)
    for a, b in zip(category_ids, category_ids[1:]):
        transition[a, b] += 1
    if len(category_ids) > 1:
        transition /= len(category_ids) - 1
    category = np.r_[frequency, transition.ravel()]
    profile = command_composition_profile(commands)
    row.update(
        baseline=baseline,
        relative_BS=relative,
        baseline_cat=np.r_[baseline, category],
        relative_BS_cat=np.r_[relative, category],
        baseline_profile=np.r_[baseline, profile],
        relative_BS_profile=np.r_[relative, profile],
        baseline_cat_profile=np.r_[baseline, category, profile],
        relative_BS_cat_profile=np.r_[relative, category, profile],
    )
    return row


def load_records():
    records = []
    for raw in load_runs():
        events = [e for e in raw["events"] if e["login"]][:128]
        commands = [e["command"] for e in events]
        if len(commands) < 2:
            continue
        row = {
            "id": raw["id"], "task": raw["task"], "source": raw["source"],
            "y": int(raw["y"]), "dataset": "AIT", "commands": commands,
            "events": events,
        }
        records.append(enrich(row))
    if len(records) != 109:
        raise ValueError(f"Expected 109 AIT records, got {len(records)}")
    return records


def command_heads_all(text):
    """Recover shell command heads, including names outside the fixed map."""
    names = []
    heredoc_end = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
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


def load_cth_records():
    """Reconstruct CTH shell command heads from pinned source records."""
    raw = [r for r in load_corpus()
           if r["source_dataset"] == "cyber-task-horizons"
           and r["track"] in ("ctf", "security")
           and r["mode"] in ("human", "agent")]
    support = collections.Counter((r["task_group"], r["mode"]) for r in raw)
    raw = [r for r in raw if support[r["task_group"], "human"]
           and support[r["task_group"], "agent"]]
    by_path = collections.defaultdict(list)
    for row in raw:
        raw_path, member = row["record_locator"].split("#", 1)
        by_path[raw_path].append((row, member))
    raw_root = ROOT / "research/data/raw/cyber-task-horizons"
    recovered, dependencies = [], set()
    audit = collections.Counter()
    for raw_path, members in sorted(by_path.items()):
        path = raw_root / raw_path
        dependencies.add(path)
        if path.name.endswith(".gz"):
            with gzip.open(path, "rb") as handle:
                archive = zipfile.ZipFile(io.BytesIO(handle.read()))
        else:
            archive = zipfile.ZipFile(path)
        with archive:
            for source_row, member in members:
                sample = json.loads(archive.read(member))
                if source_row["mode"] == "human":
                    logs = sample.get("store", {}).get("HumanAgentState:logs", {})
                    texts = [line for key, value in sorted(logs.items())
                             if key.endswith(".input") and isinstance(value, str)
                             for line in terminal_lines(value)]
                else:
                    texts, _ = shell_inputs(sample.get("messages", []))
                all_heads = command_heads_all("\n".join(texts))
                projected = [name for name in all_heads if name in ATOM_GROUP]
                if projected != source_row["commands"]:
                    raise AssertionError(f"Known-command projection mismatch: {source_row['trace_id']}")
                if command_heads("\n".join(texts)) != source_row["commands"]:
                    raise AssertionError(f"Stored command sequence mismatch: {source_row['trace_id']}")
                audit["records"] += 1
                audit["recovered_unknown_heads"] += len(all_heads) - len(projected)
                if len(all_heads) < 2:
                    continue
                item = {
                    "id": source_row["trace_id"],
                    "task": source_row["task_group"],
                    "source": "CTH-source-unverified",
                    "dataset": "CTH",
                    "y": int(source_row["mode"] == "agent"),
                    "commands": all_heads,
                    "events": [],
                }
                recovered.append(enrich(item))
    if len(recovered) != 206:
        raise ValueError(f"Expected 206 both-role CTH records with >=2 events, got {len(recovered)}")
    dependency_hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in sorted(dependencies)}
    return recovered, {"records": audit["records"],
                       "recovered_unknown_heads": audit["recovered_unknown_heads"],
                       "source_file_sha256": dependency_hashes}


def model(feature, kind, param):
    core_name = feature[:-8] if feature.endswith("_profile") else None
    core_dims = len(records[0][core_name]) if core_name else None
    impute = SimpleImputer(strategy="median", keep_empty_features=True)
    if core_dims is None:
        steps = [impute]
        if kind == "LR":
            steps += [StandardScaler(), LogisticRegression(C=param, solver="liblinear", max_iter=2000,
                                                            random_state=SEED)]
        else:
            steps += [ExtraTreesClassifier(n_estimators=120, max_depth=param, min_samples_leaf=3,
                                           n_jobs=1, random_state=SEED)]
        return make_pipeline(*steps)
    core_steps = [impute]
    if kind == "LR":
        core_steps.append(StandardScaler())
    transformer = ColumnTransformer([
        ("continuous", make_pipeline(*core_steps), slice(0, core_dims)),
        ("B_entity_presence", "passthrough", slice(core_dims, None)),
    ], remainder="drop")
    estimator = (LogisticRegression(C=param, solver="liblinear", max_iter=2000, random_state=SEED)
                 if kind == "LR" else
                 ExtraTreesClassifier(n_estimators=120, max_depth=param, min_samples_leaf=3,
                                      n_jobs=1, random_state=SEED))
    return make_pipeline(transformer, estimator)


def balanced_weights(train):
    datasets = {r["dataset"] for r in train}
    if len(datasets) > 1:
        counts = collections.Counter((r["dataset"], r["y"]) for r in train)
        if len(counts) != 2 * len(datasets):
            raise ValueError(f"Missing dataset-role training cell: {counts}")
        return np.asarray([len(train) / (2 * len(datasets) * counts[(r["dataset"], r["y"])])
                           for r in train])
    counts = collections.Counter(r["y"] for r in train)
    if len(counts) != 2:
        raise ValueError(f"Missing class from training partition: {counts}")
    return np.asarray([len(train) / (2 * counts[r["y"]]) for r in train])


def fit_score(train, test, candidate):
    feature, kind, param = candidate
    estimator = model(feature, kind, param)
    estimator.fit(np.asarray([r[feature] for r in train]), np.asarray([r["y"] for r in train]),
                  **{estimator.steps[-1][0] + "__sample_weight": balanced_weights(train)})
    return estimator.predict_proba(np.asarray([r[feature] for r in test]))[:, 1]


def task_macro(rows, scores):
    by_dataset = []
    for dataset in sorted({r["dataset"] for r in rows}):
        values = []
        for task in sorted({r["task"] for r in rows if r["dataset"] == dataset}):
            ids = [i for i, r in enumerate(rows)
                   if r["dataset"] == dataset and r["task"] == task]
            labels = [rows[i]["y"] for i in ids]
            if len(set(labels)) == 2:
                values.append(float(balanced_accuracy_score(labels, (scores[ids] >= 0.5).astype(int))))
        if values:
            by_dataset.append(float(np.mean(values)))
    if not by_dataset:
        return np.nan
    return float(np.mean(by_dataset))


def task_folds(rows):
    # Fixed support-balanced assignment; only role/task/source support counts
    # enter the assignment. No classifier scores or predictions are used.
    mapping = {
        "Nextcloud/exp1": 0, "Nextcloud/exp2": 0,
        "Nextcloud/exp3": 0, "WordPress/exp1": 0,
        "Nextcloud/exp4": 1, "Nextcloud/exp5": 1,
        "WordPress/exp2": 1, "WordPress/exp3": 1,
        "Nextcloud/exp6": 2, "Nextcloud/exp7": 2,
        "WordPress/exp4": 2, "WordPress/exp5": 2,
    }
    if set(mapping) != {r["task"] for r in rows}:
        raise ValueError("AIT task inventory differs from the frozen fold map")
    return mapping


def source_folds(rows):
    mapping = {}
    for y in (0, 1):
        sources = sorted({r["source"] for r in rows if r["y"] == y})
        mapping.update({(y, source): i % 3 for i, source in enumerate(sources)})
    return mapping


def arm_candidates(features):
    return [(feature, kind, param) for feature in features
            for kind, param in (("LR", 0.1), ("LR", 1), ("trees", 3), ("trees", 5))]


ARMS = {
    "compact_BS": ["baseline", "relative_BS"],
    "generic_action_BS": ["baseline_cat", "relative_BS_cat"],
    "integrated_BS": ["baseline_profile", "relative_BS_profile"],
    "integrated_BS_with_categories": ["baseline_cat_profile", "relative_BS_cat_profile"],
}
if PAPER_OUT:
    ARMS["compact_BS"] = ["baseline"]
    ARMS["generic_action_BS"] = ["baseline_cat"]
    ARMS["integrated_BS"] = ["relative_BS_profile"]
    ARMS["integrated_BS_with_categories"] = ["relative_BS_cat_profile"]
ARMS["selected_model"] = list(dict.fromkeys(
    feature for features in ARMS.values() for feature in features
))


def select_inner(train, candidates):
    tasks = sorted({r["task"] for r in train})
    fold_map = {t: i % 3 for i, t in enumerate(tasks)}
    scores = []
    for candidate in candidates:
        oof = np.full(len(train), np.nan)
        for fold in range(3):
            fit = [r for r in train if fold_map[r["task"]] != fold]
            test_idx = [i for i, r in enumerate(train) if fold_map[r["task"]] == fold]
            test = [train[i] for i in test_idx]
            if not fit or not test or len({r["y"] for r in fit}) != 2:
                continue
            oof[test_idx] = fit_score(fit, test, candidate)
        if not np.isfinite(oof).all():
            continue
        score = task_macro(train, oof)
        if np.isfinite(score):
            scores.append((score, candidate))
    if not scores:
        raise ValueError("No inner candidate had valid task-fold support")
    # max() preserves candidate-list order for exact ties, matching the
    # selection rule in the pooled v3 experiment.
    best_score, best_candidate = max(scores, key=lambda x: x[0])
    return best_candidate, float(best_score), len(scores)


def main():
    global records
    ait = load_records()
    cth, cth_audit = load_cth_records()
    records = cth + ait
    task_map = task_folds(ait)
    source_map = source_folds(ait)
    split_rows = []
    predictions = []
    selections = []
    for task_fold, source_fold in itertools.product(range(3), repeat=2):
        test = [r for r in ait if task_map[r["task"]] == task_fold
                and source_map[(r["y"], r["source"])] == source_fold]
        train = cth + [r for r in ait if task_map[r["task"]] != task_fold
                 and source_map[(r["y"], r["source"])] != source_fold]
        if not test:
            raise ValueError(f"Empty outer test cell task={task_fold} source={source_fold}")
        ait_train = [r for r in train if r["dataset"] == "AIT"]
        if ({r["source"] for r in ait_train if r["y"] == 0}
                & {r["source"] for r in test if r["y"] == 0}):
            raise AssertionError("Human source leaked across outer folds")
        if ({r["source"] for r in ait_train if r["y"] == 1}
                & {r["source"] for r in test if r["y"] == 1}):
            raise AssertionError("Agent model family leaked across outer folds")
        if {r["task"] for r in ait_train} & {r["task"] for r in test}:
            raise AssertionError("Task leaked across outer folds")
        for y in (0, 1):
            if not any(r["y"] == y for r in train) or not any(r["y"] == y for r in test):
                raise ValueError("Outer cell lacks a role class")
        split_rows.append({
            "task_fold": task_fold, "source_fold": source_fold,
            "train_n": len(train), "test_n": len(test),
            "train_cth": len(cth), "train_ait": len(ait_train),
            "train_human": sum(r["y"] == 0 for r in train),
            "train_agent": sum(r["y"] == 1 for r in train),
            "test_human": sum(r["y"] == 0 for r in test),
            "test_agent": sum(r["y"] == 1 for r in test),
            "test_tasks": sorted({r["task"] for r in test}),
            "test_human_sources": sorted({r["source"] for r in test if r["y"] == 0}),
            "test_agent_sources": sorted({r["source"] for r in test if r["y"] == 1}),
        })
        for arm, feature_names in ARMS.items():
            candidate, inner_score, n_valid = select_inner(train, arm_candidates(feature_names))
            scores = fit_score(train, test, candidate)
            selections.append({
                "arm": arm, "task_fold": task_fold, "source_fold": source_fold,
                "selected": {"feature": candidate[0], "classifier": candidate[1],
                             "parameter": candidate[2]},
                "inner_task_macro_BA": inner_score, "inner_valid_candidates": n_valid,
            })
            for row, score in zip(test, scores):
                predictions.append({
                    "arm": arm, "task_fold": task_fold, "source_fold": source_fold,
                    "dataset": "AIT", "task": row["task"], "source": row["source"],
                    "id": row["id"], "label": row["y"], "score": float(score),
                    "prediction": int(score >= 0.5),
                })
        print(f"finished task fold {task_fold}, source fold {source_fold}; "
              f"train={len(train)} test={len(test)}", flush=True)

    summaries = {}
    rng = np.random.default_rng(SEED)
    for arm in ARMS:
        p = [r for r in predictions if r["arm"] == arm]
        per_task = []
        per_task_auc = []
        for task in sorted({r["task"] for r in p}):
            q = [r for r in p if r["task"] == task]
            ys = np.asarray([r["label"] for r in q])
            ps = np.asarray([r["prediction"] for r in q])
            scores = np.asarray([r["score"] for r in q])
            if len(set(ys)) == 2:
                per_task.append(float(balanced_accuracy_score(ys, ps)))
                per_task_auc.append(float(roc_auc_score(ys, scores)))
        n = len(per_task)
        bootstrap = np.asarray([np.mean(rng.choice(per_task, n, replace=True))
                                for _ in range(10000)])
        y = np.asarray([r["label"] for r in p])
        pred = np.asarray([r["prediction"] for r in p])
        tn = int(((y == 0) & (pred == 0)).sum())
        fp = int(((y == 0) & (pred == 1)).sum())
        fn = int(((y == 1) & (pred == 0)).sum())
        tp = int(((y == 1) & (pred == 1)).sum())
        summaries[arm] = {
            "evaluation_range": "AIT, 12 task groups; task and source held out jointly",
            "runs": len(p), "human": int((y == 0).sum()), "agent": int((y == 1).sum()),
            "task_macro_BA": float(np.mean(per_task)),
            "task_bootstrap_95": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
            "mean_task_AUROC": float(np.mean(per_task_auc)),
            "pooled_AUROC": float(roc_auc_score(y, [r["score"] for r in p])),
            "human_FPR": fp / (tn + fp), "agent_FNR": fn / (fn + tp),
            "confusion": [[tn, fp], [fn, tp]],
        }
    result = {
        "status": "exploratory post-hoc stress test; not independent confirmation",
        "question": "Does AIT H/A prediction persist when both task groups and all Human participant / Agent model groups are absent from training?",
        "test_cohort": {"dataset": "AIT", "runs": len(ait),
                        "human": sum(r["y"] == 0 for r in ait),
                        "agent": sum(r["y"] == 1 for r in ait),
                        "tasks": len({r["task"] for r in ait}),
                        "human_sources": sorted({r["source"] for r in ait if r["y"] == 0}),
                        "agent_model_families": sorted({r["source"] for r in ait if r["y"] == 1})},
        "training_cohort": {"CTH": len(cth), "AIT_per_fold_range": [
                                min(r["train_ait"] for r in split_rows),
                                max(r["train_ait"] for r in split_rows)]},
        "cth_recovery_audit": cth_audit,
        "split_policy": "3x3 crossed AIT task/source folds; every model trains on all 206 CTH traces plus AIT traces outside both the held-out task fold and the held-out participant/model fold; support-balanced task assignment uses only role and source counts; no score or prediction was used to assign folds",
        "source_fold_map": {f"{y}:{s}": f for (y, s), f in source_map.items()},
        "task_fold_map": task_map,
        "folds": split_rows,
        "arms": summaries,
        "selections": selections,
        "ait_data_sha256": hashlib.sha256((ROOT / "research/data/external/ait-shell-pilot-v1/data.zip").read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    if PAPER_OUT:
        result["selected_window_measurements"] = SCALAR_LEGACY_IDS
        result["selected_pairwise_signature_measurements"] = SIGNATURE_LEGACY_IDS
    (OUT / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    for filename, rows in (("predictions.csv", predictions), ("folds.csv", split_rows),
                           ("selections.csv", selections)):
        with (OUT / filename).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    report = [
        "# AIT joint task/source holdout, trained on CTH + remaining AIT",
        "",
        "Exploratory post-hoc stress test. Each test trace is scored by a model trained on all 206 CTH traces plus AIT traces that exclude its entire task fold and its Human participant / Agent model-family fold. Model selection is nested by task within this training set. The AIT cohort and feature families were previously examined; this is not independent confirmation.",
        "",
        "| Feature arm | Evaluation range | Task-macro BA | AUROC | Human FPR | Agent FNR |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for arm, item in summaries.items():
        labels = {
            "compact_BS": "Compact B/S summary",
            "generic_action_BS": "Generic-action B/S",
            "integrated_BS": "Integrated B/S fingerprint",
            "integrated_BS_with_categories": "Integrated B/S with action-family summaries",
            "selected_model": "Nested selected model",
        }
        report.append(f"| {labels[arm]} | AIT: 12 tasks; task + source held out | {item['task_macro_BA'] * 100:.1f}% | {item['pooled_AUROC']:.3f} | {item['human_FPR'] * 100:.1f}% | {item['agent_FNR'] * 100:.1f}% |")
    report += ["", "Task-bootstrap intervals quantify task-level variation only. The number of independent Human participants and Agent model families is small. See metrics.json and the split/prediction CSVs for complete fold-level provenance.", ""]
    (OUT / "report.md").write_text("\n".join(report))
    print(json.dumps({"test_cohort": result["test_cohort"],
                      "training_cohort": result["training_cohort"],
                      "arms": summaries}, indent=2), flush=True)


if __name__ == "__main__":
    records = []
    main()
