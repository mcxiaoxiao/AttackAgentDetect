#!/usr/bin/env python3
"""Nested multi-scale B/S(/T) shape readout; see multiscale_shape_protocol.md."""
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
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from attackagent.fingerprint_v2 import command_composition_profile, fingerprint_matrix, summarize
from attackagent.traces import ATOM_GROUP, ASSIGNMENT, WRAPPERS, command_heads, terminal_lines
from research.experiments.behavioral_fingerprint_v2.command_categories import CATEGORY_LIST, categorize_sequence
from research.experiments.log_fingerprint_pilot_v1.run import load_runs
from research.experiments.overnight_fingerprint_v1.run import load_corpus
from research.scripts.build_behavior_corpus_v1 import shell_inputs

OUT = ROOT / "research/results/human_agent_bst_v3/multiscale_shape"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20261123
SCALES = (4, 8, 16)
MAX_EVENTS = 128


def command_heads_all(text: str) -> list[str]:
    """Parse shell command heads, retaining names outside the fixed taxonomy."""
    names: list[str] = []
    heredoc_end = None
    for raw in text.splitlines():
        line = raw.strip()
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


def load_cth_full_heads() -> tuple[list[dict], dict[str, int]]:
    raw = [
        r for r in load_corpus()
        if r["source_dataset"] == "cyber-task-horizons"
        and r["track"] in ("ctf", "security")
        and r["mode"] in ("human", "agent")
    ]
    counts = collections.Counter((r["task_group"], r["mode"]) for r in raw)
    raw = [r for r in raw if counts[r["task_group"], "human"] and counts[r["task_group"], "agent"]]
    by_path: dict[str, list[dict]] = collections.defaultdict(list)
    for row in raw:
        raw_path, member = row["record_locator"].split("#", 1)
        by_path[raw_path].append({**row, "_member": member})

    data_root = ROOT / "research/data/raw/cyber-task-horizons"
    records: list[dict] = []
    audit = collections.Counter()
    for raw_path, source_rows in sorted(by_path.items()):
        path = data_root / raw_path
        if path.name.endswith(".gz"):
            with gzip.open(path, "rb") as handle:
                archive = zipfile.ZipFile(io.BytesIO(handle.read()))
        else:
            archive = zipfile.ZipFile(path)
        with archive:
            for row in source_rows:
                sample = json.loads(archive.read(row["_member"]))
                if row["mode"] == "human":
                    logs = sample.get("store", {}).get("HumanAgentState:logs", {})
                    texts = [
                        line
                        for key, value in sorted(logs.items())
                        if key.endswith(".input") and isinstance(value, str)
                        for line in terminal_lines(value)
                    ]
                else:
                    texts, _ = shell_inputs(sample.get("messages", []))
                text = "\n".join(texts)
                commands = command_heads_all(text)
                expected = row["commands"]
                projection = [value for value in commands if value in ATOM_GROUP]
                if projection != expected:
                    raise AssertionError("Known-head projection mismatch: " + row["trace_id"])
                if command_heads(text) != expected:
                    raise AssertionError("Stored command view mismatch: " + row["trace_id"])
                audit["records"] += 1
                audit[row["mode"] + "_records"] += 1
                audit["restored_unknown_heads"] += len(commands) - len(expected)
                if len(commands) < 2:
                    audit["filtered_under_two_events"] += 1
                    continue
                records.append({
                    "id": row["trace_id"], "task": row["task_group"], "source": "unknown",
                    "dataset": "CTH", "y": int(row["mode"] == "agent"),
                    "commands": commands, "actions": [ATOM_GROUP.get(x) for x in commands],
                    "timestamps": [None] * len(commands),
                })
    if len(records) + audit["filtered_under_two_events"] != len(raw):
        raise AssertionError("CTH source recovery did not account for every source record")
    return records, dict(audit)


def load_ait_records() -> list[dict]:
    out = []
    for row in load_runs():
        events = [event for event in row["events"] if event["login"]][:MAX_EVENTS]
        commands = [event["command"] for event in events]
        if len(commands) < 2:
            continue
        out.append({
            "id": row["id"], "task": row["task"], "source": row["source"],
            "dataset": "AIT", "y": int(row["y"]), "commands": commands,
            "actions": [ATOM_GROUP.get(x) for x in commands],
            "timestamps": [event["time"] for event in events],
        })
    return out


def shape_summary(matrix: np.ndarray) -> np.ndarray:
    """Per-column location, dispersion, trend, and adjacent-change shape."""
    out: list[float] = []
    for col in range(matrix.shape[1]):
        full = matrix[:, col]
        valid = np.isfinite(full)
        y = full[valid]
        if not len(y):
            out.extend([np.nan] * 10)
            continue
        x = np.linspace(0.0, 1.0, len(full))[valid]
        xc = x - np.mean(x)
        denom = float(np.sum(xc * xc))
        slope = float(np.sum(xc * (y - np.mean(y))) / denom) if len(y) > 1 and denom else np.nan
        q1, q3 = np.quantile(y, [0.25, 0.75])
        diff = np.diff(full)
        diff = diff[np.isfinite(diff)]
        med_abs = float(np.median(np.abs(diff))) if len(diff) else np.nan
        sd_diff = float(np.std(diff)) if len(diff) else np.nan
        positive = float(np.mean(diff > 0)) if len(diff) else np.nan
        negative = float(np.mean(diff < 0)) if len(diff) else np.nan
        out.extend([
            float(np.mean(y)), float(np.std(y)), slope, float(np.median(y)),
            float(q3 - q1), float(y[-1] - y[0]) if len(y) > 1 else np.nan,
            med_abs, sd_diff, positive, negative,
        ])
    return np.asarray(out, dtype=float)


def featurize(row: dict) -> dict:
    commands = row["commands"][:MAX_EVENTS]
    actions = row["actions"][:MAX_EVENTS]
    timestamps = row["timestamps"][:MAX_EVENTS]
    matrices = {}
    for width in SCALES:
        blocks, audit = fingerprint_matrix(
            commands, actions=actions, timestamps=timestamps, window=width,
            min_window_events=2, max_events=MAX_EVENTS,
        )
        if blocks is None:
            raise ValueError(f"No valid B/S window for {row['id']} at scale {width}: {audit}")
        matrices[width] = blocks

    compact = np.concatenate([summarize(matrices[8][key]) for key in "BS"])
    shape_bs = np.concatenate([
        shape_summary(matrices[width][key]) for width in SCALES for key in "BS"
    ])
    generic_categories = [category for category in CATEGORY_LIST if category != "agent_tools"]
    category_lookup = {category: index for index, category in enumerate(generic_categories)}
    category_ids = [
        category_lookup[category] for category in categorize_sequence(commands)
        if category in category_lookup
    ]
    category_frequency = np.zeros(len(generic_categories), dtype=float)
    category_transitions = np.zeros((len(generic_categories), len(generic_categories)), dtype=float)
    for category_id in category_ids:
        category_frequency[category_id] += 1.0
    if category_ids:
        category_frequency /= len(category_ids)
    for left, right in zip(category_ids, category_ids[1:]):
        category_transitions[left, right] += 1.0
    if len(category_ids) > 1:
        category_transitions /= len(category_ids) - 1
    category_block = np.r_[category_frequency, category_transitions.ravel()]
    profile = command_composition_profile(commands)
    result = {
        **row,
        "n": len(commands),
        "compact_bs": compact,
        "multiscale_bs": shape_bs,
        "compact_repertoire_bs": np.r_[compact, profile],
        "compact_expanded_bs": np.r_[compact, category_block, profile],
        "expanded_bs": np.r_[shape_bs, category_block, profile],
    }
    if row["dataset"] == "AIT":
        compact_t = summarize(matrices[8]["T"][:, :6])
        shape_t = np.concatenate([
            shape_summary(matrices[width]["T"][:, :6]) for width in SCALES
        ])
        result["compact_bst"] = np.r_[compact, compact_t]
        result["multiscale_bst"] = np.r_[shape_bs, shape_t]
        result["compact_repertoire_bst"] = np.r_[compact, compact_t, profile]
        result["compact_expanded_bst"] = np.r_[compact, compact_t, category_block, profile]
        result["expanded_bst"] = np.r_[shape_bs, shape_t, category_block, profile]
    return result


def group_folds(rows: list[dict], mode: str, n: int) -> np.ndarray:
    mapping = {}
    if mode == "task":
        for dataset in ("CTH", "AIT"):
            groups = sorted({r["task"] for r in rows if r["dataset"] == dataset})
            mapping.update({(dataset, group): i % n for i, group in enumerate(groups)})
        return np.asarray([mapping[(r["dataset"], r["task"])] for r in rows])
    for dataset in ("CTH", "AIT"):
        if dataset == "CTH":
            groups = sorted({r["task"] for r in rows if r["dataset"] == dataset})
            mapping.update({(dataset, group): i % n for i, group in enumerate(groups)})
        else:
            for label in (0, 1):
                groups = sorted({r["source"] for r in rows if r["dataset"] == dataset and r["y"] == label})
                mapping.update({(dataset, label, group): i % n for i, group in enumerate(groups)})
    return np.asarray([
        mapping[(r["dataset"], r["task"])] if r["dataset"] == "CTH"
        else mapping[(r["dataset"], r["y"], r["source"])]
        for r in rows
    ])


def sample_weights(rows: list[dict]) -> np.ndarray:
    cells = collections.Counter((r["dataset"], r["y"]) for r in rows)
    if len(cells) == 4:
        return np.asarray([len(rows) / (4 * cells[(r["dataset"], r["y"])]) for r in rows])
    classes = collections.Counter(r["y"] for r in rows)
    if len(classes) != 2:
        raise ValueError(f"Training fold lacks one role: {classes}")
    return np.asarray([len(rows) / (2 * classes[r["y"]]) for r in rows])


def candidate_grid(arms: dict[str, tuple[str, bool]]) -> list[tuple[str, str, float]]:
    out = []
    for arm, (_, _) in arms.items():
        out.extend((arm, "LR", c) for c in (0.1, 1.0))
        out.extend((arm, "trees", depth) for depth in (3, 5))
    return out


def make_model(rows: list[dict], candidate: tuple[str, str, float], arms: dict) :
    arm, kind, parameter = candidate
    feature, binary_suffix = arms[arm]
    core_dims = len(rows[0][feature]) - (279 if binary_suffix else 0)
    if binary_suffix:
        imputer_steps = [SimpleImputer(strategy="median", keep_empty_features=True)]
        if kind == "LR":
            imputer_steps.append(StandardScaler())
        continuous = make_pipeline(*imputer_steps)
        transform = ColumnTransformer([
            ("continuous", continuous, slice(0, core_dims)),
            ("B_presence", "passthrough", slice(core_dims, None)),
        ], remainder="drop")
        steps = [transform]
    else:
        steps = [SimpleImputer(strategy="median", keep_empty_features=True)]
        if kind == "LR":
            steps.append(StandardScaler())
    if kind == "LR":
        steps.append(LogisticRegression(
            C=parameter, solver="liblinear", max_iter=2000, random_state=SEED,
        ))
    else:
        steps.append(ExtraTreesClassifier(
            n_estimators=300, max_depth=int(parameter), min_samples_leaf=3,
            n_jobs=1, random_state=SEED,
        ))
    return make_pipeline(*steps)


def fit_score(train: list[dict], test: list[dict], candidate: tuple[str, str, float], arms: dict) -> np.ndarray:
    arm, _, _ = candidate
    feature = arms[arm][0]
    model = make_model(train, candidate, arms)
    x = np.asarray([r[feature] for r in train])
    y = np.asarray([r["y"] for r in train])
    z = np.asarray([r[feature] for r in test])
    model.fit(x, y, **{model.steps[-1][0] + "__sample_weight": sample_weights(train)})
    return model.predict_proba(z)[:, 1]


def macro_ba(rows: list[dict], scores: np.ndarray) -> tuple[float, dict[str, float]]:
    by_dataset = {}
    for dataset in sorted({r["dataset"] for r in rows}):
        values = []
        for task in sorted({r["task"] for r in rows if r["dataset"] == dataset}):
            idx = [i for i, r in enumerate(rows) if r["dataset"] == dataset and r["task"] == task]
            truth = [rows[i]["y"] for i in idx]
            if len(set(truth)) == 2:
                values.append(float(balanced_accuracy_score(truth, (scores[idx] >= 0.5).astype(int))))
        if values:
            by_dataset[dataset] = float(np.mean(values))
    if len(by_dataset) != len({r["dataset"] for r in rows}):
        raise ValueError(f"Inner fold result lacks both-role task support: {by_dataset}")
    return float(np.mean(list(by_dataset.values()))), by_dataset


def select_model(train: list[dict], mode: str, arms: dict, candidates: list[tuple[str, str, float]]):
    folds = group_folds(train, mode, 3)
    ranked = []
    for candidate in candidates:
        scores = np.full(len(train), np.nan)
        for fold in sorted(set(folds)):
            fit = [r for i, r in enumerate(train) if folds[i] != fold]
            hold_idx = [i for i in range(len(train)) if folds[i] == fold]
            hold = [train[i] for i in hold_idx]
            scores[hold_idx] = fit_score(fit, hold, candidate, arms)
        if not np.isfinite(scores).all():
            raise AssertionError("Incomplete inner out-of-fold scores")
        total, by_dataset = macro_ba(train, scores)
        ranked.append({
            "arm": candidate[0], "classifier": candidate[1], "parameter": candidate[2],
            "source_inner_macro_BA": total, "by_dataset": by_dataset,
        })
    best = max(ranked, key=lambda x: x["source_inner_macro_BA"])
    candidate = (best["arm"], best["classifier"], best["parameter"])
    return candidate, ranked


def metrics(rows: list[dict], scores: np.ndarray, seed: int) -> dict:
    y = np.asarray([r["y"] for r in rows])
    pred = (scores >= 0.5).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    per_dataset = {}
    rng = np.random.default_rng(seed)
    for dataset in sorted({r["dataset"] for r in rows}):
        idx_ds = [i for i, r in enumerate(rows) if r["dataset"] == dataset]
        task_scores = []
        for task in sorted({rows[i]["task"] for i in idx_ds}):
            idx = [i for i in idx_ds if rows[i]["task"] == task]
            if len({rows[i]["y"] for i in idx}) == 2:
                task_scores.append(float(balanced_accuracy_score(
                    [rows[i]["y"] for i in idx], pred[idx],
                )))
        if not task_scores:
            continue
        boot = rng.integers(0, len(task_scores), size=(10000, len(task_scores)))
        cm_ds = confusion_matrix(y[idx_ds], pred[idx_ds], labels=[0, 1])
        tn_ds, fp_ds, fn_ds, tp_ds = cm_ds.ravel()
        per_dataset[dataset] = {
            "n": len(idx_ds), "human": int(sum(rows[i]["y"] == 0 for i in idx_ds)),
            "agent": int(sum(rows[i]["y"] == 1 for i in idx_ds)),
            "both_role_tasks": len(task_scores), "task_macro_BA": float(np.mean(task_scores)),
            "task_bootstrap_95CI": np.quantile(np.asarray(task_scores)[boot].mean(axis=1), [0.025, 0.975]).tolist(),
            "pooled_BA": float(balanced_accuracy_score(y[idx_ds], pred[idx_ds])),
            "AUROC": float(roc_auc_score(y[idx_ds], scores[idx_ds])),
            "human_FPR": float(fp_ds / (tn_ds + fp_ds)) if tn_ds + fp_ds else None,
            "agent_FNR": float(fn_ds / (fn_ds + tp_ds)) if fn_ds + tp_ds else None,
        }
    return {"per_dataset": per_dataset, "confusion_HA": cm.tolist()}


def nested_evaluation(rows: list[dict], arms: dict, mode: str, n_outer: int, label: str):
    outer = group_folds(rows, mode, n_outer)
    predictions, selections = [], []
    for fold in sorted(set(outer)):
        train = [r for i, r in enumerate(rows) if outer[i] != fold]
        idx = [i for i in range(len(rows)) if outer[i] == fold]
        test = [rows[i] for i in idx]
        for arm, spec in arms.items():
            one_arm = {arm: spec}
            candidates = candidate_grid(one_arm)
            best, grid = select_model(train, mode, one_arm, candidates)
            score = fit_score(train, test, best, one_arm)
            selections.append({"fold": int(fold), "arm": arm, "selected": best, "candidates": grid})
            for row, value in zip(test, score):
                predictions.append({
                    "evaluation": label, "fold": int(fold), "arm": arm,
                    "dataset": row["dataset"], "task": row["task"], "source": row["source"],
                    "id": row["id"], "label": row["y"], "score": float(value),
                    "prediction": int(value >= 0.5),
                })
            print(label, "fold", int(fold), "arm", arm, "selected", best, flush=True)
    summary = {}
    for arm in arms:
        summary[arm] = {}
        for dataset in ("CTH", "AIT"):
            part = [r for r in rows if r["dataset"] == dataset]
            pred = [p for p in predictions if p["arm"] == arm and p["dataset"] == dataset]
            if not pred:
                continue
            score_by_id = {p["id"]: p["score"] for p in pred}
            summary[arm][dataset] = metrics(
                part, np.asarray([score_by_id[r["id"]] for r in part]), SEED,
            )
    return predictions, selections, summary


def evaluate_source_transfer(rows_by_dataset: dict[str, list[dict]], arms: dict):
    outputs = {}
    predictions = []
    candidates = candidate_grid(arms)
    for source, target in (("AIT", "CTH"), ("CTH", "AIT")):
        train, test = rows_by_dataset[source], rows_by_dataset[target]
        outputs[f"{source}_to_{target}"] = {}
        for arm, spec in arms.items():
            one_arm = {arm: spec}
            arm_candidates = [candidate for candidate in candidates if candidate[0] == arm]
            best, grid = select_model(
                train, "source" if source == "AIT" else "task", one_arm, arm_candidates,
            )
            score = fit_score(train, test, best, one_arm)
            outputs[f"{source}_to_{target}"][arm] = {
                "selected": best, "source_candidates": grid,
                "target_metrics": metrics(test, score, SEED),
            }
            for row, value in zip(test, score):
                predictions.append({
                    "evaluation": f"{source}_to_{target}", "fold": -1, "arm": arm,
                    "dataset": row["dataset"], "task": row["task"], "source": row["source"],
                    "id": row["id"], "label": row["y"], "score": float(value),
                    "prediction": int(value >= 0.5),
                })
    return outputs, predictions


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run():
    start = time.monotonic()
    cth, recovery_audit = load_cth_full_heads()
    ait = load_ait_records()
    rows_by_dataset = {
        "CTH": [featurize(r) for r in cth],
        "AIT": [featurize(r) for r in ait],
    }
    rows = rows_by_dataset["CTH"] + rows_by_dataset["AIT"]
    for dataset, records in rows_by_dataset.items():
        print("cohort", dataset, len(records), "H/A", sum(r["y"] == 0 for r in records),
              sum(r["y"] == 1 for r in records), "tasks", len({r["task"] for r in records}), flush=True)

    pooled_arms = {
        "compact_BS": ("compact_bs", False),
        "multiscale_shape_BS": ("multiscale_bs", False),
        "compact_repertoire_B": ("compact_repertoire_bs", True),
        "compact_expanded_B": ("compact_expanded_bs", True),
        "expanded_multiscale_B": ("expanded_bs", True),
    }
    task_preds, task_select, task_summary = nested_evaluation(
        rows, pooled_arms, "task", 5, "pooled_task_holdout",
    )
    source_preds, source_select, source_summary = nested_evaluation(
        rows, pooled_arms, "source", 3, "pooled_source_holdout",
    )

    ait_arms = {
        "compact_BST": ("compact_bst", False),
        "multiscale_shape_BST": ("multiscale_bst", False),
        "compact_repertoire_BST": ("compact_repertoire_bst", True),
        "compact_expanded_BST": ("compact_expanded_bst", True),
        "expanded_multiscale_B": ("expanded_bst", True),
    }
    ait_task_preds, ait_task_select, ait_task_summary = nested_evaluation(
        rows_by_dataset["AIT"], ait_arms, "task", 5, "AIT_timed_task_holdout",
    )
    # AIT-only outputs use an AIT-only task macro for validation and scoring.
    transfer, transfer_preds = evaluate_source_transfer(rows_by_dataset, pooled_arms)

    save_csv(OUT / "pooled_task_predictions.csv", task_preds)
    save_csv(OUT / "pooled_source_predictions.csv", source_preds)
    save_csv(OUT / "ait_timed_task_predictions.csv", ait_task_preds)
    save_csv(OUT / "strict_transfer_predictions.csv", transfer_preds)
    manifest = {
        "status": "exploratory; both releases and earlier transfer results were inspected before this protocol",
        "protocol": "multiscale_shape_protocol.md",
        "event_policy": "existing CTH/AIT views; retain startup events; no comparable T in CTH",
        "cohorts": {
            name: {
                "n": len(records), "human": sum(r["y"] == 0 for r in records),
                "agent": sum(r["y"] == 1 for r in records),
                "tasks": len({r["task"] for r in records}),
                "traces_min_events": min(r["n"] for r in records),
                "traces_max_events": max(r["n"] for r in records),
            }
            for name, records in rows_by_dataset.items()
        },
        "cth_recovery_audit": recovery_audit,
        "features": {
            "compact_BS": "8-event B/S mean, standard deviation, normalized-position slope",
            "multiscale_shape_BS": "B/S morphology at 4, 8, 16 events per window",
            "compact_repertoire_B": "compact B/S summaries with fixed command presence integrated in B",
            "compact_expanded_B": "compact B/S plus fixed B presence and generic action-family frequencies/transitions",
            "expanded_multiscale_B": "multi-scale B/S shape plus fixed B presence and generic action-family summaries",
            "AIT_timing": "same-scale T1-T6, launch times only; T7-T8 omitted",
        },
        "task_holdout": {"summary": task_summary, "fold_selection": task_select},
        "source_holdout": {"summary": source_summary, "fold_selection": source_select},
        "AIT_timed_task_holdout": {"summary": ait_task_summary, "fold_selection": ait_task_select},
        "strict_transfer": transfer,
        "elapsed_seconds": time.monotonic() - start,
    }
    (OUT / "metrics.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({
        "task_holdout": task_summary,
        "source_holdout": source_summary,
        "AIT_timed_task_holdout": ait_task_summary,
        "strict_transfer": {
            direction: {
                arm: {"selected": result["selected"], "target": result["target_metrics"]}
                for arm, result in arm_results.items()
            }
            for direction, arm_results in transfer.items()
        },
        "elapsed_seconds": manifest["elapsed_seconds"],
    }, indent=2))


if __name__ == "__main__":
    run()
