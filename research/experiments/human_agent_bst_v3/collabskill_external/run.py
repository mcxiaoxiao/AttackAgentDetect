#!/usr/bin/env python3
"""Role-blind B/S-style message-stream diagnostic on CollabSkill."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import random
import re
import string
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import scipy
import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[4]
DATA = ROOT / "research/data/external/collabskill-2026"
OUT = ROOT / "research/results/human_agent_bst_v3/collabskill_external"
PROTOCOL = Path(__file__).with_name("PROTOCOL.md")
SEED = 20261124
OUTER_FOLDS = 5
INNER_FOLDS = 3
REVISION = "8c10dd89b4b83ec5a2662f76a70f70572b90a6d8"
HASH_SALT = "collabskill-bst-v1-20261124"

MESSAGE_TYPE = "message"
ROLE_TO_LABEL = {"user": 0, "assistant": 1}
CHAR_EDGES = np.array([1, 64, 256, 1024], dtype=float)
PUNCTUATION = set(string.punctuation)
CODE_RE = re.compile(r"```|~~~")
LIST_RE = re.compile(r"(?m)^\s*(?:[-*+]\s+|\d{1,3}[.)]\s+)")
URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.I)

FEATURES: dict[str, list[str]] = {
    "length_only": ["log_message_count", "log_total_chars", "log_total_words"],
    "B": [],
    "S": [],
    "B_S": [],
}


def digest_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha(path: Path) -> str:
    return digest_bytes(path.read_bytes())


def group_hash(value: Any) -> str:
    return hashlib.sha256(f"{HASH_SALT}:{value}".encode()).hexdigest()[:16]


def message_surface(text: str) -> dict[str, float]:
    chars = len(text)
    words = text.split()
    lines = text.splitlines() or [""]
    punct = sum(ch in PUNCTUATION for ch in text)
    letters = sum(ch.isalpha() for ch in text)
    digits = sum(ch.isdigit() for ch in text)
    return {
        "chars": float(chars),
        "words": float(len(words)),
        "lines": float(len(lines)),
        "code": float(bool(CODE_RE.search(text))),
        "list": float(bool(LIST_RE.search(text))),
        "url": float(bool(URL_RE.search(text))),
        "punct_rate": punct / max(chars, 1),
        "letter_rate": letters / max(chars, 1),
        "digit_rate": digits / max(chars, 1),
    }


def _profile_features(messages: list[str]) -> tuple[dict[str, float], dict[str, float]]:
    surface = [message_surface(message) for message in messages]
    n = len(surface)
    chars = np.asarray([row["chars"] for row in surface], dtype=float)
    words = np.asarray([row["words"] for row in surface], dtype=float)
    log_chars = np.log1p(chars)
    log_words = np.log1p(words)

    b: dict[str, float] = {
        "log_message_count": float(np.log1p(n)),
        "log_total_chars": float(np.log1p(chars.sum())),
        "log_total_words": float(np.log1p(words.sum())),
        "empty_rate": float(np.mean(chars == 0)),
        "chars_mean_log": float(np.mean(log_chars)),
        "chars_sd_log": float(np.std(log_chars)),
        "chars_median_log": float(np.median(log_chars)),
        "chars_p90_log": float(np.quantile(log_chars, 0.90)),
        "chars_max_log": float(np.max(log_chars)),
        "words_mean_log": float(np.mean(log_words)),
        "words_sd_log": float(np.std(log_words)),
        "lines_mean_log": float(np.mean(np.log1p([row["lines"] for row in surface]))),
        "punct_rate_mean": float(np.mean([row["punct_rate"] for row in surface])),
        "letter_rate_mean": float(np.mean([row["letter_rate"] for row in surface])),
        "digit_rate_mean": float(np.mean([row["digit_rate"] for row in surface])),
        "code_rate": float(np.mean([row["code"] for row in surface])),
        "list_rate": float(np.mean([row["list"] for row in surface])),
        "url_rate": float(np.mean([row["url"] for row in surface])),
    }
    length_bins = np.digitize(chars, CHAR_EDGES, right=False)
    for i in range(len(CHAR_EDGES) + 1):
        b[f"length_bin_{i}"] = float(np.mean(length_bins == i))

    s: dict[str, float] = {}
    if n < 2:
        for name in (
            "char_delta_mean", "char_delta_sd", "char_abs_delta_mean",
            "char_abs_delta_p90", "char_up_rate", "char_down_rate",
            "char_same_rate", "char_first_last", "char_late_early",
            "char_slope", "char_lag1_corr", "word_delta_abs_mean",
            "punct_delta_abs_mean", "code_transition_rate", "list_transition_rate",
        ):
            s[name] = 0.0
        for i in range(len(CHAR_EDGES) + 1):
            for j in range(len(CHAR_EDGES) + 1):
                s[f"bin_transition_{i}_{j}"] = 0.0
    else:
        delta = np.diff(log_chars)
        abs_delta = np.abs(delta)
        positions = np.linspace(-0.5, 0.5, n)
        char_corr = float(np.corrcoef(log_chars, positions)[0, 1]) if np.std(log_chars) and n > 2 else 0.0
        if not np.isfinite(char_corr):
            char_corr = 0.0
        midpoint = max(1, n // 2)
        s.update({
            "char_delta_mean": float(np.mean(delta)),
            "char_delta_sd": float(np.std(delta)),
            "char_abs_delta_mean": float(np.mean(abs_delta)),
            "char_abs_delta_p90": float(np.quantile(abs_delta, 0.90)),
            "char_up_rate": float(np.mean(delta > 0)),
            "char_down_rate": float(np.mean(delta < 0)),
            "char_same_rate": float(np.mean(delta == 0)),
            "char_first_last": float(log_chars[-1] - log_chars[0]),
            "char_late_early": float(np.mean(log_chars[midpoint:]) - np.mean(log_chars[:midpoint])),
            "char_slope": float(np.polyfit(positions, log_chars, 1)[0]) if n > 2 else float(delta[0]),
            "char_lag1_corr": char_corr,
            "word_delta_abs_mean": float(np.mean(np.abs(np.diff(log_words)))),
            "punct_delta_abs_mean": float(np.mean(np.abs(np.diff([row["punct_rate"] for row in surface])))),
            "code_transition_rate": float(np.mean(np.diff([row["code"] for row in surface]) != 0)),
            "list_transition_rate": float(np.mean(np.diff([row["list"] for row in surface]) != 0)),
        })
        bins = length_bins
        transition = np.zeros((len(CHAR_EDGES) + 1, len(CHAR_EDGES) + 1), dtype=float)
        for left, right in zip(bins[:-1], bins[1:]):
            transition[int(left), int(right)] += 1
        transition /= max(1, n - 1)
        for i in range(transition.shape[0]):
            for j in range(transition.shape[1]):
                s[f"bin_transition_{i}_{j}"] = float(transition[i, j])
    return b, s


def task_macro_ba(rows: list[dict[str, Any]], pred: np.ndarray) -> float:
    by_task: dict[str, list[int]] = defaultdict(list)
    for idx, row in enumerate(rows):
        by_task[str(row["task_id"])].append(idx)
    scores = []
    for indices in by_task.values():
        truth = [int(rows[i]["label"]) for i in indices]
        if len(set(truth)) < 2:
            continue
        scores.append(balanced_accuracy_score(truth, pred[indices]))
    return float(np.mean(scores)) if scores else float("nan")


def fold_assignment(groups: list[str], n_folds: int, seed: int) -> dict[str, int]:
    unique = sorted(set(groups))
    random.Random(seed).shuffle(unique)
    return {group: i % n_folds for i, group in enumerate(unique)}


def make_model(spec: dict[str, Any], seed: int):
    if spec["family"] == "logistic":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(C=float(spec["C"]), class_weight="balanced", max_iter=2000),
        )
    return ExtraTreesClassifier(
        n_estimators=120,
        max_depth=int(spec["max_depth"]),
        min_samples_leaf=3,
        class_weight="balanced",
        max_features="sqrt",
        random_state=seed,
        n_jobs=1,
    )


MODEL_SPECS = [
    {"family": "logistic", "C": 0.1, "name": "LR-C0.1"},
    {"family": "logistic", "C": 1.0, "name": "LR-C1"},
    {"family": "logistic", "C": 10.0, "name": "LR-C10"},
    {"family": "extra_trees", "max_depth": 3, "name": "ET-depth3"},
    {"family": "extra_trees", "max_depth": 5, "name": "ET-depth5"},
]


def session_cells(
    sessions: list[dict[str, Any]],
    task_folds: dict[str, int],
    participant_folds: dict[str, int],
    n_folds: int,
) -> list[tuple[list[str], list[str]]]:
    cells = []
    for task_fold in range(n_folds):
        for participant_fold in range(n_folds):
            test = [
                str(s["session_id"])
                for s in sessions
                if task_folds[str(s["task_id"])] == task_fold
                and participant_folds[str(s["user_id"])] == participant_fold
            ]
            train = [
                str(s["session_id"])
                for s in sessions
                if task_folds[str(s["task_id"])] != task_fold
                and participant_folds[str(s["user_id"])] != participant_fold
            ]
            cells.append((train, test))
    return cells


def indices_for_sessions(rows: list[dict[str, Any]], session_ids: set[str]) -> np.ndarray:
    return np.asarray([i for i, row in enumerate(rows) if str(row["session_id"]) in session_ids], dtype=int)


def select_model(
    rows: list[dict[str, Any]],
    X: np.ndarray,
    train_session_ids: list[str],
    n_inner: int,
    seed: int,
) -> tuple[dict[str, Any], dict[str, float]]:
    train_set = set(train_session_ids)
    train_rows = [row for row in rows if str(row["session_id"]) in train_set]
    task_folds = fold_assignment([str(row["task_id"]) for row in train_rows], n_inner, seed)
    user_folds = fold_assignment([str(row["user_id"]) for row in train_rows], n_inner, seed + 1)
    sessions = []
    seen = set()
    for row in train_rows:
        sid = str(row["session_id"])
        if sid not in seen:
            seen.add(sid)
            sessions.append({
                "session_id": sid,
                "task_id": str(row["task_id"]),
                "user_id": str(row["user_id"]),
            })
    cells = session_cells(sessions, task_folds, user_folds, n_inner)
    if any(not train or not test for train, test in cells):
        raise ValueError("Empty inner crossed split cell; revise the predeclared split before interpreting scores")

    candidate_scores: dict[str, float] = {}
    for spec in MODEL_SPECS:
        oof_pred = np.full(len(rows), -1, dtype=int)
        for inner_idx, (inner_train_ids, inner_test_ids) in enumerate(cells):
            train_indices = indices_for_sessions(rows, set(inner_train_ids))
            test_indices = indices_for_sessions(rows, set(inner_test_ids))
            if not len(train_indices) or not len(test_indices):
                continue
            model = make_model(spec, seed + inner_idx)
            model.fit(X[train_indices], [int(rows[i]["label"]) for i in train_indices])
            oof_pred[test_indices] = model.predict(X[test_indices])
        indices = np.asarray([i for i, row in enumerate(rows) if str(row["session_id"]) in train_set], dtype=int)
        scored = [rows[i] for i in indices if oof_pred[i] >= 0]
        preds = oof_pred[indices]
        if len(scored) != len(indices) or np.any(preds < 0):
            raise ValueError("Inner crossed split did not produce one prediction per training actor-stream")
        candidate_scores[spec["name"]] = task_macro_ba(scored, preds)
    best_name = max(candidate_scores, key=lambda name: (candidate_scores[name], name.startswith("LR"), -len(name)))
    best_spec = next(spec for spec in MODEL_SPECS if spec["name"] == best_name)
    return best_spec, candidate_scores


def task_bootstrap(task_scores: dict[str, float], seed: int, n_boot: int = 5000) -> list[float]:
    tasks = sorted(task_scores)
    if not tasks:
        return [float("nan"), float("nan")]
    values = np.asarray([task_scores[task] for task in tasks], dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[draws].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def paired_task_differences(
    arm_results: dict[str, dict[str, Any]], seed: int, n_boot: int = 10000
) -> dict[str, dict[str, Any]]:
    """Bootstrap paired per-task BA differences, preserving task pairing."""
    reference = arm_results["B_S"]["task_scores_hashed"]
    comparisons: dict[str, dict[str, Any]] = {}
    rng = np.random.default_rng(seed)
    for baseline in ("length_only", "B", "S"):
        baseline_scores = arm_results[baseline]["task_scores_hashed"]
        tasks = sorted(set(reference) & set(baseline_scores))
        differences = np.asarray(
            [reference[task] - baseline_scores[task] for task in tasks], dtype=float
        )
        draws = rng.integers(0, len(differences), size=(n_boot, len(differences)))
        bootstrap_means = differences[draws].mean(axis=1)
        comparisons[f"B_S_minus_{baseline}"] = {
            "tasks": len(tasks),
            "mean_task_macro_BA_difference": float(np.mean(differences)),
            "task_bootstrap_95": [
                float(np.quantile(bootstrap_means, 0.025)),
                float(np.quantile(bootstrap_means, 0.975)),
            ],
            "task_differences_hashed": {
                task: float(reference[task] - baseline_scores[task]) for task in tasks
            },
        }
    return comparisons


def summarize_predictions(rows: list[dict[str, Any]]) -> dict[str, Any]:
    truth = np.asarray([int(row["label"]) for row in rows], dtype=int)
    pred = np.asarray([int(row["prediction"]) for row in rows], dtype=int)
    score = np.asarray([float(row["score_agent"]) for row in rows], dtype=float)
    by_task: dict[str, list[int]] = defaultdict(list)
    by_session: dict[str, dict[int, int]] = defaultdict(dict)
    for idx, row in enumerate(rows):
        by_task[str(row["task_id"])].append(idx)
        by_session[str(row["session_id"])][int(row["label"])] = int(pred[idx] == truth[idx])
    task_scores = {
        task: float(balanced_accuracy_score(truth[idxs], pred[idxs]))
        for task, idxs in by_task.items()
        if len({truth[i] for i in idxs}) == 2
    }
    pair_task_scores: dict[str, float] = {}
    pair_by_task: dict[str, list[float]] = defaultdict(list)
    session_to_task = {str(row["session_id"]): str(row["task_id"]) for row in rows}
    for session, correct_by_label in by_session.items():
        if set(correct_by_label) == {0, 1}:
            pair_by_task[session_to_task[session]].append(float(all(correct_by_label.values())))
    pair_task_scores = {task: float(np.mean(values)) for task, values in pair_by_task.items()}
    task_macro = float(np.mean(list(task_scores.values())))
    pair_task_macro = float(np.mean(list(pair_task_scores.values())))
    human = truth == 0
    agent = truth == 1
    return {
        "actor_streams": int(len(rows)),
        "paired_sessions": int(sum(set(value) == {0, 1} for value in by_session.values())),
        "tasks": int(len(task_scores)),
        "task_macro_BA": task_macro,
        "task_bootstrap_95": task_bootstrap(task_scores, SEED),
        "pooled_AUROC": float(roc_auc_score(truth, score)),
        "human_FPR": float(np.mean(pred[human] == 1)),
        "agent_FNR": float(np.mean(pred[agent] == 0)),
        "paired_session_both_correct_macro": pair_task_macro,
        "paired_session_both_correct_task_bootstrap_95": task_bootstrap(pair_task_scores, SEED + 3),
        "task_scores_hashed": {group_hash(task): value for task, value in task_scores.items()},
        "paired_task_scores_hashed": {group_hash(task): value for task, value in pair_task_scores.items()},
    }


def load_cohort() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    session_path = DATA / "leaderboard_data/sessions.json"
    sessions = json.loads(session_path.read_text())
    session_meta = {str(row["session_id"]): row for row in sessions}
    actor_rows: list[dict[str, Any]] = []
    valid_logs = 0
    invalid_logs = 0
    role_rows = Counter()
    eligible_sessions: list[dict[str, Any]] = []
    input_files = [session_path, DATA / "README.md"]

    for path in sorted((DATA / "interaction_logs").glob("*/extracted_log.jsonl")):
        input_files.append(path)
        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if len(records) == 1 and "no_extracted_log_reason" in records[0]:
            invalid_logs += 1
            continue
        valid_logs += 1
        session_id = path.parent.name
        meta = session_meta.get(session_id)
        if meta is None:
            continue
        role_rows.update(row.get("role", "") for row in records)
        messages: dict[str, list[str]] = {role: [] for role in ROLE_TO_LABEL}
        for row in records:
            role = row.get("role")
            if role not in ROLE_TO_LABEL or row.get("type") != MESSAGE_TYPE:
                continue
            content = row.get("content", "")
            if not isinstance(content, str):
                raise TypeError(f"Expected string content in {session_id}; schema mismatch")
            messages[role].append(content)
        if not messages["user"] or not messages["assistant"]:
            continue
        if not meta.get("task_id") or not meta.get("user_id") or not meta.get("agent_id"):
            continue
        b_user, s_user = _profile_features(messages["user"])
        b_agent, s_agent = _profile_features(messages["assistant"])
        pair = []
        for role, label, b, s, msg_count in (
            ("user", 0, b_user, s_user, len(messages["user"])),
            ("assistant", 1, b_agent, s_agent, len(messages["assistant"])),
        ):
            actor = {
                "session_id": session_id,
                "task_id": str(meta["task_id"]),
                "user_id": str(meta["user_id"]),
                "agent_id": str(meta["agent_id"]),
                "label": label,
                "message_count": msg_count,
                "features": {"length_only": {k: b[k] for k in FEATURES["length_only"]}, "B": b, "S": s},
            }
            actor["features"]["B_S"] = {**b, **s}
            actor_rows.append(actor)
            pair.append(actor)
        eligible_sessions.append({
            "session_id": session_id,
            "task_id": str(meta["task_id"]),
            "user_id": str(meta["user_id"]),
            "agent_id": str(meta["agent_id"]),
            "actor_rows": pair,
        })

    file_hashes = {str(path.relative_to(DATA)): file_sha(path) for path in input_files}
    cohort = {
        "dataset": "SALT-NLP/cogym-collabskill-trajectories",
        "revision": REVISION,
        "license": "CC BY 4.0",
        "sessions_in_metadata": len(sessions),
        "valid_logs": valid_logs,
        "invalid_or_missing_logs": invalid_logs,
        "eligible_paired_sessions": len(eligible_sessions),
        "eligible_actor_streams": len(actor_rows),
        "eligible_tasks": len({s["task_id"] for s in eligible_sessions}),
        "eligible_participants": len({s["user_id"] for s in eligible_sessions}),
        "eligible_agent_configurations": len({s["agent_id"] for s in eligible_sessions}),
        "role_counts_in_valid_raw_logs": dict(role_rows),
        "input_file_sha256": file_hashes,
        "input_bundle_sha256": digest_bytes(json.dumps(file_hashes, sort_keys=True).encode()),
    }
    return actor_rows, {"sessions": eligible_sessions, "cohort": cohort}


def run_split(
    actor_rows: list[dict[str, Any]],
    sessions: list[dict[str, Any]],
    arm: str,
    split_name: str,
    split_cells: list[tuple[list[str], list[str], str]],
    seed_offset: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    feature_names = sorted({
        key
        for row in actor_rows
        for key in row["features"][arm]
    })
    X = np.asarray([[row["features"][arm][key] for key in feature_names] for row in actor_rows], dtype=float)
    if not np.isfinite(X).all():
        raise ValueError(f"Non-finite features in arm {arm}")
    prediction_rows: list[dict[str, Any]] = []
    selection_rows = []
    for cell_idx, (train_ids, test_ids, cell_name) in enumerate(split_cells):
        train_set, test_set = set(train_ids), set(test_ids)
        if not train_set or not test_set or train_set & test_set:
            raise ValueError(f"Invalid outer split {split_name}/{cell_name}")
        train_indices = indices_for_sessions(actor_rows, train_set)
        test_indices = indices_for_sessions(actor_rows, test_set)
        if len(train_indices) != 2 * len(train_set) or len(test_indices) != 2 * len(test_set):
            raise ValueError("Every session must contribute exactly two actor streams")
        train_rows = [actor_rows[i] for i in train_indices]
        test_rows = [actor_rows[i] for i in test_indices]
        best, inner_scores = select_model(
            actor_rows, X, train_ids, INNER_FOLDS, SEED + seed_offset + cell_idx * 17
        )
        model = make_model(best, SEED + seed_offset + cell_idx)
        model.fit(X[train_indices], [int(actor_rows[i]["label"]) for i in train_indices])
        predictions = model.predict(X[test_indices]).astype(int)
        if hasattr(model, "predict_proba"):
            scores = model.predict_proba(X[test_indices])[:, 1]
        else:
            decision = np.asarray(model.decision_function(X[test_indices]), dtype=float)
            scores = 1 / (1 + np.exp(-decision))
        task_overlap = {str(row["task_id"]) for row in train_rows} & {str(row["task_id"]) for row in test_rows}
        user_overlap = {str(row["user_id"]) for row in train_rows} & {str(row["user_id"]) for row in test_rows}
        if split_name == "task_participant_joint" and (task_overlap or user_overlap):
            raise ValueError("Task/participant leakage in primary crossed holdout")
        for idx, yhat, score in zip(test_indices, predictions, scores):
            row = actor_rows[int(idx)]
            prediction_rows.append({
                "split": split_name,
                "arm": arm,
                "cell": cell_name,
                "session_id": row["session_id"],
                "task_id": row["task_id"],
                "user_id": row["user_id"],
                "agent_id": row["agent_id"],
                "label": int(row["label"]),
                "prediction": int(yhat),
                "score_agent": float(score),
                "selected_model": best["name"],
                "message_count": int(row["message_count"]),
            })
        selection_rows.append({
            "cell": cell_name,
            "train_sessions": len(train_set),
            "test_sessions": len(test_set),
            "selected_model": best["name"],
            "inner_task_macro_BA_by_model": inner_scores,
            "task_overlap": len(task_overlap),
            "participant_overlap": len(user_overlap),
        })
    expected = 2 * len(sessions)
    if len(prediction_rows) != expected:
        raise ValueError(f"OOF coverage mismatch: {len(prediction_rows)} actor rows vs {expected}")
    summary = summarize_predictions(prediction_rows)
    summary["selected_models"] = dict(Counter(row["selected_model"] for row in selection_rows))
    summary["split_cells"] = selection_rows
    summary["feature_count"] = len(feature_names)
    return summary, prediction_rows


def build_outer_splits(sessions: list[dict[str, Any]]) -> dict[str, list[tuple[list[str], list[str], str]]]:
    task_folds = fold_assignment([s["task_id"] for s in sessions], OUTER_FOLDS, SEED)
    user_folds = fold_assignment([s["user_id"] for s in sessions], OUTER_FOLDS, SEED + 1)
    joint = []
    for a in range(OUTER_FOLDS):
        for b in range(OUTER_FOLDS):
            test = [s["session_id"] for s in sessions if task_folds[s["task_id"]] == a and user_folds[s["user_id"]] == b]
            train = [s["session_id"] for s in sessions if task_folds[s["task_id"]] != a and user_folds[s["user_id"]] != b]
            joint.append((train, test, f"task{a}_participant{b}"))
    agent_splits = []
    for idx, agent_id in enumerate(sorted({s["agent_id"] for s in sessions})):
        test = [s["session_id"] for s in sessions if s["agent_id"] == agent_id]
        train = [s["session_id"] for s in sessions if s["agent_id"] != agent_id]
        agent_splits.append((train, test, f"agent_config_{idx}"))
    return {"task_participant_joint": joint, "agent_config_holdout": agent_splits}


def main() -> None:
    start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    actor_rows, loaded = load_cohort()
    sessions = loaded["sessions"]
    cohort = loaded["cohort"]
    splits = build_outer_splits(sessions)
    results: dict[str, Any] = {
        "experiment": "CollabSkill role-blind message-sequence diagnostic",
        "status": "exploratory post-hoc external-domain evaluation",
        "cohort": cohort,
        "split_seed": SEED,
        "outer_folds": OUTER_FOLDS,
        "inner_folds_per_grouping": INNER_FOLDS,
        "model_candidates": MODEL_SPECS,
        "feature_arms": ["length_only", "B", "S", "B_S"],
        "splits": {},
    }
    all_predictions: list[dict[str, Any]] = []
    for split_name, cells in splits.items():
        results["splits"][split_name] = {"cells": len(cells)}
        results["splits"][split_name]["support"] = [
            {
                "cell": name,
                "train_sessions": len(train),
                "test_sessions": len(test),
                "train_task_groups": len({s["task_id"] for s in sessions if s["session_id"] in set(train)}),
                "test_task_groups": len({s["task_id"] for s in sessions if s["session_id"] in set(test)}),
                "train_participants": len({s["user_id"] for s in sessions if s["session_id"] in set(train)}),
                "test_participants": len({s["user_id"] for s in sessions if s["session_id"] in set(test)}),
            }
            for train, test, name in cells
        ]
        results["splits"][split_name]["arms"] = {}
        for arm_idx, arm in enumerate(("length_only", "B", "S", "B_S")):
            summary, predictions = run_split(
                actor_rows, sessions, arm, split_name, cells,
                seed_offset=arm_idx * 100_000 + (0 if split_name == "task_participant_joint" else 1_000_000),
            )
            results["splits"][split_name]["arms"][arm] = summary
            all_predictions.extend(predictions)
            print(f"{split_name:24s} {arm:12s} BA={summary['task_macro_BA']:.3f} AUROC={summary['pooled_AUROC']:.3f}")
        results["splits"][split_name]["paired_task_differences"] = paired_task_differences(
            results["splits"][split_name]["arms"], SEED + 600 + len(results["splits"][split_name]["arms"])
        )

    results["protocol_sha256"] = file_sha(PROTOCOL)
    results["code_sha256"] = file_sha(Path(__file__))
    results["software"] = {"numpy": np.__version__, "scipy": scipy.__version__, "scikit_learn": sklearn.__version__}
    results["elapsed_seconds"] = round(time.time() - start, 2)
    results["label_note"] = "user/assistant role is the target only; host process source and decision-maker attribution are not measured"
    (OUT / "metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    output_csv = OUT / "oof_predictions.csv.gz"
    fields = ["split", "arm", "cell", "session_id", "task_id", "user_id", "agent_id", "label", "prediction", "score_agent", "selected_model", "message_count"]
    with gzip.open(output_csv, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in all_predictions:
            writer.writerow({
                **row,
                "session_id": group_hash(row["session_id"]),
                "task_id": group_hash(row["task_id"]),
                "user_id": group_hash(row["user_id"]),
                "agent_id": group_hash(row["agent_id"]),
            })
    lines = [
        "# CollabSkill external message-sequence diagnostic",
        "",
        f"Dataset revision: `{REVISION}` (CC BY 4.0). Valid paired-message sessions: {cohort['eligible_paired_sessions']}; actor streams: {cohort['eligible_actor_streams']}; tasks: {cohort['eligible_tasks']}; participants: {cohort['eligible_participants']}; Agent configurations: {cohort['eligible_agent_configurations']}.",
        "",
        "Features use only numerical message surface and order measurements. Role labels are targets only. The primary split holds out both tasks and participants; Agent configurations overlap. The secondary split holds out Agent configurations while reusing tasks and participants.",
        "",
        "| Split | Arm | Task-macro BA | Task bootstrap 95% | AUROC | Human FPR | Agent FNR | Both-correct per session |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for split_name, split in results["splits"].items():
        for arm, m in split["arms"].items():
            ci = m["task_bootstrap_95"]
            lines.append(
                f"| {split_name} | {arm} | {100*m['task_macro_BA']:.1f} | [{100*ci[0]:.1f}, {100*ci[1]:.1f}] | {m['pooled_AUROC']:.3f} | {100*m['human_FPR']:.1f} | {100*m['agent_FNR']:.1f} | {100*m['paired_session_both_correct_macro']:.1f} |"
            )
    lines += [
        "",
        "## Paired task-macro differences",
        "",
        "Positive values favor integrated B+S. Intervals resample the same held-out tasks jointly for each arm pair.",
        "",
        "| Split | Contrast | Difference (pp) | Paired task-bootstrap 95% |",
        "|---|---|---:|---:|",
    ]
    for split_name, split in results["splits"].items():
        for contrast, metric in split["paired_task_differences"].items():
            lo, hi = metric["task_bootstrap_95"]
            lines.append(
                f"| {split_name} | {contrast} | {100*metric['mean_task_macro_BA_difference']:.1f} | [{100*lo:.1f}, {100*hi:.1f}] |"
            )
    lines += [
        "",
        "This is an exploratory cross-modal message-source test. It does not test terminal commands, process events, timing, or host-telemetry transfer.",
    ]
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    print(f"Wrote {OUT / 'metrics.json'} and {output_csv}")


if __name__ == "__main__":
    main()
