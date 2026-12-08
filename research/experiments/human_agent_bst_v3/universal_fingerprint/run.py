#!/usr/bin/env python3
"""Nested evaluation of an event-agnostic B/S/T session fingerprint."""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "research/results/human_agent_bst_v3/universal_fingerprint"
DATA = ROOT / "research/data/external/traceml-2026/action-paired.parquet"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20261124
MAX_EVENTS = 128
ARMS = ("length", "B", "S", "BS", "T", "BT", "ST", "BST")
GRID = tuple([("lr", c) for c in (0.01, 0.1, 1.0, 10.0)] +
             [("trees", depth) for depth in (3, 5)])


def safe_entropy(values: list[float]) -> float:
    x = np.asarray(values, dtype=float)
    x = x[x > 0]
    return float(-np.sum(x * np.log2(x))) if len(x) else np.nan


def normalized_entropy(counts: list[int]) -> float:
    n = int(sum(counts))
    if n <= 1:
        return np.nan
    return safe_entropy([c / n for c in counts]) / math.log2(n)


def js_divergence(a: collections.Counter, b: collections.Counter) -> float:
    keys = set(a) | set(b)
    na, nb = sum(a.values()), sum(b.values())
    if not na or not nb or not keys:
        return np.nan
    pa = np.asarray([a[k] / na for k in keys], dtype=float)
    pb = np.asarray([b[k] / nb for k in keys], dtype=float)
    mid = (pa + pb) / 2
    def kl(p):
        keep = p > 0
        return float(np.sum(p[keep] * np.log2(p[keep] / mid[keep])))
    return (kl(pa) + kl(pb)) / 2


def bst_features(tokens: list[object], times: list[float | None]) -> dict[str, np.ndarray | float]:
    """Summarize only within-trace event equality/order and available timing."""
    x = list(tokens[:MAX_EVENTS])
    n = len(x)
    if n < 1:
        raise ValueError("Each retained trace needs at least one event")
    counts = collections.Counter(x)
    freq = np.asarray(list(counts.values()), dtype=float) / n
    b = np.asarray([
        len(counts) / n,
        normalized_entropy(list(counts.values())),
        1.0 - float(np.sum(freq ** 2)),
        sum(v == 1 for v in counts.values()) / n,
        float(np.max(freq)),
        float(np.std(freq) / np.mean(freq)) if np.mean(freq) else np.nan,
        float(np.median(freq)),
    ], dtype=float)

    last_seen: dict[object, int] = {}
    revisit_gap: list[int] = []
    first_repeat = np.nan
    revisit = np.zeros(n, dtype=float)
    novelty = np.zeros(n, dtype=float)
    for i, token in enumerate(x):
        if token in last_seen:
            revisit[i] = 1.0
            revisit_gap.append(i - last_seen[token])
            if not np.isfinite(first_repeat):
                first_repeat = i / max(1, n - 1)
        else:
            novelty[i] = 1.0
        last_seen[token] = i

    pairs = list(zip(x, x[1:]))
    pair_counts = collections.Counter(pairs)
    triples = list(zip(x, x[1:], x[2:]))
    triple_counts = collections.Counter(triples)
    run_lengths: list[int] = []
    run = 1
    for left, right in zip(x, x[1:]):
        if left == right:
            run += 1
        else:
            run_lengths.append(run)
            run = 1
    run_lengths.append(run)
    transition_freq = np.asarray(list(pair_counts.values()), dtype=float)
    transition_freq /= transition_freq.sum() if transition_freq.sum() else 1.0
    transition_entropy = safe_entropy(transition_freq.tolist())
    transition_entropy /= math.log2(len(pairs)) if len(pairs) > 1 else np.nan
    outgoing: dict[object, collections.Counter] = collections.defaultdict(collections.Counter)
    for left, right in pairs:
        outgoing[left][right] += 1
    conditional = []
    conditional_weights = []
    for destinations in outgoing.values():
        total = sum(destinations.values())
        conditional.append(safe_entropy([v / total for v in destinations.values()]))
        conditional_weights.append(total / max(1, len(pairs)))
    conditional_entropy = float(np.dot(conditional, conditional_weights)) if conditional else np.nan
    if len(set(x)) > 1:
        conditional_entropy /= math.log2(len(set(x)))
    else:
        conditional_entropy = np.nan
    tercile = max(1, n // 3)
    early = collections.Counter(x[:tercile])
    late = collections.Counter(x[-tercile:])
    gap_norm = np.asarray(revisit_gap, dtype=float) / max(1, n - 1)
    s = np.asarray([
        sum(x[i] == x[i - 1] for i in range(1, n)) / (n - 1) if n > 1 else np.nan,
        sum(x[i] == x[i - 2] for i in range(2, n)) / (n - 2) if n > 2 else np.nan,
        sum(x[i] == x[i - 3] for i in range(3, n)) / (n - 3) if n > 3 else np.nan,
        float(np.mean(revisit)),
        first_repeat,
        float(np.median(gap_norm)) if len(gap_norm) else np.nan,
        float(np.quantile(gap_norm, 0.75) - np.quantile(gap_norm, 0.25)) if len(gap_norm) else np.nan,
        float(np.mean(novelty[:tercile]) - np.mean(novelty[-tercile:])),
        len(pair_counts) / len(pairs) if pairs else np.nan,
        1.0 - len(pair_counts) / len(pairs) if pairs else np.nan,
        transition_entropy,
        conditional_entropy,
        max(run_lengths) / n,
        float(np.mean(run_lengths)) / n,
        len(triple_counts) / len(triples) if triples else np.nan,
        1.0 - len(triple_counts) / len(triples) if triples else np.nan,
        js_divergence(early, late),
    ], dtype=float)

    # T is absent when timestamps are not present. Never infer time from labels.
    aligned = []
    for value in list(times[:n]):
        try:
            aligned.append(float(value) if value is not None else np.nan)
        except (TypeError, ValueError):
            aligned.append(np.nan)
    tvals = np.asarray(aligned, dtype=float)
    valid = np.isfinite(tvals)
    t = np.full(11, np.nan, dtype=float)
    if valid.sum() >= 2:
        tv = tvals[valid]
        gaps = np.maximum(np.diff(tv), 0.0)
        log_gaps = np.log1p(gaps)
        q25, q75 = np.quantile(log_gaps, [0.25, 0.75])
        mean_gap = float(np.mean(gaps))
        std_gap = float(np.std(gaps))
        centered = log_gaps - np.mean(log_gaps)
        ac1 = (float(np.dot(centered[:-1], centered[1:]) /
                     np.dot(centered, centered))
               if len(centered) > 2 and np.dot(centered, centered) > 0 else np.nan)
        slope = (float(np.polyfit(np.linspace(0, 1, len(log_gaps)), log_gaps, 1)[0])
                 if len(log_gaps) > 1 else np.nan)
        t = np.asarray([
            float(np.median(log_gaps)), float(q75 - q25), float(np.std(log_gaps)),
            float(np.median(np.abs(log_gaps - np.median(log_gaps)))),
            float(np.mean(gaps < 1.0)), float(np.mean(gaps >= 10.0)),
            (std_gap - mean_gap) / (std_gap + mean_gap) if std_gap + mean_gap else 0.0,
            std_gap / mean_gap if mean_gap else np.nan,
            ac1, slope, float(np.mean(gaps == 0.0)),
        ], dtype=float)

    return {"B": b, "S": s, "T": t, "length": np.asarray([math.log1p(n)], dtype=float)}


def load_records() -> tuple[dict[str, list[dict]], dict]:
    # The existing adapter audits recovered CTH heads against the pinned source records.
    from research.experiments.human_agent_bst_v3.multiscale_shape import (
        load_ait_records, load_cth_full_heads,
    )

    cth, cth_audit = load_cth_full_heads()
    ait = load_ait_records()
    corpora = {"CTH": [], "AIT": [], "TraceML": []}
    for dataset, source_rows in (("CTH", cth), ("AIT", ait)):
        for source in source_rows:
            events = source["commands"][:MAX_EVENTS]
            times = source.get("timestamps", [None] * len(events))[:MAX_EVENTS]
            feat = bst_features(events, times)
            group = f"{dataset}/{source['task']}"
            src_key = None
            if dataset == "AIT":
                prefix = "A" if source["y"] else "H"
                src_key = f"{prefix}/{source['source']}"
            benchmark = source["task"].split("/")[1] if dataset == "CTH" and len(source["task"].split("/")) > 2 else source["task"]
            corpora[dataset].append({
                "dataset": dataset, "id": source["id"], "task": source["task"],
                "task_key": group, "benchmark": benchmark,
                "source_key": src_key, "label": int(source["y"]),
                "n_events": len(events), "features": feat,
            })

    frame = pd.read_parquet(DATA)
    frame = frame.loc[frame["edge_kind"].eq("version")].copy()
    trace_audit = {"raw_version_rows": int(len(frame)), "raw_trajectories": int(frame["key_id"].nunique()),
                   "missing_action_rows": 0, "eligible": 0, "excluded": []}
    for key, group in frame.groupby("key_id", sort=True):
        if group["coarse_actions"].isna().any():
            trace_audit["missing_action_rows"] += 1
            trace_audit["excluded"].append(str(key))
            continue
        roles = group["is_agent"].drop_duplicates().tolist()
        comps = group["comp"].drop_duplicates().tolist()
        scaffolds = group["group"].drop_duplicates().tolist()
        if len(roles) != 1 or len(comps) != 1 or len(scaffolds) != 1:
            raise ValueError(f"TraceML metadata inconsistent for {key}")
        events = []
        for raw in group.sort_values(["v_new", "v_old"], kind="stable")["coarse_actions"]:
            parsed = json.loads(raw)
            if not isinstance(parsed, list) or any(not isinstance(v, str) for v in parsed):
                raise ValueError(f"Invalid TraceML action set in {key}")
            events.append(tuple(sorted(set(parsed))) or ("__empty_action_set__",))
        feat = bst_features(events, [None] * len(events))
        competition = str(comps[0])
        corpora["TraceML"].append({
            "dataset": "TraceML", "id": str(key), "task": competition,
            "task_key": "TraceML/" + competition, "benchmark": competition,
            "source_key": str(scaffolds[0]) if bool(roles[0]) else None,
            "label": int(roles[0]), "n_events": min(len(events), MAX_EVENTS), "features": feat,
            "tokens": events,
        })
    trace_audit["eligible"] = len(corpora["TraceML"])
    return corpora, {"CTH_recovery": cth_audit, "TraceML": trace_audit}


def groups_to_folds(rows: list[dict], key_fn: Callable[[dict], str], n_folds: int) -> dict[str, int]:
    groups = sorted({str(key_fn(row)) for row in rows})
    return {group: idx % n_folds for idx, group in enumerate(groups)}


def sample_weights(rows: list[dict]) -> np.ndarray:
    # Equal total training weight per task and per role prevents long tasks or
    # repeated executions from dominating task-macro validation.
    counts = collections.Counter((row["task_key"], row["label"]) for row in rows)
    values = np.asarray([1.0 / counts[(row["task_key"], row["label"])] for row in rows])
    return values * (len(values) / values.sum())


def make_model(kind: str, parameter: float):
    if kind == "lr":
        return make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(C=float(parameter), class_weight="balanced", solver="liblinear",
                               max_iter=3000, random_state=SEED),
        )
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        ExtraTreesClassifier(n_estimators=300, max_depth=int(parameter), min_samples_leaf=3,
                             class_weight="balanced", n_jobs=1, random_state=SEED),
    )


def fit_scores(train: list[dict], test: list[dict], arm: str, candidate: tuple[str, float]) -> np.ndarray:
    model = make_model(*candidate)
    def vector(row: dict) -> np.ndarray:
        if arm == "length":
            return np.asarray(row["features"]["length"], dtype=float)
        return np.concatenate([np.asarray(row["features"][block], dtype=float)
                               for block in arm])
    x = np.asarray([vector(row) for row in train], dtype=float)
    y = np.asarray([row["label"] for row in train], dtype=int)
    z = np.asarray([vector(row) for row in test], dtype=float)
    model.fit(x, y, **{model.steps[-1][0] + "__sample_weight": sample_weights(train)})
    return model.predict_proba(z)[:, 1]


def grouped_metrics(rows: list[dict], scores: np.ndarray, group_key: str = "task_key") -> dict:
    labels = np.asarray([row["label"] for row in rows], dtype=int)
    pred = (scores >= 0.5).astype(int)
    per_group = []
    for group in sorted({row[group_key] for row in rows}):
        indices = [i for i, row in enumerate(rows) if row[group_key] == group]
        y = labels[indices]
        if len(np.unique(y)) < 2:
            continue
        per_group.append({
            "group": group,
            "n": len(indices),
            "human": int(np.sum(y == 0)),
            "agent": int(np.sum(y == 1)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred[indices])),
            "auroc": float(roc_auc_score(y, scores[indices])),
        })
    if not per_group:
        raise ValueError(f"No two-class groups for {group_key}")
    tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
    group_ba = np.asarray([row["balanced_accuracy"] for row in per_group], dtype=float)
    group_auc = np.asarray([row["auroc"] for row in per_group], dtype=float)
    rng = np.random.default_rng(SEED + len(rows) + len(per_group))
    draw = rng.integers(0, len(group_ba), size=(10000, len(group_ba)))
    ci = np.quantile(group_ba[draw].mean(axis=1), [0.025, 0.975]).tolist()
    return {
        "n": len(rows), "human": int(np.sum(labels == 0)), "agent": int(np.sum(labels == 1)),
        "groups": len(per_group), "task_macro_BA": float(group_ba.mean()),
        "task_macro_AUROC": float(group_auc.mean()), "task_bootstrap_95CI": ci,
        "pooled_BA": float(balanced_accuracy_score(labels, pred)),
        "pooled_AUROC": float(roc_auc_score(labels, scores)),
        "H_FPR": float(fp / (tn + fp)) if tn + fp else None,
        "A_FNR": float(fn / (fn + tp)) if fn + tp else None,
        "confusion_HA": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "per_group": per_group,
    }


def select_candidate(train: list[dict], arm: str, split_key: str, metric_key: str = "task_key") -> tuple[tuple[str, float], list[dict]]:
    fold_map = groups_to_folds(train, lambda row: row[split_key], 3)
    fold_ids = np.asarray([fold_map[str(row[split_key])] for row in train])
    candidates = []
    for kind, parameter in GRID:
        oof = np.full(len(train), np.nan, dtype=float)
        for fold in sorted(set(fold_ids)):
            fit = [row for i, row in enumerate(train) if fold_ids[i] != fold]
            hold_indices = [i for i, value in enumerate(fold_ids) if value == fold]
            hold = [train[i] for i in hold_indices]
            if len({row["label"] for row in fit}) < 2:
                raise ValueError("Inner training split lost a label")
            oof[hold_indices] = fit_scores(fit, hold, arm, (kind, parameter))
        if not np.isfinite(oof).all():
            raise AssertionError("Incomplete inner OOF predictions")
        result = grouped_metrics(train, oof, metric_key)
        candidates.append({"model": kind, "parameter": parameter,
                           "inner_task_macro_BA": result["task_macro_BA"],
                           "inner_groups": result["groups"]})
    best = max(candidates, key=lambda item: (item["inner_task_macro_BA"],
                                               item["model"] == "lr", -float(item["parameter"])))
    return (best["model"], float(best["parameter"])), candidates


def nested_evaluation(rows: list[dict], arms: list[str], split_key: str,
                      n_outer: int, label: str, metric_key: str = "task_key") -> tuple[list[dict], dict]:
    fold_map = groups_to_folds(rows, lambda row: row[split_key], n_outer)
    fold_ids = np.asarray([fold_map[str(row[split_key])] for row in rows])
    output = []
    selections = []
    for arm in arms:
        for fold in sorted(set(fold_ids)):
            train = [row for i, row in enumerate(rows) if fold_ids[i] != fold]
            test = [row for i, row in enumerate(rows) if fold_ids[i] == fold]
            chosen, candidates = select_candidate(train, arm, split_key, metric_key)
            scores = fit_scores(train, test, arm, chosen)
            selections.append({"evaluation": label, "arm": arm, "fold": int(fold),
                               "selected": {"model": chosen[0], "parameter": chosen[1]},
                               "inner_candidates": candidates})
            for row, score in zip(test, scores):
                output.append({"evaluation": label, "arm": arm, "fold": int(fold),
                               "dataset": row["dataset"], "id": row["id"],
                               "task": row["task"], "task_key": row["task_key"],
                               "label": row["label"], "score_agent": float(score),
                               "prediction_agent": int(score >= 0.5), "n_events": row["n_events"]})
            print(label, "arm", arm, "fold", fold, "selected", chosen, flush=True)
    summaries = {}
    for arm in arms:
        arm_pred = [row for row in output if row["arm"] == arm]
        by_dataset = {}
        for dataset in sorted({row["dataset"] for row in arm_pred}):
            pred = [row for row in arm_pred if row["dataset"] == dataset]
            data = [row for row in rows if row["dataset"] == dataset]
            score_by_id = {row["id"]: row["score_agent"] for row in pred}
            score_vector = np.asarray([score_by_id[row["id"]] for row in data])
            by_dataset[dataset] = grouped_metrics(data, score_vector, metric_key)
        summaries[arm] = by_dataset
    return output, {"fold_map": fold_map, "selections": selections, "summary": summaries}


def source_transfer(train: list[dict], test: list[dict], arms: list[str],
                    source_split_key: str, label: str) -> tuple[list[dict], dict]:
    output = []
    summary = {}
    for arm in arms:
        chosen, candidates = select_candidate(train, arm, source_split_key)
        scores = fit_scores(train, test, arm, chosen)
        metrics = grouped_metrics(test, scores)
        summary[arm] = {"selected": {"model": chosen[0], "parameter": chosen[1]},
                        "source_candidates": candidates, "target": metrics}
        for row, score in zip(test, scores):
            output.append({"evaluation": label, "arm": arm, "dataset": row["dataset"],
                           "id": row["id"], "task": row["task"], "task_key": row["task_key"],
                           "label": row["label"], "score_agent": float(score),
                           "prediction_agent": int(score >= 0.5), "n_events": row["n_events"]})
        print(label, "arm", arm, "selected", chosen, "target_BA", metrics["task_macro_BA"], flush=True)
    return output, summary


def source_fold_evaluation(rows: list[dict], arms: list[str]) -> tuple[list[dict], dict]:
    # AIT participant/model holdout; task reuse is reported explicitly.
    pred, summary = nested_evaluation(rows, arms, "source_key", 3, "AIT_source_holdout")
    summary["interpretation"] = "Participant/model groups held out; task groups may overlap across folds."
    return pred, summary


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    started = time.monotonic()
    corpora, audit = load_records()
    summary = {"status": "exploratory; prior data and related analyses have been inspected",
               "protocol": "research/experiments/human_agent_bst_v3/universal_fingerprint/PROTOCOL.md",
               "seed": SEED, "threshold": 0.5, "feature_names": {
                   "B": ["unique_rate", "normalized_entropy", "simpson_diversity", "singleton_share",
                         "dominant_share", "frequency_cv", "median_frequency"],
                   "S": ["repeat_lag1", "repeat_lag2", "repeat_lag3", "revisit_rate",
                         "first_repeat_position", "return_gap_median_norm", "return_gap_iqr_norm",
                         "early_late_novelty_shift", "unique_transition_rate", "repeated_transition_rate",
                         "transition_entropy_norm", "conditional_transition_entropy_norm", "max_run_share",
                         "mean_run_share", "unique_trigram_rate", "repeated_trigram_rate", "early_late_jsd"],
                   "T": ["log_gap_median", "log_gap_iqr", "log_gap_sd", "log_gap_mad",
                         "subsecond_gap_rate", "long_gap_rate", "burstiness", "gap_cv",
                         "gap_acf1", "gap_trend", "zero_gap_rate"],
                   "length": ["log_event_count"],
               }, "audit": audit, "cohorts": {}}
    for dataset, rows in corpora.items():
        summary["cohorts"][dataset] = {
            "n": len(rows), "human": sum(row["label"] == 0 for row in rows),
            "agent": sum(row["label"] == 1 for row in rows),
            "tasks": len({row["task_key"] for row in rows}),
            "events_min": min(row["n_events"] for row in rows),
            "events_median": float(np.median([row["n_events"] for row in rows])),
            "events_max": max(row["n_events"] for row in rows),
            "two_role_tasks": sum(len({row["label"] for row in rows if row["task_key"] == group}) == 2
                                  for group in {row["task_key"] for row in rows}),
        }
        print("cohort", dataset, summary["cohorts"][dataset], flush=True)

    evaluations: dict[str, list[dict]] = {}
    within: dict[str, dict] = {}
    main_arms = {"CTH": ["length", "B", "S", "BS"],
                 "AIT": ["length", "B", "S", "T", "BS", "BT", "ST", "BST"],
                 "TraceML": ["length", "B", "S", "BS"]}
    for dataset, arms in main_arms.items():
        rows = corpora[dataset]
        folds = 7 if dataset == "TraceML" else 5
        key = "task_key"
        preds, result = nested_evaluation(rows, arms, key, folds,
                                          f"{dataset}_task_holdout")
        evaluations[f"{dataset}_task_holdout"] = preds
        within[dataset] = result
    ait_pred, ait_source = source_fold_evaluation(corpora["AIT"], main_arms["AIT"])
    evaluations["AIT_source_holdout"] = ait_pred

    # Benchmark-family holdout is more demanding than CTH task holdout.
    cth_pred, cth_family = nested_evaluation(corpora["CTH"], main_arms["CTH"],
                                              "benchmark", 5, "CTH_family_holdout")
    evaluations["CTH_family_holdout"] = cth_pred

    transfers: dict[str, dict] = {}
    for source, target in (("CTH", "AIT"), ("AIT", "CTH")):
        arms = [arm for arm in ("length", "B", "S", "BS")]
        pred, result = source_transfer(corpora[source], corpora[target], arms,
                                       "task_key", f"{source}_to_{target}")
        evaluations[f"{source}_to_{target}"] = pred
        transfers[f"{source}_to_{target}"] = result
    pooled_sources = corpora["CTH"] + corpora["AIT"]
    pred, result = source_transfer(pooled_sources, corpora["TraceML"],
                                  ["length", "B", "S", "BS"], "task_key",
                                  "CTH_AIT_to_TraceML")
    evaluations["CTH_AIT_to_TraceML"] = pred
    transfers["CTH_AIT_to_TraceML"] = result
    for target in ("CTH", "AIT"):
        pred, result = source_transfer(corpora["TraceML"], corpora[target],
                                      ["length", "B", "S", "BS"], "task_key",
                                      f"TraceML_to_{target}")
        evaluations[f"TraceML_to_{target}"] = pred
        transfers[f"TraceML_to_{target}"] = result

    summary["within_task_holdout"] = within
    summary["AIT_source_holdout"] = ait_source
    summary["CTH_family_holdout"] = cth_family
    summary["strict_transfer"] = transfers
    summary["elapsed_seconds"] = time.monotonic() - started
    summary["input_hashes"] = {
        "script": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "protocol": hashlib.sha256((ROOT / summary["protocol"]).read_bytes()).hexdigest(),
        "TraceML_action_parquet": hashlib.sha256(DATA.read_bytes()).hexdigest(),
    }

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    all_predictions = [row for records in evaluations.values() for row in records]
    save_csv(OUT / "outer_predictions.csv", all_predictions)
    save_csv(OUT / "source_assignments.csv", [
        {"evaluation": evaluation, "dataset": row["dataset"], "id": row["id"],
         "task": row["task"], "task_key": row["task_key"], "label": row["label"],
         "n_events": row["n_events"]}
        for evaluation, rows in ((key, corpus) for key, corpus in corpora.items())
        for row in rows
    ])
    short = {}
    for dataset, arms in within.items():
        short[dataset] = {arm: {name: round(values[name]["task_macro_BA"] * 100, 1)
                                for name in values}
                          for arm, values in arms["summary"].items()}
    print(json.dumps({"within_task_holdout_BA_percent": short,
                      "strict_transfer_BA_percent": {
                          direction: {arm: round(result["target"]["task_macro_BA"] * 100, 1)
                                      for arm, result in arms.items()}
                          for direction, arms in transfers.items()},
                      "elapsed_seconds": summary["elapsed_seconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
