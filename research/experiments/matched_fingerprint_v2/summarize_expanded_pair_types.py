#!/usr/bin/env python3
"""Reaggregate the frozen expanded-ablation predictions by H/H, H/A, and A/A.

This is a post-hoc summary under the historical same-task label. It does not
refit models or alter candidates, scores, thresholds, or fallback decisions.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT = ROOT / "research/results/matched_fingerprint_v2/expanded_ablation_20261106/expanded_predictions.csv.gz"
DEFAULT_JSON = ROOT / "research/results/matched_fingerprint_v2/expanded_ablation_20261106/pair_type_analysis.json"
DEFAULT_TEX = ROOT / "research/paper/matched-v2-expanded-pair-types.tex"

SEED = 20261106
BOOTSTRAPS = 10_000
PAIR_TYPES = ("HH", "HA", "AA")
DATASET_ORDER = ("cth", "ait")
LEARNER_ORDER = {"cth": ("svm", "tree", "xgb"), "ait": ("xgb",)}
ARM_ORDER = {
    "cth": ("E", "E+B", "E+S", "E+B+S"),
    "ait": ("E", "E+B", "E+S", "E+T", "E+B+S", "E+B+T",
            "E+S+T", "E+B+S+T1--T6"),
}
EXPECTED_FRACTIONS = {
    "cth": {
        "HH": (0.0, 0.25, 0.5, 0.75),
        "HA": (0.25, 0.5, 0.75),
        "AA": (0.25, 0.5, 0.75, 1.0),
    },
    "ait": {kind: (-1.0,) for kind in PAIR_TYPES},
}
PAIR_ID_FIELDS = ("fold", "pair_id", "replicate")
PAIR_METADATA_FIELDS = (
    "fraction", "query_id", "candidate_id", "query_task", "candidate_task",
    "query_mode", "candidate_mode", "pair_type", "same_task",
    "candidate_position",
)
MODULUS = 1 << 256


def role_pair(query_mode: str, candidate_mode: str) -> str:
    q = query_mode.lower()
    c = candidate_mode.lower()
    if q == c == "human":
        return "HH"
    if q == c == "agent":
        return "AA"
    if {q, c} == {"human", "agent"}:
        return "HA"
    raise ValueError(f"unexpected role pair: {query_mode!r}, {candidate_mode!r}")


def row_identity(row: dict[str, str]) -> tuple[str, ...]:
    return tuple(row[name] for name in PAIR_ID_FIELDS)


def row_metadata(row: dict[str, str]) -> tuple[str, ...]:
    return tuple(row[name] for name in PAIR_METADATA_FIELDS)


def identity_hash(identity: tuple[str, ...]) -> int:
    payload = json.dumps(identity, ensure_ascii=False, separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest(), "big")


class Fingerprint:
    """Order-independent multiset check for the frozen pair identities."""

    def __init__(self) -> None:
        self.count = 0
        self.total = 0
        self.xor = 0

    def add(self, identity: tuple[str, ...]) -> None:
        value = identity_hash(identity)
        self.count += 1
        self.total = (self.total + value) % MODULUS
        self.xor ^= value


def iter_relevant_rows(path: Path):
    with gzip.open(path, "rt", newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["dataset"] in DATASET_ORDER:
                yield row


def read_frozen_baselines(path: Path) -> tuple[dict, dict]:
    """Load E pair identities and metadata for exact arm-alignment checks."""
    baseline: dict[tuple[str, str], dict[tuple[str, ...], tuple[str, ...]]] = {}
    fingerprints: dict[tuple[str, str], Fingerprint] = {}
    for row in iter_relevant_rows(path):
        if row["arm"] != "E":
            continue
        group = (row["dataset"], row["learner"])
        bucket = baseline.setdefault(group, {})
        identity = row_identity(row)
        if identity in bucket:
            raise ValueError(f"duplicate E pair identity for {group}: {identity}")
        bucket[identity] = row_metadata(row)
        fingerprints.setdefault(group, Fingerprint()).add(identity)
    for dataset in DATASET_ORDER:
        for learner in LEARNER_ORDER[dataset]:
            group = (dataset, learner)
            if not baseline.get(group):
                raise ValueError(f"missing E predictions for {group}")
    return baseline, fingerprints


def verify_and_aggregate(path: Path, baseline: dict, baseline_fingerprints: dict):
    counters: dict[tuple, list[int]] = {}
    fingerprints: dict[tuple[str, str, str], Fingerprint] = {}
    counts: dict[tuple[str, str, str], int] = defaultdict(int)
    expected_groups = {
        (dataset, learner, arm)
        for dataset in DATASET_ORDER
        for learner in LEARNER_ORDER[dataset]
        for arm in ARM_ORDER[dataset]
    }

    for row in iter_relevant_rows(path):
        dataset = row["dataset"]
        learner = row["learner"]
        arm = row["arm"]
        if learner not in LEARNER_ORDER[dataset] or arm not in ARM_ORDER[dataset]:
            raise ValueError(f"unexpected dataset/learner/arm: {dataset}/{learner}/{arm}")

        group = (dataset, learner)
        identity = row_identity(row)
        reference = baseline[group].get(identity)
        if reference is None:
            raise ValueError(f"{dataset}/{learner}/{arm} has an unmatched pair: {identity}")
        if row_metadata(row) != reference:
            raise ValueError(
                f"{dataset}/{learner}/{arm} changed candidate identity or label: {identity}"
            )

        same_task = int(row["same_task"])
        if same_task not in (0, 1):
            raise ValueError(f"invalid same_task value: {row['same_task']!r}")
        expected_label = int(row["query_task"] == row["candidate_task"])
        if same_task != expected_label:
            raise ValueError(f"same-task label mismatch for pair {identity}")
        expected_type = role_pair(row["query_mode"], row["candidate_mode"])
        if row["pair_type"] != expected_type:
            raise ValueError(f"pair-type mismatch for pair {identity}")
        fraction = float(row["fraction"])
        predicted = int(row["predicted_link"])
        if predicted not in (0, 1):
            raise ValueError(f"invalid predicted_link for pair {identity}")

        arm_group = (dataset, learner, arm)
        fingerprints.setdefault(arm_group, Fingerprint()).add(identity)
        counts[arm_group] += 1

        # pos, TP, neg, FP. Under this historical target, same-task HA pairs
        # are positive just like same-task HH and AA pairs.
        key = (dataset, learner, arm, row["query_task"], fraction, expected_type)
        cell = counters.setdefault(key, [0, 0, 0, 0])
        if same_task:
            cell[0] += 1
            cell[1] += predicted
        else:
            cell[2] += 1
            cell[3] += predicted

    for dataset in DATASET_ORDER:
        for learner in LEARNER_ORDER[dataset]:
            baseline_group = (dataset, learner)
            expected_count = len(baseline[baseline_group])
            expected_fingerprint = baseline_fingerprints[baseline_group]
            for arm in ARM_ORDER[dataset]:
                arm_group = (dataset, learner, arm)
                if arm_group not in fingerprints:
                    raise ValueError(f"missing arm predictions: {arm_group}")
                actual = fingerprints[arm_group]
                if actual.count != expected_count or counts[arm_group] != expected_count:
                    raise ValueError(f"row count differs from E for {arm_group}")
                if (actual.total, actual.xor) != (
                    expected_fingerprint.total, expected_fingerprint.xor
                ):
                    raise ValueError(f"pair-identity multiset differs from E for {arm_group}")

    actual_groups = set(fingerprints)
    if actual_groups != expected_groups:
        raise ValueError(f"arm inventory differs: expected {expected_groups}, got {actual_groups}")
    return counters, counts


def average_precision(labels: list[int], scores: list[float]) -> float:
    """Match sklearn average_precision_score, including grouped score ties."""
    y = np.asarray(labels, dtype=np.int8)
    values = np.asarray(scores, dtype=float)
    positives = int(y.sum())
    if positives <= 0:
        raise ValueError("pair AP requires at least one positive candidate")
    order = np.argsort(-values, kind="mergesort")
    y = y[order]
    values = values[order]
    ends = np.flatnonzero(np.r_[values[1:] != values[:-1], True])
    true_positives = np.cumsum(y)[ends]
    precision = true_positives / (ends + 1)
    recall_increments = np.diff(np.r_[0.0, true_positives / positives])
    return float(np.sum(recall_increments * precision))


def collect_ranking_cells(path: Path) -> dict:
    """Group frozen four-candidate galleries by the role type of their positive."""
    cells: dict[tuple, dict] = {}
    active_key = None
    gallery: list[dict[str, str]] = []

    def finish_gallery() -> None:
        nonlocal gallery
        if not gallery:
            return
        if len(gallery) != 4:
            raise ValueError(f"ranking gallery has {len(gallery)} candidates: {active_key}")
        positions = {int(row["candidate_position"]) for row in gallery}
        if positions != {0, 1, 2, 3}:
            raise ValueError(f"ranking gallery positions are incomplete: {active_key}")
        labels = [int(row["same_task"]) for row in gallery]
        if sum(labels) != 1:
            raise ValueError(f"ranking gallery must have one same-task positive: {active_key}")
        positive = gallery[labels.index(1)]
        query_mode = positive["query_mode"].lower()
        positive_pair_type = role_pair(query_mode, positive["candidate_mode"])
        if any(row["query_task"] != positive["query_task"]
               or row["query_mode"].lower() != query_mode
               for row in gallery):
            raise ValueError(f"query metadata differs within ranking gallery: {active_key}")
        scores = [float(row["ranking_score"]) for row in gallery]
        if not all(np.isfinite(score) for score in scores):
            raise ValueError(f"non-finite ranking score in {active_key}")
        positive_score = scores[labels.index(1)]
        negative_scores = [score for score, label in zip(scores, labels) if not label]
        greater = sum(score > positive_score for score in negative_scores)
        tied = sum(score == positive_score for score in negative_scores)
        hit1 = 1.0 / (1 + tied) if greater == 0 else 0.0
        auc = float(np.mean([
            (score < positive_score) + 0.5 * (score == positive_score)
            for score in negative_scores
        ]))
        dataset, learner, arm, _fold, fraction, _replicate, _query_id, task = active_key
        key = (dataset, learner, arm, task, fraction, positive_pair_type)
        cell = cells.setdefault(key, {
            "hit1_sum": 0.0, "gallery_auc_sum": 0.0, "galleries": 0,
            "labels": [], "scores": [],
        })
        cell["hit1_sum"] += hit1
        cell["gallery_auc_sum"] += auc
        cell["galleries"] += 1
        cell["labels"].extend(labels)
        cell["scores"].extend(scores)
        gallery = []

    for row in iter_relevant_rows(path):
        key = (
            row["dataset"], row["learner"], row["arm"], row["fold"],
            float(row["fraction"]), row["replicate"], row["query_id"], row["query_task"],
        )
        if key != active_key:
            finish_gallery()
            active_key = key
        gallery.append(row)
        if len(gallery) > 4:
            raise ValueError(f"ranking gallery has more than four rows: {active_key}")
    finish_gallery()
    return cells


def cell_metrics(counts: list[int]) -> tuple[float, float, float]:
    positives, true_positives, negatives, false_positives = counts
    if positives <= 0 or negatives <= 0:
        raise ValueError("a pair-type/share cell lacks either positive or negative pairs")
    fmr = false_positives / negatives
    fsr = (positives - true_positives) / positives
    return fmr, fsr, 1.0 - (fmr + fsr) / 2.0


def make_task_metrics(counters: dict) -> tuple[dict, dict]:
    cells: dict[tuple, list[tuple[float, float, float, float]]] = defaultdict(list)
    task_pair_counts: dict[tuple, dict] = {}
    for (dataset, learner, arm, task, fraction, pair_type), counts in counters.items():
        fmr, fsr, ba = cell_metrics(counts)
        group = (dataset, learner, arm, task, pair_type)
        cells[group].append((fraction, fmr, fsr, ba))
        totals = task_pair_counts.setdefault(
            (dataset, learner, arm, pair_type), {}
        ).setdefault(task, [0, 0])
        totals[0] += counts[0]
        totals[1] += counts[2]

    task_metrics: dict = {}
    for (dataset, learner, arm, task, pair_type), entries in cells.items():
        fractions = sorted(value[0] for value in entries)
        expected = list(EXPECTED_FRACTIONS[dataset][pair_type])
        if fractions != expected:
            raise ValueError(
                f"unexpected role-share support for {dataset}/{pair_type}/{task}: "
                f"{fractions!r} != {expected!r}"
            )
        task_metrics.setdefault((dataset, learner, arm, pair_type), {})[task] = [
            float(np.mean([item[index] for item in entries]))
            for index in (1, 2, 3)
        ]
    return task_metrics, task_pair_counts


def make_ranking_task_metrics(ranking_cells: dict) -> tuple[dict, dict]:
    cells_by_task: dict[tuple, list[tuple[float, list[float]]]] = defaultdict(list)
    task_gallery_counts: dict[tuple, dict] = {}
    for (dataset, learner, arm, task, fraction, pair_type), cell in ranking_cells.items():
        metrics = [
            cell["hit1_sum"] / cell["galleries"],
            cell["gallery_auc_sum"] / cell["galleries"],
            average_precision(cell["labels"], cell["scores"]),
        ]
        group = (dataset, learner, arm, task, pair_type)
        cells_by_task[group].append((fraction, metrics))
        counts = task_gallery_counts.setdefault(
            (dataset, learner, arm, pair_type), {}
        ).setdefault(task, 0)
        task_gallery_counts[(dataset, learner, arm, pair_type)][task] = (
            counts + int(cell["galleries"])
        )

    task_metrics: dict = {}
    for (dataset, learner, arm, task, pair_type), entries in cells_by_task.items():
        fractions = sorted(item[0] for item in entries)
        expected = list(EXPECTED_FRACTIONS[dataset][pair_type])
        if fractions != expected:
            raise ValueError(
                f"unexpected ranking-share support for {dataset}/{pair_type}/{task}: "
                f"{fractions!r} != {expected!r}"
            )
        task_metrics.setdefault((dataset, learner, arm, pair_type), {})[task] = [
            float(np.mean([item[1][index] for item in entries]))
            for index in range(3)
        ]
    return task_metrics, task_gallery_counts


def paired_bootstrap(values: np.ndarray, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(BOOTSTRAPS, len(values)))
    draws = values[indices].mean(axis=1)
    bounds = np.quantile(draws, [0.025, 0.975])
    return [float(bounds[0]), float(bounds[1])]


def summarize(counters: dict, row_counts: dict, ranking_cells: dict, input_path: Path) -> dict:
    task_metrics, task_pair_counts = make_task_metrics(counters)
    ranking_task_metrics, task_gallery_counts = make_ranking_task_metrics(ranking_cells)
    result: dict = {
        "protocol": (
            "Post-hoc role-pair reaggregation of frozen expanded-ablation outer predictions; "
            "historical same-task-only target"
        ),
        "input_file": str(input_path.relative_to(ROOT)),
        "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "label_definition": {
            "positive": "query_task == candidate_task",
            "cross_mode_same_task": "positive, including HA pairs",
            "pair_type": "unordered role pair HH, HA, or AA",
            "ranking_pair_type": "role pair of the gallery's sole same-task positive candidate",
        },
        "ranking_metrics": {
            "gallery": "original four candidates retained; frozen ranking_score includes gallery-wide E fallback",
            "hit1_ties": "uniform fractional credit across tied top candidates",
            "gallery_auc_ties": "half credit for each positive-negative tie",
            "pair_ap": "average precision pooled within task, share, and positive-pair-type stratum at one positive in four candidates",
        },
        "weighting": {
            "cth": "within each task, average eligible role-share cells equally, then average tasks",
            "ait": "average within each task, then average tasks",
            "paired_contrast": "same task support for E and every arm",
        },
        "bootstrap": {
            "unit": "query task cluster",
            "draws": BOOTSTRAPS,
            "seed_base": SEED,
            "seed_schedule": "seed_base + 100000*dataset_index + 10000*learner_index + 1000*pair_type_index + 10*arm_index + metric_index",
            "interval": "two-sided 95% percentile",
        },
        "no_refit": True,
        "nyu_excluded": "The frozen NYU cohort contains AA pairs only and cannot support HH/HA strata.",
        "cohorts": {},
        "results": [],
    }

    dataset_index = {"cth": 0, "ait": 1}
    learner_index = {"svm": 0, "tree": 1, "xgb": 2}
    type_index = {kind: i for i, kind in enumerate(PAIR_TYPES)}
    for dataset in DATASET_ORDER:
        result["cohorts"][dataset] = {}
        for learner in LEARNER_ORDER[dataset]:
            arms = ARM_ORDER[dataset]
            task_count = len(task_metrics[(dataset, learner, "E", "HH")])
            result["cohorts"][dataset][learner] = {
                "n_tasks": task_count,
                "pair_decisions_per_arm": row_counts[(dataset, learner, "E")],
                "ranking_galleries_per_arm": row_counts[(dataset, learner, "E")] // 4,
                "arms": list(arms),
            }
            for pair_type in PAIR_TYPES:
                tasks = sorted(task_metrics[(dataset, learner, "E", pair_type)])
                if len(tasks) != task_count:
                    raise ValueError(f"pair-type task support differs for {dataset}/{learner}/{pair_type}")
                fractions = list(EXPECTED_FRACTIONS[dataset][pair_type])
                base_values = np.asarray(
                    [task_metrics[(dataset, learner, "E", pair_type)][task] for task in tasks],
                    dtype=float,
                )
                base_ranking_values = np.asarray(
                    [ranking_task_metrics[(dataset, learner, "E", pair_type)][task]
                     for task in tasks],
                    dtype=float,
                )
                for arm_index, arm in enumerate(arms):
                    arm_values_map = task_metrics[(dataset, learner, arm, pair_type)]
                    if sorted(arm_values_map) != tasks:
                        raise ValueError(f"task support differs for {dataset}/{learner}/{arm}/{pair_type}")
                    arm_values = np.asarray([arm_values_map[task] for task in tasks], dtype=float)
                    arm_ranking_map = ranking_task_metrics[(dataset, learner, arm, pair_type)]
                    if sorted(arm_ranking_map) != tasks:
                        raise ValueError(
                            f"ranking task support differs for {dataset}/{learner}/{arm}/{pair_type}"
                        )
                    arm_ranking_values = np.asarray(
                        [arm_ranking_map[task] for task in tasks], dtype=float
                    )
                    metrics = {
                        name: float(np.mean(arm_values[:, i]))
                        for i, name in enumerate(("fmr", "fsr", "ba"))
                    }
                    denominators = {
                        "positive_pairs": int(sum(
                            task_pair_counts[(dataset, learner, arm, pair_type)][task][0]
                            for task in tasks
                        )),
                        "negative_pairs": int(sum(
                            task_pair_counts[(dataset, learner, arm, pair_type)][task][1]
                            for task in tasks
                        )),
                    }
                    ranking_metrics = {
                        name: float(np.mean(arm_ranking_values[:, i]))
                        for i, name in enumerate(("hit1", "gallery_auc", "pair_ap"))
                    }
                    ranking_denominators = {
                        "positive_galleries": int(sum(
                            task_gallery_counts[(dataset, learner, arm, pair_type)][task]
                            for task in tasks
                        )),
                        "candidate_decisions": int(4 * sum(
                            task_gallery_counts[(dataset, learner, arm, pair_type)][task]
                            for task in tasks
                        )),
                    }
                    entry = {
                        "dataset": dataset,
                        "pair_type": pair_type,
                        "learner": learner,
                        "arm": arm,
                        "n_tasks": len(tasks),
                        "fractions_averaged": fractions,
                        "metrics": metrics,
                        "denominators": denominators,
                        "ranking_metrics": ranking_metrics,
                        "ranking_denominators": ranking_denominators,
                    }
                    if arm == "E":
                        entry["contrast_vs_E"] = None
                        entry["ranking_contrast_vs_E"] = None
                    else:
                        delta = arm_values - base_values
                        contrast = {}
                        for metric_index, metric in enumerate(("fmr", "fsr", "ba")):
                            metric_seed = (
                                SEED + 100_000 * dataset_index[dataset]
                                + 10_000 * learner_index[learner]
                                + 1_000 * type_index[pair_type]
                                + 10 * arm_index + metric_index
                            )
                            contrast[metric] = {
                                "delta": float(delta[:, metric_index].mean()),
                                "ci95": paired_bootstrap(delta[:, metric_index], metric_seed),
                            }
                        entry["contrast_vs_E"] = contrast
                        ranking_delta = arm_ranking_values - base_ranking_values
                        ranking_contrast = {}
                        for metric_index, metric in enumerate(("hit1", "gallery_auc", "pair_ap")):
                            metric_seed = (
                                SEED + 100_000 * dataset_index[dataset]
                                + 10_000 * learner_index[learner]
                                + 1_000 * type_index[pair_type]
                                + 10 * arm_index + 3 + metric_index
                            )
                            ranking_contrast[metric] = {
                                "delta": float(ranking_delta[:, metric_index].mean()),
                                "ci95": paired_bootstrap(
                                    ranking_delta[:, metric_index], metric_seed
                                ),
                            }
                        entry["ranking_contrast_vs_E"] = ranking_contrast
                    result["results"].append(entry)
    return result


def percent(value: float) -> str:
    return f"{100 * value:.2f}"


def signed_interval(item: dict) -> str:
    delta = 100 * item["delta"]
    low, high = (100 * value for value in item["ci95"])
    return "$" + f"{delta:+.2f}\\;[{low:+.2f},{high:+.2f}]" + "$"


def render_latex(result: dict) -> str:
    by_key = {
        (row["dataset"], row["pair_type"], row["learner"], row["arm"]): row
        for row in result["results"]
    }
    rows = []
    for dataset in DATASET_ORDER:
        name = "CTH mixed-role gallery (17 tasks)" if dataset == "cth" else "AIT audit logs (12 tasks)"
        rows.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\textbf{{{name}}}}} \\")
        for pair_type in PAIR_TYPES:
            for learner in LEARNER_ORDER[dataset]:
                for arm in ARM_ORDER[dataset][1:]:
                    baseline = by_key[(dataset, pair_type, learner, "E")]
                    current = by_key[(dataset, pair_type, learner, arm)]
                    e_rates = (
                        percent(baseline["metrics"]["fmr"]) + " / "
                        + percent(baseline["metrics"]["fsr"])
                    )
                    arm_rates = (
                        percent(current["metrics"]["fmr"]) + " / "
                        + percent(current["metrics"]["fsr"])
                    )
                    display_arm = {
                        "E+T": "E+T1--T6",
                        "E+B+T": "E+B+T1--T6",
                        "E+S+T": "E+S+T1--T6",
                    }.get(arm, arm)
                    line = " & ".join((
                        pair_type,
                        {"svm": "RBF-SVM", "tree": "Tree", "xgb": "XGBoost"}[learner],
                        rf"\texttt{{{display_arm}}}",
                        str(current["n_tasks"]),
                        e_rates,
                        arm_rates,
                        signed_interval(current["contrast_vs_E"]["ba"]),
                    ))
                    rows.append(line + r" \\")
        if dataset == "cth":
            rows.append(r"\addlinespace[.12em]")
    body = "\n".join(rows)
    decision_table = r"""\begingroup
\scriptsize
\setlength{\tabcolsep}{2pt}
\renewcommand{\arraystretch}{1.04}
\setlength{\LTleft}{0pt plus 1fill}
\setlength{\LTright}{0pt plus 1fill}
\begin{longtable}{@{}>{\raggedright\arraybackslash}p{.48in}>{\raggedright\arraybackslash}p{.62in}>{\raggedright\arraybackslash}p{1.30in}r >{\centering\arraybackslash}p{.78in}>{\centering\arraybackslash}p{.78in}>{\centering\arraybackslash}p{1.56in}@{}}
\caption{Expanded frozen ablation by unordered Human/Agent pair type under the historical same-task-only retrieval label; all arms are contrasted with E.}
\label{tab:expanded-historical-pair-types}\\
\toprule
Pair type & Learner & Arm & Tasks & E FMR/FSR (\%) & Arm FMR/FSR (\%) & $\Delta$BA [95\% CI] (pp) \\
\midrule
\endfirsthead
\caption[]{Expanded frozen ablation by unordered Human/Agent pair type (continued).}\\
\toprule
Pair type & Learner & Arm & Tasks & E FMR/FSR (\%) & Arm FMR/FSR (\%) & $\Delta$BA [95\% CI] (pp) \\
\midrule
\endhead
\midrule
\multicolumn{7}{r}{\footnotesize Continued on next page}\\
\endfoot
\bottomrule
\endlastfoot
""" + body + r"""
\end{longtable}
\par\vspace{.12em}
\noindent\begin{minipage}{\linewidth}\footnotesize
HH, HA, and AA denote Human--Human, Human--Agent, and Agent--Agent trace pairs. Under this historical target, every same-task pair is positive, including cross-mode HA pairs. FMR and FSR are task-macro percentages: CTH first averages the eligible fixed Agent-share cells within each task (HH: 0--75\%; HA: 25--75\%; AA: 25--100\%), while AIT has one share. $\Delta$BA is arm minus E using paired task-cluster bootstrap intervals (10{,}000 draws; seed base 20261106). Repeated pair decisions are not independent samples. This is a post-hoc reaggregation of frozen predictions; models, candidate identities, scores, thresholds, and fallback decisions were not rerun. NYU is omitted because its frozen cohort is Agent-only and provides no HH or HA stratum. Same-task is a benchmark retrieval proxy, not evidence of a shared activity, operator, or campaign.
\end{minipage}
\endgroup
"""
    ranking_rows = []
    for dataset in DATASET_ORDER:
        name = "CTH mixed-role gallery (17 tasks)" if dataset == "cth" else "AIT audit logs (12 tasks)"
        ranking_rows.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\textbf{{{name}}}}} \\")
        for pair_type in PAIR_TYPES:
            for learner in LEARNER_ORDER[dataset]:
                for arm in ARM_ORDER[dataset][1:]:
                    baseline = by_key[(dataset, pair_type, learner, "E")]
                    current = by_key[(dataset, pair_type, learner, arm)]
                    deltas = [
                        f"{100 * current['ranking_contrast_vs_E'][metric]['delta']:+.2f}"
                        for metric in ("hit1", "gallery_auc", "pair_ap")
                    ]
                    display_arm = {
                        "E+T": "E+T1--T6",
                        "E+B+T": "E+B+T1--T6",
                        "E+S+T": "E+S+T1--T6",
                    }.get(arm, arm)
                    line = " & ".join((
                        pair_type,
                        {"svm": "RBF-SVM", "tree": "Tree", "xgb": "XGBoost"}[learner],
                        rf"\texttt{{{display_arm}}}",
                        str(current["n_tasks"]),
                        *deltas,
                    ))
                    ranking_rows.append(line + r" \\")
        if dataset == "cth":
            ranking_rows.append(r"\addlinespace[.12em]")
    ranking_body = "\n".join(ranking_rows)
    ranking_table = r"""\begingroup
\scriptsize
\setlength{\tabcolsep}{2pt}
\renewcommand{\arraystretch}{1.04}
\setlength{\LTleft}{0pt plus 1fill}
\setlength{\LTright}{0pt plus 1fill}
\begin{longtable}{@{}>{\raggedright\arraybackslash}p{.56in}>{\raggedright\arraybackslash}p{.68in}>{\raggedright\arraybackslash}p{1.30in}r >{\centering\arraybackslash}p{.88in}>{\centering\arraybackslash}p{1.02in}>{\centering\arraybackslash}p{.92in}@{}}
\caption{Candidate ranking changes by the unordered role type of each gallery's same-task positive, under the historical same-task-only target.}
\label{tab:expanded-historical-ranking-by-type}\\
\toprule
Positive type & Learner & Arm & Tasks & $\Delta$Hit@1 (pp) & $\Delta$AUC (pp) & $\Delta$AP (pp) \\
\midrule
\endfirsthead
\caption[]{Candidate ranking changes by the role type of the same-task positive (continued).}\\
\toprule
Positive type & Learner & Arm & Tasks & $\Delta$Hit@1 (pp) & $\Delta$AUC (pp) & $\Delta$AP (pp) \\
\midrule
\endhead
\midrule
\multicolumn{7}{r}{\footnotesize Continued on next page}\\
\endfoot
\bottomrule
\endlastfoot
""" + ranking_body + r"""
\end{longtable}
\par\vspace{.12em}
\noindent\begin{minipage}{\linewidth}\footnotesize
Positive type is the unordered query/positive-candidate role pair: HH, HA, or AA. All four candidates remain in every gallery. Each cell is the arm-minus-E task-macro percentage-point change in Hit@1, gallery AUC, or pair AP. Hit@1 gives tied top candidates uniform fractional credit, gallery AUC gives half credit for score ties, and pair AP is pooled within each task, role share, and positive type at the frozen one-in-four prevalence. CTH first averages each type's eligible role shares within task; AIT has one share. Absolute values and paired task-cluster 95\% intervals for all ranking changes are in \texttt{pair\_type\_analysis.json}. Scores retain the frozen gallery-wide E fallback rule; no model or ranking score was refit.
\end{minipage}
\endgroup
"""
    return decision_table + "\n" + ranking_table


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--json", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--tex", type=Path, default=DEFAULT_TEX)
    args = parser.parse_args()
    input_path = args.input.resolve()
    baseline, baseline_fingerprints = read_frozen_baselines(input_path)
    counters, row_counts = verify_and_aggregate(input_path, baseline, baseline_fingerprints)
    ranking_cells = collect_ranking_cells(input_path)
    result = summarize(counters, row_counts, ranking_cells, input_path)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    args.tex.parent.mkdir(parents=True, exist_ok=True)
    args.tex.write_text(render_latex(result), encoding="utf-8")
    print(f"Wrote {args.json}")
    print(f"Wrote {args.tex}")
    for row in result["results"]:
        if row["arm"] == "E":
            continue
        delta = row["contrast_vs_E"]["ba"]
        print(
            row["dataset"], row["pair_type"], row["learner"], row["arm"],
            f"FMR {100 * row['metrics']['fmr']:.2f}",
            f"FSR {100 * row['metrics']['fsr']:.2f}",
            f"delta BA {100 * delta['delta']:+.2f}",
            f"[{100 * delta['ci95'][0]:+.2f}, {100 * delta['ci95'][1]:+.2f}]",
        )


if __name__ == "__main__":
    main()
