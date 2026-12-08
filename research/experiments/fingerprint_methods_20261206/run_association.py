#!/usr/bin/env python3
"""Run paired task-held-out path-signature and PSD-metric experiments."""
from __future__ import annotations

import csv
import gzip
import json
import os
from dataclasses import dataclass
from pathlib import Path
import platform
import sys
import time

import numpy as np
import scipy
import sklearn
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from attackagent.traces import ATOM_GROUP
from research.experiments.bst_dimension_selection import evaluate as ev
from research.experiments.bst_dimension_selection.paper_config import (
    LEGACY_IDS, REJECTION_BUDGET, SCALAR_LEGACY_IDS,
)

OUT = ROOT / "research/results/fingerprint_methods_20261206/association"
SEED = 20261206
PATH_VARIANTS = ("frequency", "signature2", "signature2_only", "shuffled_signature2")
METRICS = ev.METRICS


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def safe(value):
    if isinstance(value, dict):
        return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return safe(value.tolist())
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def summary_only(result):
    return {key: value for key, value in result.items()
            if key not in ("tasks", "predictions")}


def path_features(sequence, categories, *, shuffle_seed=None):
    """Return first-level proportions and normalized antisymmetric level-2 terms."""
    seq = [x if x in categories else "<UNK>" for x in sequence]
    if shuffle_seed is not None and len(seq) > 1:
        seq = list(seq)
        np.random.default_rng(shuffle_seed).shuffle(seq)
    index = {name: i for i, name in enumerate(categories)}
    d = len(categories)
    counts = np.zeros(d, dtype=float)
    for item in seq:
        counts[index[item]] += 1
    freq = counts / len(seq) if seq else counts
    anti = []
    denom = len(seq) * (len(seq) - 1) / 2
    if denom:
        seen = np.zeros((d, d), dtype=float)
        earlier = np.zeros(d, dtype=float)
        for item in seq:
            j = index[item]
            seen[:, j] += earlier
            earlier[j] += 1
        a = seen - seen.T
        anti = [a[i, j] / denom for i in range(d) for j in range(i + 1, d)]
    else:
        anti = [0.0] * (d * (d - 1) // 2)
    return np.r_[freq, np.asarray(anti, dtype=float)]


def normalized_cosine_matrix(features, a, b):
    norms = np.linalg.norm(features, axis=1)
    unit = np.divide(features, norms[:, None], out=np.zeros_like(features),
                     where=norms[:, None] > 0)
    return np.einsum("ij,ij->i", unit[a], unit[b])


@dataclass(frozen=True)
class VariantArm(ev.Arm):
    path_variant: str = ""


class PathSplit(ev.Split):
    def __init__(self, dataset, fit, hold):
        super().__init__(dataset, fit, hold)
        train_rows = np.unique(np.r_[dataset.a[self.fit_ids], dataset.b[self.fit_ids]])
        self.path_sim = {}
        for variant, matrix in dataset.path_vectors.items():
            self.path_sim[variant] = normalized_cosine_matrix(matrix, self.a, self.b)
        self.path_observed = dataset.path_observed
        self.path_pair_observed = self.path_observed[self.a] & self.path_observed[self.b]

    def design(self, arm, *, interactions=False, compact=False, block_average=False):
        x, missing = super().design(arm, interactions=interactions, compact=compact,
                                    block_average=block_average)
        variant = getattr(arm, "path_variant", "")
        if variant:
            x = np.column_stack([x, self.path_sim[variant]])
            missing = missing | ~self.path_pair_observed
        return x, missing


class MetricSplit(ev.Split):
    """Replace scalar-by-scalar scores with a training-fold PSD quadratic distance."""

    def __init__(self, dataset, fit, hold):
        super().__init__(dataset, fit, hold)
        train_rows = np.unique(np.r_[dataset.a[self.fit_ids], dataset.b[self.fit_ids]])
        columns = [3 * dataset.dimension_index[item] + j
                   for item in SCALAR_LEGACY_IDS for j in range(3)]
        raw = dataset.raw[:, columns]
        self.metric_z = StandardScaler().fit_transform(
            SimpleImputer(strategy="median", keep_empty_features=True)
            .fit(raw[train_rows]).transform(raw)
        )
        self.metric_delta = self.metric_z[self.a] - self.metric_z[self.b]
        self.metric_sq = self.metric_delta ** 2
        # These retain the selected profile's pairwise and fixed auxiliary evidence.
        static = np.column_stack([self.evidence, self.pairwise_evidence["S11"], self.b_aux])
        self.metric_static = StandardScaler().fit_transform(
            SimpleImputer(strategy="median", keep_empty_features=True)
            .fit(static[:len(self.fit_ids)]).transform(static)
        )
        self.metric_cache = {}

    def predict(self, arm, learner):
        if learner not in {"psd-diagonal", "psd-rank4"}:
            return super().predict(arm, learner)
        key = (arm, learner)
        if key in self.metric_cache:
            return self.metric_cache[key]
        _, missing = super().design(arm, compact=True)
        n = len(self.fit_ids)
        y = self.dataset.y[self.fit_ids].astype(float)
        weights = np.asarray(self.weights, dtype=float)
        weights = weights / weights.sum()
        delta = self.metric_delta[:n]
        static = self.metric_static[:n]
        static_design = np.column_stack([np.ones(n), static])
        p = delta.shape[1]
        regularization = 0.05

        if learner == "psd-diagonal":
            q0 = np.full(p, 0.03)
            initial = np.r_[np.zeros(static_design.shape[1]), q0]

            def objective(theta):
                beta, q = theta[:static_design.shape[1]], theta[static_design.shape[1]:]
                logits = static_design @ beta - self.metric_sq[:n] @ q
                prob = expit(logits)
                loss = np.sum(weights * (np.logaddexp(0, logits) - y * logits))
                loss += .5 * regularization * (beta[1:] @ beta[1:] + q @ q)
                error = weights * (prob - y)
                grad_beta = static_design.T @ error
                grad_beta[1:] += regularization * beta[1:]
                grad_q = -(self.metric_sq[:n].T @ error) + regularization * q
                return loss, np.r_[grad_beta, grad_q]

            bounds = [(None, None)] * static_design.shape[1] + [(0, None)] * p
            fit = minimize(objective, initial, jac=True, method="L-BFGS-B", bounds=bounds,
                           options={"maxiter": 600, "ftol": 1e-10})
            beta, q = fit.x[:static_design.shape[1]], fit.x[static_design.shape[1]:]
            distance = self.metric_sq @ q
            parameter_count = int((q > 1e-8).sum())
        else:
            rank = 4
            rng = np.random.default_rng(SEED + int(np.sum(self.fit_ids) % 100003))
            L0 = rng.normal(0, 0.008, size=(rank, p))
            initial = np.r_[np.zeros(static_design.shape[1]), L0.ravel()]

            def objective(theta):
                beta = theta[:static_design.shape[1]]
                L = theta[static_design.shape[1]:].reshape(rank, p)
                projected = delta[:n] @ L.T
                distance_train = np.sum(projected ** 2, axis=1)
                logits = static_design @ beta - distance_train
                prob = expit(logits)
                loss = np.sum(weights * (np.logaddexp(0, logits) - y * logits))
                loss += .5 * regularization * (beta[1:] @ beta[1:] + np.sum(L * L))
                error = weights * (prob - y)
                grad_beta = static_design.T @ error
                grad_beta[1:] += regularization * beta[1:]
                grad_L = -2 * ((error[:, None] * projected).T @ delta[:n]) + regularization * L
                return loss, np.r_[grad_beta, grad_L.ravel()]

            fit = minimize(objective, initial, jac=True, method="L-BFGS-B",
                           options={"maxiter": 800, "ftol": 1e-10})
            beta = fit.x[:static_design.shape[1]]
            L = fit.x[static_design.shape[1]:].reshape(rank, p)
            projected = self.metric_delta @ L.T
            distance = np.sum(projected ** 2, axis=1)
            parameter_count = int(np.linalg.matrix_rank(L, tol=1e-6))

        logits_all = beta[0] + self.metric_static @ beta[1:] - distance
        scores = np.full(len(self.dataset.y), np.nan)
        scores[self.pair_ids] = expit(logits_all[n:])
        all_missing = np.ones(len(self.dataset.y), dtype=bool)
        all_missing[self.pair_ids] = missing[n:]
        result = (scores, all_missing)
        self.metric_cache[key] = result
        self.last_fit = {"success": bool(fit.success), "message": str(fit.message),
                         "objective": float(fit.fun), "iterations": int(fit.nit),
                         "active_metric_parameters": parameter_count}
        return result


def attach_splits(dataset, split_type):
    for fold in range(3):
        inside = np.flatnonzero(dataset.trace_folds == fold).tolist()
        outside = np.flatnonzero(dataset.trace_folds != fold).tolist()
        dataset.inner[fold] = split_type(dataset, inside, outside)
        dataset.outer[fold] = split_type(dataset, outside, inside)


def prepare_path_dataset(name):
    dataset = ev.Dataset(name)
    categories = tuple(sorted(set(ATOM_GROUP.values()))) + ("<UNK>",)
    matrix_frequency, matrix_signature, matrix_order = [], [], []
    observed = []
    for i, sequence in enumerate(dataset.action_sequences):
        full = path_features(sequence, categories)
        freq = full[:len(categories)]
        anti = full[len(categories):]
        matrix_frequency.append(freq)
        matrix_order.append(anti)
        matrix_signature.append(full)
        matrix_shuffled = path_features(sequence, categories, shuffle_seed=SEED + i)
        matrix_order.append(matrix_shuffled[len(categories):])
        observed.append(len(sequence) >= 2)
    # `signature2_only` excludes the first-level frequency coordinates.
    dataset.path_vectors = {
        "frequency": np.asarray(matrix_frequency),
        "signature2": np.asarray(matrix_signature),
        "signature2_only": np.asarray(matrix_order[:len(dataset.rows)]),
        "shuffled_signature2": np.asarray(matrix_order[len(dataset.rows):]),
    }
    dataset.path_observed = np.asarray(observed, dtype=bool)
    attach_splits(dataset, PathSplit)
    return dataset


def prepare_metric_dataset(name):
    dataset = ev.Dataset(name)
    attach_splits(dataset, MetricSplit)
    return dataset


def metrics_for(result, baseline):
    return {
        "summary": summary_only(result),
        "task_metrics": result["tasks"]["guarded"],
        "paired_vs_bst": ev.paired_intervals(result["tasks"]["guarded"],
                                               baseline["tasks"]["guarded"]),
        "fold_cutoffs": result["cutoffs"],
        "fallback_pairs": result["fallback_pairs"],
        "fallback_matched_galleries": result["fallback_matched_galleries"],
    }


def save_predictions(path, dataset, results):
    fields = ("method", "fold", "query_id", "candidate_id", "query_task", "candidate_task",
              "query_mode", "candidate_mode", "draw", "slot", "positive", "score",
              "baseline_score", "cutoff", "accepted", "fallback")
    with gzip.open(path, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields)
        for name, result in results.items():
            for fold, style, gallery, scores, missing, cutoff, base, base_cutoff in result["predictions"]:
                if style != "guarded":
                    continue
                for i, (q, c, draw, slot) in enumerate(gallery.records):
                    left, right = dataset.rows[q], dataset.rows[c]
                    score = base[i] if missing[i] else scores[i]
                    threshold = base_cutoff if missing[i] else cutoff
                    w.writerow((name, fold, left["id"], right["id"], left["task"], right["task"],
                                left["mode"], right["mode"], draw, slot, int(slot == 0),
                                float(score), float(base[i]), float(threshold),
                                int(score >= threshold), int(missing[i])))


def run_path(name):
    dataset = prepare_path_dataset(name)
    base_arm = dataset.arm(LEGACY_IDS)
    baseline = dataset.evaluate(base_arm, repetitions=100, learner="compact-auto", retain=True,
                                rejection_budget=REJECTION_BUDGET, reference_learner="cosine",
                                include_legacy=False)
    variants = {}
    for variant in PATH_VARIANTS:
        arm = VariantArm(base_arm.ids, base_arm.b_aux, base_arm.overlap,
                         base_arm.length_presence, variant)
        variants[variant] = dataset.evaluate(
            arm, repetitions=100, learner="compact-auto", retain=True,
            rejection_budget=REJECTION_BUDGET, reference_learner="cosine",
            include_legacy=False)
        print(f"{name.upper()} path {variant}: "
              f"Hit@1={variants[variant]['guarded']['hit1']*100:.2f}% "
              f"BA={variants[variant]['guarded']['ba']*100:.2f}%", flush=True)
    return dataset, baseline, variants


def run_metric(name):
    dataset = prepare_metric_dataset(name)
    base_arm = dataset.arm(LEGACY_IDS)
    baseline = dataset.evaluate(base_arm, repetitions=100, learner="compact-auto", retain=True,
                                rejection_budget=REJECTION_BUDGET, reference_learner="cosine",
                                include_legacy=False)
    variants = {}
    for learner in ("psd-diagonal", "psd-rank4"):
        variants[learner] = dataset.evaluate(
            base_arm, repetitions=100, learner=learner, retain=True,
            rejection_budget=REJECTION_BUDGET, reference_learner="cosine",
            include_legacy=False)
        print(f"{name.upper()} {learner}: "
              f"Hit@1={variants[learner]['guarded']['hit1']*100:.2f}% "
              f"BA={variants[learner]['guarded']['ba']*100:.2f}%", flush=True)
    return dataset, baseline, variants


def main():
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    result = {"provenance": {
        "seed": SEED, "python": sys.version, "platform": platform.platform(),
        "numpy": np.__version__, "scipy": scipy.__version__, "scikit_learn": sklearn.__version__,
        "rejection_budget": REJECTION_BUDGET, "outer_gallery_draws": 100,
        "profile_legacy_ids": LEGACY_IDS,
        "path_definition": "normalized category proportions plus upper-triangle antisymmetric second-level counts; denominator n choose 2",
        "metric_definition": "PSD M=L^T L on the 39 training-standardized pooled scalar summaries; rank-4 factor or nonnegative diagonal; logistic pair score retains command, trigram, and B auxiliary evidence",
        "leakage_controls": "trace imputation/scaling, learned PSD parameters, pair classifier, regularization selection, and cutoff calibration use training-task folds only",
    }, "datasets": {}}
    for name in ("cth", "ait"):
        path_ds, path_base, path_variants = run_path(name)
        path_rows = {"baseline": summary_only(path_base), "methods": {},
                     "task_metrics": {"baseline": path_base["tasks"]["guarded"]}}
        path_results = {"baseline": path_base}
        for key, value in path_variants.items():
            path_rows["methods"][key] = metrics_for(value, path_base)
            path_rows["task_metrics"][key] = value["tasks"]["guarded"]
            path_results[key] = value
        save_predictions(OUT / f"{name}_path_predictions.csv.gz", path_ds, path_results)

        metric_ds, metric_base, metric_variants = run_metric(name)
        metric_rows = {"baseline": summary_only(metric_base), "methods": {},
                       "task_metrics": {"baseline": metric_base["tasks"]["guarded"]}}
        metric_results = {"baseline": metric_base}
        for key, value in metric_variants.items():
            metric_rows["methods"][key] = metrics_for(value, metric_base)
            metric_rows["task_metrics"][key] = value["tasks"]["guarded"]
            metric_results[key] = value
        save_predictions(OUT / f"{name}_metric_predictions.csv.gz", metric_ds, metric_results)
        result["datasets"][name] = {"path_signatures": path_rows, "psd_metric": metric_rows}
        write_json(OUT / "association_results.partial.json", result)
    result["provenance"]["elapsed_seconds"] = time.time() - started
    write_json(OUT / "association_results.json", result)
    (OUT / "association_results.partial.json").unlink(missing_ok=True)
    print(f"Association exploration completed in {time.time()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
