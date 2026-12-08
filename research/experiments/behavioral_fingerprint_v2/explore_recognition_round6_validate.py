#!/usr/bin/env python3
"""Round 6 validation: paired task-cluster CIs for the binary-presence winners.

Confirms that the corpus-independent binary presence profile (and its category
variant) surpass Command TF-IDF under source-group holdout on both cohorts, with
paired intervals, before integrating it as the default profile dimension.
"""
from __future__ import annotations

import collections
import json
import pathlib
import sys

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import run_ait_recognition as R  # noqa: E402
import explore_recognition_round6 as r6  # noqa: E402

OUT = ROOT / "research/results/behavioral_fingerprint_v2/recognition_search"
SEED = R.SEED


def scores_profile(rows, X, panel, mapping, C):
    scores = {}
    for fold, train, test in R.partitions(rows, panel, mapping):
        if len({rows[i]["y"] for i in train}) < 2:
            continue
        model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                              StandardScaler(),
                              LogisticRegression(C=C, class_weight="balanced",
                                                 solver="liblinear", max_iter=2000,
                                                 random_state=SEED))
        model.fit(X[train], [rows[i]["y"] for i in train])
        for i, v in zip(test, model.predict_proba(X[test])[:, 1]):
            scores[i] = float(v)
    return scores


def scores_tfidf(rows, panel, mapping):
    scores = {}
    for fold, train, test in R.partitions(rows, panel, mapping):
        p = R.predict_fold(rows, train, test, "command_tfidf")
        if p is None:
            continue
        for i, v in zip(test, p):
            scores[i] = float(v)
    return scores


def task_ba_map(rows, scores):
    by_task = collections.defaultdict(list)
    for i, s in scores.items():
        by_task[rows[i]["task"]].append((rows[i]["y"], s >= .5))
    out = {}
    for t, items in by_task.items():
        yy = np.asarray([a for a, _ in items], int)
        pp = np.asarray([b for _, b in items], bool)
        if len(set(yy)) == 2:
            out[t] = float(balanced_accuracy_score(yy, pp))
    return out


def paired(rows, cand, base):
    ca, ba = task_ba_map(rows, cand), task_ba_map(rows, base)
    common = sorted(set(ca) & set(ba))
    delta = {t: ca[t] - ba[t] for t in common}
    return {"task_count": len(common),
            "delta": float(np.mean(list(delta.values()))) if delta else None,
            "ci": R.task_bootstrap(delta, SEED + 7) if delta else [None, None]}


def main():
    pilot = R.load_module(R.PILOT_PATH, "ait_pilot_r6v")
    raw, extended = R.load_rows(pilot)
    frozen_ids = R.cohort_ids_v1()
    by_id = {r["id"]: r for r in extended}
    frozen = [by_id[i] for i in sorted(frozen_ids) if i in by_id]
    cohorts = {"extended109": extended, "frozen89": frozen}
    designs = {"cmd_bin": [("cmd", "bin")],
               "cmd_bin+cat_frac": [("cmd", "bin"), ("cat", "frac")]}
    report = []
    for cname, rows in cohorts.items():
        mapping = R.source_folds(rows)
        for panel in ("source_holdout", "task_holdout"):
            tf = scores_tfidf(rows, panel, mapping)
            tfm = r6.metrics(rows, tf)
            print(f"[{cname} {panel}] TFIDF taskBA={tfm['task_ba']:.4f} pooled={tfm['pooled_ba']:.4f} auroc={tfm['auroc']:.4f}", flush=True)
            for dname, spec in designs.items():
                X = np.asarray([r6.build(spec, r["commands"]) for r in rows], float)
                sc = scores_profile(rows, X, panel, mapping, 0.1)
                m = r6.metrics(rows, sc)
                pd = paired(rows, sc, tf)
                report.append({"cohort": cname, "panel": panel, "design": dname, **m,
                               "paired_vs_tfidf": pd})
                ci = pd["ci"]
                print(f"  {dname:18s} taskBA={m['task_ba']:.4f} pooled={m['pooled_ba']:.4f} auroc={m['auroc']:.4f} "
                      f"vsTFIDF d={100*pd['delta']:+.2f}pp [{100*ci[0]:+.2f},{100*ci[1]:+.2f}]", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "search_round6_validate.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()