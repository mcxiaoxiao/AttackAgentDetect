#!/usr/bin/env python3
"""Round 6: corpus-independent profile designs that aim to SURPASS Command TF-IDF.

All candidate vectors are computable from a SINGLE log with fixed, a-priori
structure (no corpus vocabulary, no IDF, no label-driven selection):
  * fine command composition over the fixed 279-name taxonomy (sublinear / binary / fraction)
  * coarse category composition over the fixed 8+1 category taxonomy
  * category-transition (adjacent category bigram) composition over the fixed 9x9 grid
Combining granularities is still a fixed-length single-log profile, so any winner
remains a genuine fingerprint dimension integrable into B/S/T.

Primary panel: source-group holdout on the 109-run cohort (unseen actor groups).
"""
from __future__ import annotations

import collections
import json
import pathlib
import sys

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import run_ait_recognition as R  # noqa: E402
from command_profile import canonicalize_command, COMMAND_PROFILE_TAXONOMY, PROFILE_INDEX, NUM_PROFILE  # noqa: E402
from command_categories import CATEGORY_LIST, categorize_command  # noqa: E402

CATS = CATEGORY_LIST + ["other"]
CAT_IDX = {c: i for i, c in enumerate(CATS)}
NCAT = len(CATS)
SEED = R.SEED
OUT = ROOT / "research/results/behavioral_fingerprint_v2/recognition_search"


def cat_seq(commands):
    out = []
    for c in commands:
        cat = categorize_command(canonicalize_command(c))
        out.append(cat if cat in CAT_IDX else "other")
    return out


def cmd_vec(commands, mode):
    cmds = [canonicalize_command(c) for c in commands]
    out = np.zeros(NUM_PROFILE)
    if not cmds:
        return out
    cnt = collections.Counter(cmds)
    for tok, n in cnt.items():
        if tok in PROFILE_INDEX:
            j = PROFILE_INDEX[tok]
            if mode == "sub":
                out[j] = 1 + np.log(n)
            elif mode == "bin":
                out[j] = 1.0
            else:
                out[j] = n / len(cmds)
    return out


def cat_vec(commands, mode):
    cats = cat_seq(commands)
    out = np.zeros(NCAT)
    if not cats:
        return out
    cnt = collections.Counter(cats)
    for tok, n in cnt.items():
        j = CAT_IDX[tok]
        out[j] = (1 + np.log(n)) if mode == "sub" else n / len(cats)
    return out


def catbig_vec(commands, mode):
    cats = cat_seq(commands)
    out = np.zeros(NCAT * NCAT)
    if len(cats) < 2:
        return out
    pairs = list(zip(cats[:-1], cats[1:]))
    cnt = collections.Counter(pairs)
    for (a, b), n in cnt.items():
        j = CAT_IDX[a] * NCAT + CAT_IDX[b]
        out[j] = (1 + np.log(n)) if mode == "sub" else n / len(pairs)
    return out


def build(mode_spec, commands):
    parts = []
    for kind, mode in mode_spec:
        if kind == "cmd":
            parts.append(cmd_vec(commands, mode))
        elif kind == "cat":
            parts.append(cat_vec(commands, mode))
        else:
            parts.append(catbig_vec(commands, mode))
    return np.concatenate(parts)


CANDIDATES = {
    "cmd_sub (current)": [("cmd", "sub")],
    "cmd_bin": [("cmd", "bin")],
    "cmd_frac": [("cmd", "frac")],
    "cat_sub": [("cat", "sub")],
    "cat_frac": [("cat", "frac")],
    "catbig_sub": [("catbig", "sub")],
    "catbig_frac": [("catbig", "frac")],
    "cat_frac+catbig_frac": [("cat", "frac"), ("catbig", "frac")],
    "cmd_sub+cat_frac": [("cmd", "sub"), ("cat", "frac")],
    "cmd_sub+catbig_frac": [("cmd", "sub"), ("catbig", "frac")],
    "cmd_bin+cat_frac": [("cmd", "bin"), ("cat", "frac")],
    "cmd_sub+cat_frac+catbig_frac": [("cmd", "sub"), ("cat", "frac"), ("catbig", "frac")],
    "cmd_bin+cat_frac+catbig_frac": [("cmd", "bin"), ("cat", "frac"), ("catbig", "frac")],
    "cmd_frac+cat_frac+catbig_frac": [("cmd", "frac"), ("cat", "frac"), ("catbig", "frac")],
}


def metrics(rows, scores):
    idx = sorted(scores)
    y = np.asarray([rows[i]["y"] for i in idx], int)
    s = np.asarray([scores[i] for i in idx], float)
    pred = s >= .5
    by_task = collections.defaultdict(list)
    for i in idx:
        by_task[rows[i]["task"]].append(i)
    tas = []
    for t, ids in by_task.items():
        yy = np.asarray([rows[i]["y"] for i in ids], int)
        pp = np.asarray([scores[i] >= .5 for i in ids], bool)
        if len(set(yy)) == 2:
            tas.append(balanced_accuracy_score(yy, pp))
    return {"task_ba": float(np.mean(tas)) if tas else None,
            "pooled_ba": float(balanced_accuracy_score(y, pred)),
            "auroc": float(roc_auc_score(y, s))}


def eval_profile(rows, X, panel, mapping, C):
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
        p = model.predict_proba(X[test])[:, 1]
        for i, v in zip(test, p):
            scores[i] = float(v)
    return metrics(rows, scores)


def eval_tfidf(rows, panel, mapping):
    scores = {}
    for fold, train, test in R.partitions(rows, panel, mapping):
        p = R.predict_fold(rows, train, test, "command_tfidf")
        if p is None:
            continue
        for i, v in zip(test, p):
            scores[i] = float(v)
    return metrics(rows, scores)


def main():
    pilot = R.load_module(R.PILOT_PATH, "ait_pilot_r6")
    raw, rows = R.load_rows(pilot)
    mapping = R.source_folds(rows)
    results = []
    for cohort_name, cohort in (("extended109", rows),):
        base = eval_tfidf(cohort, "source_holdout", mapping)
        print(f"[{cohort_name}] TFIDF source_holdout: taskBA={base['task_ba']:.4f} pooled={base['pooled_ba']:.4f} auroc={base['auroc']:.4f}", flush=True)
        for name, spec in CANDIDATES.items():
            X = np.asarray([build(spec, r["commands"]) for r in cohort], float)
            for C in (0.1, 0.3, 1.0):
                m = eval_profile(cohort, X, "source_holdout", mapping, C)
                results.append({"cohort": cohort_name, "candidate": name, "C": C,
                                "dims": X.shape[1], **m})
                print(f"  {name:32s} C={C:<4} d={X.shape[1]:<4} taskBA={m['task_ba']:.4f} pooled={m['pooled_ba']:.4f} auroc={m['auroc']:.4f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "search_round6.json").write_text(json.dumps(results, indent=2) + "\n")
    best = max(results, key=lambda r: r["task_ba"])
    print("BEST:", best["candidate"], "C=", best["C"], round(best["task_ba"], 4))


if __name__ == "__main__":
    main()