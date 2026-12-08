#!/usr/bin/env python3
"""Round 8: optimize the single-log presence profile's transfer, no corpus fitting.

Principled knobs only (all features remain fixed, single-log, interpretable):
  * preprocessing: StandardScaler amplifies RARE tools (low variance -> large
    scaled weight); rare tools are actor-specific noise, so test NO scaling.
  * regularization C grid for the balanced linear classifier.
  * a-priori exclusion of ubiquitous shell basics (universal across modes, so
    non-discriminative noise): domain knowledge, not label-driven selection.
  * prefix repertoire (presence within the first 16 events) added to full presence.
Adopt only if source-holdout BA improves on BOTH the 109 and frozen-89 cohorts.
"""
from __future__ import annotations

import collections
import json
import pathlib
import sys

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import run_ait_recognition as R  # noqa: E402
import explore_recognition_round6 as r6  # noqa: E402
import explore_recognition_round6_validate as r6v  # noqa: E402
from command_profile import canonicalize_command, PROFILE_INDEX, NUM_PROFILE  # noqa: E402

OUT = ROOT / "research/results/behavioral_fingerprint_v2/recognition_search"
SEED = R.SEED

# A-priori ubiquitous shell basics: universal navigation/read/session commands
# that both humans and agents use constantly -> non-discriminative noise.
UBIQUITOUS = {"ls", "pwd", "cat", "grep", "head", "tail", "echo", "clear", "exit",
              "which", "whoami", "id", "env", "printenv", "wc", "less", "more",
              "find", "file", "stat", "dirname", "basename", "man", "help",
              "cd", "dir", "dirs", "pushd", "popd", "type", "hash", "history"}
KEEP = np.array([i for i, c in enumerate(r6.COMMAND_PROFILE_TAXONOMY) if c not in UBIQUITOUS])


def presence(commands):
    return r6.cmd_vec(commands, "bin")


def presence_noubiq(commands):
    return presence(commands)[KEEP]


def presence_prefix(commands):
    full = presence(commands)
    pre = presence(commands[:16])
    return np.concatenate([full, pre])


FEATS = {"presence": presence,
         "presence_noubiq": presence_noubiq,
         "presence+prefix16": presence_prefix}


def scores(rows, X, panel, mapping, C, scale):
    out = {}
    for fold, train, test in R.partitions(rows, panel, mapping):
        if len({rows[i]["y"] for i in train}) < 2:
            continue
        steps = [SimpleImputer(strategy="median", keep_empty_features=True)]
        if scale:
            steps.append(StandardScaler())
        steps.append(LogisticRegression(C=C, class_weight="balanced", solver="liblinear",
                                        max_iter=2000, random_state=SEED))
        model = make_pipeline(*steps)
        model.fit(X[train], [rows[i]["y"] for i in train])
        for i, v in zip(test, model.predict_proba(X[test])[:, 1]):
            out[i] = float(v)
    return out


def main():
    pilot = R.load_module(R.PILOT_PATH, "ait_pilot_r8")
    raw, extended = R.load_rows(pilot)
    frozen_ids = R.cohort_ids_v1()
    by_id = {r["id"]: r for r in extended}
    frozen = [by_id[i] for i in sorted(frozen_ids) if i in by_id]
    report = []
    for cname, rows in (("extended109", extended), ("frozen89", frozen)):
        mapping = R.source_folds(rows)
        tf = r6v.scores_tfidf(rows, "source_holdout", mapping)
        tfm = r6.metrics(rows, tf)
        print(f"[{cname} source] TFIDF taskBA={tfm['task_ba']:.4f}", flush=True)
        for fname, fn in FEATS.items():
            X = np.asarray([fn(r["commands"]) for r in rows], float)
            for scale in (True, False):
                for C in (0.03, 0.1, 0.3):
                    sc = scores(rows, X, "source_holdout", mapping, C, scale)
                    m = r6.metrics(rows, sc)
                    report.append({"cohort": cname, "feat": fname, "scale": scale, "C": C,
                                   "dims": X.shape[1], **m})
                    print(f"  {fname:20s} scale={int(scale)} C={C:<5} taskBA={m['task_ba']:.4f} pooled={m['pooled_ba']:.4f} auroc={m['auroc']:.4f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "search_round8.json").write_text(json.dumps(report, indent=2) + "\n")
    # best per cohort
    for cname in ("extended109", "frozen89"):
        b = max([r for r in report if r["cohort"] == cname], key=lambda r: r["task_ba"])
        print("BEST", cname, b["feat"], "scale=", b["scale"], "C=", b["C"], round(b["task_ba"], 4))


if __name__ == "__main__":
    main()