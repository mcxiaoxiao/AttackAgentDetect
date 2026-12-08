#!/usr/bin/env python3
"""Round 7: push the binary-presence profile higher with single-log repertoire stats.

Adds only fixed, interpretable, single-log quantities (no corpus fitting):
repertoire breadth, out-of-taxonomy (novel tool) usage, and category presence.
A candidate is adopted only if it improves source-holdout BA on BOTH the 109-run
and frozen-89 cohorts over plain presence, with paired CIs vs TF-IDF reported.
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


def repertoire_stats(commands):
    canon = [canonicalize_command(c) for c in commands]
    known = [c for c in canon if c in PROFILE_INDEX]
    unknown = [c for c in canon if c not in PROFILE_INDEX]
    n = len(canon) or 1
    return np.array([
        np.log1p(len(set(known))),          # repertoire breadth (known tools)
        len(unknown) / n,                   # fraction of out-of-taxonomy launches
        np.log1p(len(set(unknown))),        # novel-tool breadth
        len(set(canon)) / n,                # overall diversity ratio
    ])


def cat_presence(commands):
    cats = r6.cat_seq(commands)
    out = np.zeros(r6.NCAT)
    for c in cats:
        out[r6.CAT_IDX[c]] = 1.0
    return out


def build7(spec, commands):
    parts = [r6.cmd_vec(commands, "bin")]
    if "stats" in spec:
        parts.append(repertoire_stats(commands))
    if "catpres" in spec:
        parts.append(cat_presence(commands))
    return np.concatenate(parts)


CAND = {
    "presence (current)": [],
    "presence+stats": ["stats"],
    "presence+catpres": ["catpres"],
    "presence+stats+catpres": ["stats", "catpres"],
}


def main():
    pilot = R.load_module(R.PILOT_PATH, "ait_pilot_r7")
    raw, extended = R.load_rows(pilot)
    frozen_ids = R.cohort_ids_v1()
    by_id = {r["id"]: r for r in extended}
    frozen = [by_id[i] for i in sorted(frozen_ids) if i in by_id]
    report = []
    for cname, rows in (("extended109", extended), ("frozen89", frozen)):
        mapping = R.source_folds(rows)
        tf = r6v.scores_tfidf(rows, "source_holdout", mapping)
        tfm = r6.metrics(rows, tf)
        print(f"[{cname} source] TFIDF taskBA={tfm['task_ba']:.4f} pooled={tfm['pooled_ba']:.4f} auroc={tfm['auroc']:.4f}", flush=True)
        for name, spec in CAND.items():
            X = np.asarray([build7(spec, r["commands"]) for r in rows], float)
            sc = r6v.scores_profile(rows, X, "source_holdout", mapping, 0.1)
            m = r6.metrics(rows, sc)
            pd = r6v.paired(rows, sc, tf)
            ci = pd["ci"]
            report.append({"cohort": cname, "candidate": name, "dims": X.shape[1], **m,
                           "paired_vs_tfidf": pd})
            print(f"  {name:26s} d={X.shape[1]:<4} taskBA={m['task_ba']:.4f} pooled={m['pooled_ba']:.4f} auroc={m['auroc']:.4f} "
                  f"vsTFIDF {100*pd['delta']:+.2f} [{100*ci[0]:+.2f},{100*ci[1]:+.2f}]", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "search_round7.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()