#!/usr/bin/env python3
"""Round 9: fold the repertoire INTO B/S/T as one vector-valued B element.

The repertoire is not an external block: it is the B block's command-identity
element (a single high-dim, single-log, fixed-taxonomy binary vector). The rest of
B/S/T (+ default category) keeps its scalar window slots. For recognition we test
the FULL integrated fingerprint where the continuous behavioral/category slots are
standardized but the binary repertoire element is left raw (variance scaling would
amplify rare actor-specific tools). If the integrated readout matches/beats the
repertoire-alone readout and surpasses TF-IDF, the win is genuinely within B/S/T.
"""
from __future__ import annotations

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
import explore_recognition_round8 as r8  # noqa: E402

OUT = ROOT / "research/results/behavioral_fingerprint_v2/recognition_search"
SEED = R.SEED


def scores_integrated(rows, panel, mapping, C, include_cat=True):
    beh_key = "B_plus_S_plus_T_plus_Cat" if include_cat else "B_plus_S_plus_T"
    Xbeh = np.asarray([rows[i][beh_key] for i in range(len(rows))], float)
    Xrep = np.asarray([r8.presence(r["commands"]) for r in rows], float)
    out = {}
    for fold, train, test in R.partitions(rows, panel, mapping):
        if len({rows[i]["y"] for i in train}) < 2:
            continue
        imp = SimpleImputer(strategy="median", keep_empty_features=True)
        beh_tr = imp.fit_transform(Xbeh[train])
        beh_te = imp.transform(Xbeh[test])
        sc = StandardScaler().fit(beh_tr)
        Xtr = np.hstack([sc.transform(beh_tr), Xrep[train]])
        Xte = np.hstack([sc.transform(beh_te), Xrep[test]])
        model = LogisticRegression(C=C, class_weight="balanced", solver="liblinear",
                                   max_iter=2000, random_state=SEED)
        model.fit(Xtr, [rows[i]["y"] for i in train])
        for i, v in zip(test, model.predict_proba(Xte)[:, 1]):
            out[i] = float(v)
    return out


def main():
    pilot = R.load_module(R.PILOT_PATH, "ait_pilot_r9")
    raw, extended = R.load_rows(pilot)
    frozen_ids = R.cohort_ids_v1()
    by_id = {r["id"]: r for r in extended}
    frozen = [by_id[i] for i in sorted(frozen_ids) if i in by_id]
    report = []
    for cname, rows in (("extended109", extended), ("frozen89", frozen)):
        mapping = R.source_folds(rows)
        tf = r6v.scores_tfidf(rows, "source_holdout", mapping)
        tfm = r6.metrics(rows, tf)
        Xrep = np.asarray([r8.presence(r["commands"]) for r in rows], float)
        rep_only = r8.scores(rows, Xrep, "source_holdout", mapping, 0.1, False)
        rm = r6.metrics(rows, rep_only)
        print(f"[{cname} source] TFIDF={tfm['task_ba']:.4f} repOnly={rm['task_ba']:.4f}", flush=True)
        for include_cat in (True, False):
            for C in (0.03, 0.1, 0.3):
                sc = scores_integrated(rows, "source_holdout", mapping, C, include_cat)
                m = r6.metrics(rows, sc)
                pd = r6v.paired(rows, sc, tf)
                ci = pd["ci"]
                tag = f"BST{' +Cat' if include_cat else ''}+B_rep(raw)"
                report.append({"cohort": cname, "readout": tag, "C": C, **m,
                               "paired_vs_tfidf": pd})
                print(f"  {tag:24s} C={C:<5} taskBA={m['task_ba']:.4f} pooled={m['pooled_ba']:.4f} auroc={m['auroc']:.4f} "
                      f"vsTFIDF {100*pd['delta']:+.2f} [{100*ci[0]:+.2f},{100*ci[1]:+.2f}]", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "search_round9.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()