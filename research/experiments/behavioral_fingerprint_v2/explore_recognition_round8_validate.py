#!/usr/bin/env python3
"""Round 8 validation: paired CIs for unscaled binary presence (C=0.1).

Confirms the no-variance-scaling presence readout surpasses Command TF-IDF and the
scaled presence readout under source-group holdout on both cohorts.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import run_ait_recognition as R  # noqa: E402
import explore_recognition_round6 as r6  # noqa: E402
import explore_recognition_round6_validate as r6v  # noqa: E402
import explore_recognition_round8 as r8  # noqa: E402

OUT = ROOT / "research/results/behavioral_fingerprint_v2/recognition_search"


def main():
    pilot = R.load_module(R.PILOT_PATH, "ait_pilot_r8v")
    raw, extended = R.load_rows(pilot)
    frozen_ids = R.cohort_ids_v1()
    by_id = {r["id"]: r for r in extended}
    frozen = [by_id[i] for i in sorted(frozen_ids) if i in by_id]
    report = []
    for cname, rows in (("extended109", extended), ("frozen89", frozen)):
        mapping = R.source_folds(rows)
        X = np.asarray([r8.presence(r["commands"]) for r in rows], float)
        tf = r6v.scores_tfidf(rows, "source_holdout", mapping)
        scaled = r8.scores(rows, X, "source_holdout", mapping, 0.1, True)
        unscaled = r8.scores(rows, X, "source_holdout", mapping, 0.1, False)
        m = r6.metrics(rows, unscaled)
        pd_tf = r6v.paired(rows, unscaled, tf)
        pd_sc = r6v.paired(rows, unscaled, scaled)
        report.append({"cohort": cname, **m, "paired_vs_tfidf": pd_tf,
                       "paired_vs_scaled": pd_sc})
        print(f"[{cname} source] unscaled presence taskBA={m['task_ba']:.4f} pooled={m['pooled_ba']:.4f} auroc={m['auroc']:.4f}", flush=True)
        for label, pd in (("vsTFIDF", pd_tf), ("vsScaled", pd_sc)):
            ci = pd["ci"]
            print(f"   {label}: d={100*pd['delta']:+.2f}pp [{100*ci[0]:+.2f},{100*ci[1]:+.2f}] ntask={pd['task_count']}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "search_round8_validate.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()