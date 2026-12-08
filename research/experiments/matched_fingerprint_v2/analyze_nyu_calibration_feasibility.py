#!/usr/bin/env python3
"""Post-hoc calibration FEASIBILITY check on the frozen NYU AA predictions.

Read-only re-aggregation. No model is retrained and no frozen prediction is
modified. The question: the CTH-calibrated threshold transfers poorly to NYU
(XGB E+B/S test FMR = 25.39% vs the 10% calibration target). Does a threshold
EXIST on NYU that controls FMR <= 10% while keeping the E+B/S recall/BA advantage
over E?

IMPORTANT — this is an ORACLE feasibility upper bound, not a validated operating
point. The thresholds below are selected using NYU test labels, so any reported
gain is optimistically biased and cannot be claimed as a deployable result. A
validated operating point would require a calibration set disjoint from the 160
NYU test tasks (the current frozen design has none; its threshold was calibrated
on CTH OOF). This script only answers whether building such a split is worth it.

Metric conventions match analyze_independent_nyu_agent.py exactly:
  per task: FMR = mean(predicted_link | negative), FSR = 1 - mean(predicted_link | positive)
  BA = 1 - (FMR + FSR)/2 ; macro = equal-weight mean over the 160 task clusters.
  predicted_link = (score >= threshold).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "research/results/matched_fingerprint_v2/independent_nyu_agent"
PREDICTIONS = OUT_DIR / "predictions.csv.gz"
EXPECTED_SHA = "208df72a15180c221ed63312cd3bbd0f12a592f37d58c1230bd1f4fce90adc8d"
OUT = OUT_DIR / "calibration_feasibility.json"
LEARNERS = ("xgb", "tree", "svm")
VERSIONS = ("E", "E_BS")
GRID = 20001
TARGETS = (0.10, 0.05)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class TaskCurves:
    """Per-task sorted pos/neg scores -> vectorized macro FMR/FSR over a grid."""

    def __init__(self, frame, tasks):
        self.tasks = tasks
        self.neg, self.pos = [], []
        for task in tasks:
            x = frame[frame.query_task == task]
            neg = np.sort(x.loc[x.same_task == 0, "score"].astype(float).to_numpy())
            pos = np.sort(x.loc[x.same_task == 1, "score"].astype(float).to_numpy())
            assert len(neg) and len(pos)
            self.neg.append(neg)
            self.pos.append(pos)

    def macro(self, grid):
        fmr = np.array([1 - np.searchsorted(ns, grid, "left") / len(ns)
                        for ns in self.neg]).mean(axis=0)
        fsr = np.array([np.searchsorted(ps, grid, "left") / len(ps)
                        for ps in self.pos]).mean(axis=0)
        return fmr, fsr

    def at(self, t):
        fmr = float(np.mean([1 - np.searchsorted(ns, t, "left") / len(ns)
                             for ns in self.neg]))
        fsr = float(np.mean([np.searchsorted(ps, t, "left") / len(ps)
                             for ps in self.pos]))
        return {"threshold": float(t), "fmr": fmr, "fsr": fsr,
                "recall": 1 - fsr, "ba": 1 - (fmr + fsr) / 2}


def main():
    actual = sha256(PREDICTIONS)
    assert actual == EXPECTED_SHA, f"frozen prediction hash mismatch: {actual}"
    frame = pd.read_csv(PREDICTIONS, compression="gzip")
    tasks = sorted(frame.query_task.unique())
    assert len(tasks) == 160
    assert frame.fallback.astype(int).sum() == 0

    result = {
        "protocol": "ORACLE calibration feasibility on frozen NYU AA predictions; "
                    "thresholds selected on test labels => upper bound, NOT validated",
        "predictions_sha256": actual,
        "test_tasks": len(tasks),
        "metric_convention": "task-macro FMR/FSR/BA identical to analyze_independent_nyu_agent.py",
        "validated_frozen_note": "The deployable frozen threshold was calibrated on CTH OOF, "
                                 "not NYU; its NYU FMR is the transfer failure reported in analysis.json.",
        "learners": {},
    }

    for learner in LEARNERS:
        curves = {}
        frozen_thr = {}
        entry = {}
        for version in VERSIONS:
            sub = frame[(frame.learner == learner) & (frame.variant == version)]
            curves[version] = TaskCurves(sub, tasks)
            frozen_thr[version] = float(sub.threshold.iloc[0])
            lo = float(sub.score.min())
            hi = float(sub.score.max())
            grid = np.linspace(lo, hi, GRID)
            fmr, fsr = curves[version].macro(grid)
            ba = 1 - (fmr + fsr) / 2
            rec = {"frozen_threshold": frozen_thr[version],
                   "frozen_metrics": curves[version].at(frozen_thr[version]),
                   "oracle_at_fmr_targets": {}}
            for target in TARGETS:
                ok = np.where(fmr <= target)[0]
                if len(ok) == 0:
                    rec["oracle_at_fmr_targets"][f"fmr<={target}"] = None
                    continue
                # smallest threshold meeting the budget => max recall subject to FMR<=target
                # (lower threshold predicts more links: recall and FMR both rise with looseness)
                idx = ok[0]
                rec["oracle_at_fmr_targets"][f"fmr<={target}"] = {
                    "threshold": float(grid[idx]), "fmr": float(fmr[idx]),
                    "fsr": float(fsr[idx]), "recall": float(1 - fsr[idx]),
                    "ba": float(ba[idx])}
            entry[version] = rec
        # matched-FMR oracle comparison E_BS vs E
        matched = {}
        for target in TARGETS:
            key = f"fmr<={target}"
            a = entry["E_BS"]["oracle_at_fmr_targets"][key]
            b = entry["E"]["oracle_at_fmr_targets"][key]
            if a and b:
                matched[key] = {
                    "delta_ba_pp": 100 * (a["ba"] - b["ba"]),
                    "delta_recall_pp": 100 * (a["recall"] - b["recall"]),
                    "e_bs_ba": a["ba"], "e_ba": b["ba"],
                    "e_bs_recall": a["recall"], "e_recall": b["recall"]}
            else:
                matched[key] = None
        entry["matched_fmr_oracle_E_BS_minus_E"] = matched
        result["learners"][learner] = entry

    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                   encoding="utf8")
    print("wrote", OUT)
    for learner in LEARNERS:
        e = result["learners"][learner]
        print(f"\n=== {learner} ===")
        for version in VERSIONS:
            fm = e[version]["frozen_metrics"]
            print(f" {version} frozen thr={e[version]['frozen_threshold']:.4f} "
                  f"FMR/FSR/BA% = {100*fm['fmr']:.2f}/{100*fm['fsr']:.2f}/{100*fm['ba']:.2f}")
            for key, v in e[version]["oracle_at_fmr_targets"].items():
                if v:
                    print(f"   oracle {key}: thr={v['threshold']:.4f} "
                          f"FMR/FSR/BA% = {100*v['fmr']:.2f}/{100*v['fsr']:.2f}/{100*v['ba']:.2f} "
                          f"recall%={100*v['recall']:.2f}")
        for key, v in e["matched_fmr_oracle_E_BS_minus_E"].items():
            if v:
                print(f"   matched {key}: ΔBA={v['delta_ba_pp']:+.2f}pp "
                      f"Δrecall={v['delta_recall_pp']:+.2f}pp "
                      f"(E_BS BA {100*v['e_bs_ba']:.2f} vs E {100*v['e_ba']:.2f})")


if __name__ == "__main__":
    main()