#!/usr/bin/env python3
"""Summarize paired task-cluster changes for the guarded-threshold batch."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "research/results/same_mode_bst_guarded"
METRICS = ("hit1", "ba", "fmr", "fsr", "no_match_accept")


def main():
    output = {"status": "retrospective exploratory; cohorts previously examined",
              "bootstrap": "paired task-cluster percentile interval, 10,000 draws",
              "comparisons": {}}
    for dataset in ("cth", "ait"):
        frame = pd.read_csv(RESULTS / f"{dataset}_task_metrics.csv")
        frame = frame[(frame.target == "mode") & (frame.learner == "xgb")]
        entry = {}
        for arm, reference in (("selected", "E"),
                               ("selected_guarded", "E"),
                               ("selected_guarded", "selected"),
                               ("full", "E")):
            a = frame[frame.arm == arm].set_index("query_task").sort_index()
            b = frame[frame.arm == reference].set_index("query_task").sort_index()
            if list(a.index) != list(b.index):
                raise ValueError(f"{dataset}: unmatched task sets for {arm} vs {reference}")
            rng = np.random.default_rng(20261111)
            sample = rng.integers(0, len(a), (10000, len(a)))
            comparison = {}
            for metric in METRICS:
                delta = a[metric].to_numpy() - b[metric].to_numpy()
                draws = delta[sample].mean(axis=1)
                comparison[metric] = {
                    "delta": float(delta.mean()),
                    "paired_ci95": [float(x) for x in np.quantile(draws, [.025, .975])],
                }
            entry[f"{arm}_vs_{reference}"] = comparison
        selection = json.loads((RESULTS / f"{dataset}_selection.json").read_text())
        entry["guarded_calibration"] = [
            row for row in selection["guarded_thresholds"] if row["target"] == "mode"
        ]
        output["comparisons"][dataset.upper()] = entry
    path = RESULTS / "paired_comparisons.json"
    path.write_text(json.dumps(output, indent=2) + "\n")
    print(path)


if __name__ == "__main__":
    main()
