#!/usr/bin/env python3
"""Verify candidate, label, fallback, and calibration consistency."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "research/results"
OUTPUT = RESULTS / "same_mode_bst_guarded/verification.json"
KEY = ["dataset", "fold", "target", "query_id", "candidate_id",
       "replicate", "position"]
FLOATS = ["score", "baseline_score", "threshold"]


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def main():
    report = {"status": "passed", "datasets": {}}
    for dataset in ("cth", "ait"):
        name = dataset.upper()
        folder = RESULTS / "same_mode_bst_guarded"
        frame = pd.read_csv(folder / f"{dataset}_predictions.csv.gz")
        require(frame.same_task.equals((frame.query_task == frame.candidate_task).astype(int)),
                f"{name}: same_task flags do not match task IDs")
        task_label = (frame.query_task == frame.candidate_task).astype(int)
        mode_label = task_label & (frame.query_mode == frame.candidate_mode).astype(int)
        expected = np.where(frame.target == "task", task_label, mode_label)
        require(np.array_equal(frame.label.to_numpy(), expected),
                f"{name}: target labels do not match task/mode metadata")

        manifest = json.loads((RESULTS / "same_mode_bst" / f"{dataset}_manifest.json").read_text())
        folds = manifest["folds"]
        for fold, group in frame.groupby("fold"):
            require(group.query_task.map(folds).eq(fold).all(),
                    f"{name}: query task crosses outer fold {fold}")
            require(group.candidate_task.map(folds).eq(fold).all(),
                    f"{name}: candidate task crosses outer fold {fold}")

        baseline = frame[frame.arm == "E"].set_index(KEY).sort_index()
        arms = sorted(set(frame.arm) - {"E"})
        for arm in arms:
            current = frame[frame.arm == arm].set_index(KEY).sort_index()
            require(current.index.equals(baseline.index),
                    f"{name}: candidate identities differ for E and {arm}")
            require(np.array_equal(current.label.to_numpy(), baseline.label.to_numpy()),
                    f"{name}: labels differ for E and {arm}")

        # The threshold experiment must preserve scores and ranking exactly.
        selected = frame[frame.arm == "selected"].set_index(KEY).sort_index()
        guarded = frame[frame.arm == "selected_guarded"].set_index(KEY).sort_index()
        require(selected.index.equals(guarded.index),
                f"{name}: selected and guarded candidates differ")
        require(np.allclose(selected.score, guarded.score, atol=0, rtol=0),
                f"{name}: guarded threshold changed ranking scores")

        for prior_name in ("same_mode_bst_fold_selected", "same_mode_bst_grouped"):
            prior = pd.read_csv(RESULTS / prior_name / f"{dataset}_predictions.csv.gz")
            prior = prior[(prior.target == "mode") & prior.arm.isin(["E", "full"])]
            current = frame[(frame.target == "mode") & frame.arm.isin(["E", "full"])]
            for arm in ("E", "full"):
                old = prior[prior.arm == arm].set_index(KEY).sort_index()
                new = current[current.arm == arm].set_index(KEY).sort_index()
                require(old.index.equals(new.index),
                        f"{name}: {arm} candidates changed from {prior_name}")
                for column in FLOATS + ["label", "predicted_link", "fallback"]:
                    require(np.allclose(old[column], new[column], atol=0, rtol=0),
                            f"{name}: {arm} {column} changed from {prior_name}")

        selection = json.loads((folder / f"{dataset}_selection.json").read_text())
        calibrations = {(x["fold"], x["target"]): x
                        for x in selection["guarded_thresholds"]}
        e = baseline.reset_index().set_index(KEY)
        guarded_frame = frame[frame.arm == "selected_guarded"]
        for _, row in guarded_frame.iterrows():
            calibrated = calibrations[(row.fold, row.target)]["threshold"]
            if row.fallback:
                base_row = e.loc[tuple(row[k] for k in KEY)]
                require(row.score == base_row.score and row.predicted_link == base_row.predicted_link,
                        f"{name}: E fallback differs for {row.query_id}/{row.candidate_id}")
                require(row.threshold == base_row.threshold,
                        f"{name}: E fallback threshold differs")
            else:
                require(row.threshold == calibrated,
                        f"{name}: guarded cutoff differs from inner-fold calibration")

        metrics = json.loads((folder / f"{dataset}_metrics.json").read_text())
        nm = frame[(frame.target == "mode") & (frame.position >= 4)]
        gallery_ids = ["fold", "replicate", "query_id", "query_task", "arm"]
        per_task = nm.groupby(gallery_ids).predicted_link.max().reset_index()
        computed = per_task.groupby(["arm", "query_task"]).predicted_link.mean().groupby("arm").mean()
        for arm, value in computed.items():
            expected_value = metrics[f"mode:xgb:{arm}"]["no_match_accept"]["value"]
            require(abs(value - expected_value) < 1e-12,
                    f"{name}: no-match metric does not recompute for {arm}")

        digest = hashlib.sha256((folder / f"{dataset}_predictions.csv.gz").read_bytes()).hexdigest()
        report["datasets"][name] = {
            "prediction_rows": int(len(frame)),
            "outer_folds": int(frame.fold.nunique()),
            "arms": arms,
            "guarded_fallback_rows": int(guarded_frame.fallback.sum()),
            "guarded_prediction_sha256": digest,
            "label_task_and_mode_checks": "passed",
            "candidate_identity_and_score_checks": "passed",
            "E_and_full_reproduce_prior_runs": "passed",
            "outer_task_isolation": "passed",
            "fallback_and_no_match_recomputation": "passed",
        }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")
    print(OUTPUT)


if __name__ == "__main__":
    main()
