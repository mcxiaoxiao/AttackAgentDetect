#!/usr/bin/env python3
"""Export a reproducible source-held-out AIT recognition explanation."""
from __future__ import annotations

import csv
import json
import math
import pathlib
import sys

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from research.experiments.behavioral_fingerprint_v2 import run_ait_recognition as recognition
from research.experiments.behavioral_fingerprint_v2.command_profile import COMMAND_PROFILE_TAXONOMY

OUT = ROOT / "research/results/behavioral_fingerprint_v2/ait_explanation"


def main():
    pilot = recognition.load_module(recognition.PILOT_PATH, "ait_explanation_pilot")
    _, rows = recognition.load_rows(pilot)
    folds = recognition.source_folds(rows)
    candidates = []
    for human in rows:
        for agent in rows:
            if (human["y"] == 0 and agent["y"] == 1
                    and human["task"] == agent["task"]
                    and folds[human["source"]] == folds[agent["source"]]
                    and min(len(human["commands"]), len(agent["commands"])) >= 8):
                candidates.append((abs(len(human["commands"]) - len(agent["commands"])),
                                   human["task"], human["id"], agent["id"], human, agent))
    if not candidates:
        raise RuntimeError("No eligible source-held-out matched pair")
    _, task, _, _, human, agent = min(candidates, key=lambda item: item[:4])
    held_out = folds[human["source"]]
    train = [row for row in rows if folds[row["source"]] != held_out]
    x_train = np.asarray([recognition.command_composition_profile(row["commands"]) for row in train])
    model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                          LogisticRegression(C=recognition.PROFILE_C, class_weight="balanced",
                                             solver="liblinear", max_iter=2000,
                                             random_state=recognition.SEED))
    model.fit(x_train, [row["y"] for row in train])
    classifier = model[-1]
    original = {}
    with (recognition.OUT / "predictions.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            if (row["dataset"] == "extended_all_eligible_min4" and row["panel"] == "source_holdout"
                    and row["method"] == "command_profile"):
                original[row["run_id"]] = float(row["score"])
    explanations = []
    for row in (human, agent):
        x = recognition.command_composition_profile(row["commands"])
        transformed = model[0].transform([x])[0]
        contributions = classifier.coef_[0] * transformed
        intercept = float(classifier.intercept_[0])
        logit = intercept + float(contributions.sum())
        probability = float(model.predict_proba([x])[0, 1])
        if not math.isclose(probability, 1 / (1 + math.exp(-logit)), abs_tol=1e-12):
            raise AssertionError("Contributions do not reconstruct probability")
        if not math.isclose(probability, original[row["id"]], abs_tol=1e-9):
            raise AssertionError("Prediction differs from saved source-held-out prediction")
        terms = [{"tool": name, "presence": int(value), "weight": float(weight),
                  "contribution": float(contribution)}
                 for name, value, weight, contribution in zip(COMMAND_PROFILE_TAXONOMY, transformed,
                                                               classifier.coef_[0], contributions)
                 if contribution != 0]
        terms.sort(key=lambda item: (-abs(item["contribution"]), item["tool"]))
        explanations.append({"run_id": row["id"], "recorded_mode": "agent" if row["y"] else "human",
                             "event_count": len(row["commands"]), "probability_agent": probability,
                             "intercept": intercept, "logit": logit, "contributions": terms})
    OUT.mkdir(parents=True, exist_ok=True)
    result = {"selection": "minimum absolute event-count difference within task and source fold; sorted IDs break ties; minimum eight events",
              "task": task, "source_fold": held_out, "training_runs": len(train),
              "runner_sha256": recognition.sha256(pathlib.Path(__file__)),
              "recognition_runner_sha256": recognition.sha256(pathlib.Path(recognition.__file__)),
              "fingerprint_sha256": recognition.sha256(ROOT / "attackagent/fingerprint_v2.py"),
              "taxonomy_sha256": recognition.sha256(ROOT / "research/experiments/behavioral_fingerprint_v2/command_profile.py"),
              "interpretation": "Contributions describe the fitted classifier on the recorded AIT labels.",
              "examples": explanations}
    (OUT / "case.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"task": task, "source_fold": held_out,
                      "examples": [{k: v for k, v in row.items() if k != "contributions"}
                                   for row in explanations]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
