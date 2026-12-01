"""Confirm the XGBoost dimension-screen finalists with an RBF-SVM scorer."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from research.experiments.bst_dimension_selection import full_table2_rerun as experiment
from research.experiments.bst_dimension_selection.run import write_json

RESULTS = ROOT / "research/results/bst_table2_fullrerun_20261130/ait_specific"


def main():
    screened = json.loads((RESULTS / "xgb/screened_profiles.json").read_text())
    experiment.LEARNER = "svm"
    runner = experiment.Runner()
    confirmed = experiment.confirm(runner, screened[:5])
    output = {
        "learner": "svm",
        "reference_learner": "cosine",
        "reference_profiles": "xgb/screened_profiles.json",
        "candidate_count": len(confirmed),
        "confirmed_profiles": confirmed,
        "selected_profile": next((row for row in confirmed
                                   if row["passes_factorial_gates"]["all"]), None),
    }
    write_json(RESULTS / "svm_finalist_confirmation.json", output)
    print("SVM finalist:", "+".join(output["selected_profile"]["ids"])
          if output["selected_profile"] else "none passed the 100-draw gates", flush=True)


if __name__ == "__main__":
    main()
