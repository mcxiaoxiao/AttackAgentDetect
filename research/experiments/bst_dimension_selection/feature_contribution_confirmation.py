"""Confirm selected B/S/T additions with paired task bootstrap and LR weights."""

import hashlib
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from research.experiments.bst_dimension_selection.evaluate import (  # noqa: E402
    Arm, Dataset, NAMES, PAIRWISE_IDS, paired_intervals, reference,
)
from research.experiments.bst_dimension_selection.paper_config import (  # noqa: E402
    LEGACY_IDS, PRIMARY_LEARNER, REJECTION_BUDGET,
)
from research.experiments.bst_dimension_selection.run import write_json  # noqa: E402

OUTPUT = ROOT / "research/results/bst_selected_paper/feature_contribution_confirmation.json"
DRAWS = 100
ADDITIONS = ("B4", "B5", "S8", "T10")


def compact_feature_names(ids, b_aux=True):
    names = ["command_unigram_cosine", "action_bigram_cosine"]
    for block in "BTS":
        items = [item for item in NAMES[block] if item in ids]
        names.extend(item for item in items if item not in PAIRWISE_IDS)
        names.extend(item for item in items if item in PAIRWISE_IDS)
        if block == "B" and b_aux:
            names.extend(("log_length_difference", "mean_log_length", "command_overlap"))
    return names


def standardized_coefficients(dataset, full_result):
    """Fit the selected compact logistic model on each outer training fold."""
    ids = tuple(item for item in LEGACY_IDS if item in dataset.available)
    arm = Arm(ids, b_aux=any(item.startswith("B") for item in ids))
    names = compact_feature_names(ids, arm.b_aux)
    output = {item: [] for item in ADDITIONS if item in ids}
    regularizations = full_result["selected_regularizations"]

    for fold, c in enumerate(regularizations):
        split = dataset.outer[fold]
        x, _ = split.design(arm, compact=True)
        if x.shape[1] != len(names):
            raise ValueError(f"{dataset.name} fold {fold}: feature map mismatch")
        scaler = StandardScaler().fit(x[:len(split.fit_ids)])
        z = scaler.transform(x[:len(split.fit_ids)])
        model = LogisticRegression(C=float(c), solver="liblinear", max_iter=2000,
                                   random_state=reference.SEED)
        model.fit(z, dataset.y[split.fit_ids], sample_weight=split.weights)
        coefficients = dict(zip(names, model.coef_[0].astype(float)))
        for item in output:
            output[item].append(coefficients[item])

    return {
        item: {
            "standardized_beta_by_fold": values,
            "mean_standardized_beta": float(np.mean(values)),
            "same_sign_folds": int(max(sum(value > 0 for value in values),
                                       sum(value < 0 for value in values))),
            "outer_folds": len(values),
        }
        for item, values in output.items()
    }


def run_dataset(name):
    dataset = Dataset(name)
    selected = tuple(item for item in LEGACY_IDS if item in dataset.available)
    full = dataset.evaluate(
        dataset.arm(selected), repetitions=DRAWS, learner=PRIMARY_LEARNER,
        retain=True, include_legacy=False, rejection_budget=REJECTION_BUDGET,
        reference_learner="cosine",
    )
    result = {"selected_profile": list(selected), "full_profile": {
        "metrics": full["guarded"], "selected_regularizations": full.get("selected_regularizations"),
    }, "feature_ablation": {}, "standardized_coefficients": standardized_coefficients(dataset, full)}

    for item in ADDITIONS:
        if item not in dataset.available:
            result["feature_ablation"][item] = None
            continue
        reduced = tuple(value for value in selected if value != item)
        without = dataset.evaluate(
            dataset.arm(reduced), repetitions=DRAWS, learner=PRIMARY_LEARNER,
            retain=True, include_legacy=False, rejection_budget=REJECTION_BUDGET,
            reference_learner="cosine",
        )
        result["feature_ablation"][item] = {
            "comparison": "selected_profile_minus_profile_without_feature",
            "profile_without_feature": list(reduced),
            "paired_task_delta_and_ci95": paired_intervals(
                full["tasks"]["guarded"], without["tasks"]["guarded"]),
            "without_feature_metrics": without["guarded"],
        }
        print(name, item, {
            metric: round(result["feature_ablation"][item][
                "paired_task_delta_and_ci95"][metric]["delta"] * 100, 3)
            for metric in ("hit1", "ba")
        }, flush=True)

    return result


def main():
    output = {
        "learner": PRIMARY_LEARNER,
        "draws_per_query": DRAWS,
        "rejection_budget_fraction": REJECTION_BUDGET,
        "selected_profile": list(LEGACY_IDS),
        "additions_from_10_measurement_anchor": list(ADDITIONS),
        "ablation_definition": "For each selected addition, refit and recalibrate the full selected profile without that feature; report full minus ablated task-macro metrics.",
        "coefficient_definition": "Standardized compact-logistic coefficients from the three outer task-held-out fits; C is selected inside each training fold.",
        "datasets": {name: run_dataset(name) for name in ("cth", "ait")},
        "provenance_sha256": {
            "evaluator": hashlib.sha256((ROOT / "research/experiments/bst_dimension_selection/evaluate.py").read_bytes()).hexdigest(),
            "script": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
        "sampling_note": "The paired intervals resample task-level differences. Gallery draws reuse the existing development task folds and do not form an independent test set.",
    }
    write_json(OUTPUT, output)
    print(f"Wrote {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
