#!/usr/bin/env python3
"""Build the complete same-mode CTH/AIT retrieval table from frozen predictions."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "research/results/same_mode_bst"
PAPER = ROOT / "research/paper"
OUTPUT_JSON = RESULTS / "all_learner_mode_metrics.json"
OUTPUT_TEX = PAPER / "same-mode-all-learners-results.tex"
BOOTSTRAPS = 10_000
SEED = 20261118

DATASETS = {
    "cth": {
        "label": "CTH (17 tasks; 85 traces)",
        "learners": ("svm", "tree", "xgb"),
        "arms": ("E", "B", "S", "BS"),
    },
    "ait": {
        "label": "AIT (12 tasks; 109 traces)",
        "learners": ("xgb",),
        "arms": ("E", "B", "S", "T", "BS", "BT", "ST", "BST"),
    },
}
LEARNER_LABELS = {"svm": "RBF-SVM", "tree": "Decision tree", "xgb": "XGBoost"}
ARM_LABELS = {
    "E": "E (baseline)", "B": "E+B", "S": "E+S", "T": "E+T",
    "BS": "E+B+S", "BT": "E+B+T", "ST": "E+S+T", "BST": "E+B+S+T",
}
METRICS = ("ba", "fmr", "fsr", "hit1", "gallery_auc", "pair_ap")
HIGHER_IS_BETTER = {"ba": True, "fmr": False, "fsr": False,
                    "hit1": True, "gallery_auc": True, "pair_ap": True}


def task_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    required = {
        "dataset", "target", "learner", "arm", "fold", "replicate", "query_id",
        "query_task", "candidate_id", "candidate_task", "query_mode",
        "candidate_mode", "position", "label", "score", "baseline_score",
        "predicted_link", "fallback",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"prediction file misses columns: {sorted(missing)}")

    mode = frame[frame.target.eq("mode")].copy()
    if mode.empty:
        raise ValueError("prediction file has no same-mode target rows")
    expected = (
        mode.query_task.eq(mode.candidate_task)
        & mode.query_mode.eq(mode.candidate_mode)
    ).astype(int)
    if not np.array_equal(mode.label.to_numpy(), expected.to_numpy()):
        raise ValueError("same-mode labels do not equal same-task AND same-mode")
    dataset_name = str(mode.dataset.iloc[0]).lower()
    if dataset_name not in DATASETS:
        raise ValueError(f"unsupported dataset in predictions: {dataset_name}")
    key = ["fold", "learner", "query_id", "candidate_id", "replicate", "position"]
    metadata = ["query_task", "candidate_task", "query_mode", "candidate_mode", "label"]
    for learner in sorted(mode.learner.unique()):
        baseline = mode[(mode.learner == learner) & (mode.arm == "E")]
        baseline = baseline.set_index(key).sort_index()
        for arm in DATASETS[dataset_name]["arms"]:
            current = mode[(mode.learner == learner) & (mode.arm == arm)]
            current = current.set_index(key).sort_index()
            if not current.index.equals(baseline.index):
                raise ValueError(f"{learner}/{arm}: candidate identities differ from E")
            for column in metadata:
                if not np.array_equal(current[column].to_numpy(), baseline[column].to_numpy()):
                    raise ValueError(f"{learner}/{arm}: {column} differs from E")

    regular = mode[mode.position.lt(4)].copy()
    gallery_keys = ["learner", "arm", "fold", "replicate", "query_id", "query_task"]
    regular["gallery_fallback"] = regular.groupby(
        gallery_keys, sort=False, observed=True
    ).fallback.transform("max").astype(bool)
    regular["ranking_score"] = np.where(
        regular.gallery_fallback, regular.baseline_score, regular.score
    )
    ordered = regular.sort_values(gallery_keys + ["position"], kind="stable")
    if len(ordered) % 4:
        raise ValueError("candidate rows are not divisible into four-candidate galleries")
    gallery_count = len(ordered) // 4
    labels = ordered.label.to_numpy(dtype=int).reshape(-1, 4)
    if not np.all(labels.sum(axis=1) == 1):
        raise ValueError("each four-candidate gallery must have exactly one positive")
    positions = ordered.position.to_numpy(dtype=int).reshape(-1, 4)
    if not np.all(positions == np.array([0, 1, 2, 3])):
        raise ValueError("candidate positions are incomplete or duplicated")

    scores = ordered.ranking_score.to_numpy(dtype=float).reshape(-1, 4)
    predictions = ordered.predicted_link.to_numpy(dtype=int).reshape(-1, 4)
    positive_index = labels.argmax(axis=1)
    positive = scores[np.arange(gallery_count), positive_index]
    negatives = scores[labels == 0].reshape(-1, 3)
    greater = (negatives > positive[:, None]).sum(axis=1)
    tied = (negatives == positive[:, None]).sum(axis=1)
    meta = ordered[gallery_keys].drop_duplicates().reset_index(drop=True)
    if len(meta) != gallery_count:
        raise ValueError("gallery metadata does not match the four-candidate rows")
    per_gallery = meta[["learner", "arm", "query_task"]].copy()
    negative_predictions = predictions[labels == 0].reshape(-1, 3)
    per_gallery["fmr"] = negative_predictions.mean(axis=1)
    per_gallery["fsr"] = 1 - predictions[labels == 1]
    per_gallery["ba"] = 1 - (per_gallery.fmr + per_gallery.fsr) / 2
    per_gallery["hit1"] = np.where(greater == 0, 1 / (1 + tied), 0.0)
    per_gallery["gallery_auc"] = np.mean(
        (positive[:, None] > negatives) + .5 * (positive[:, None] == negatives), axis=1
    )
    per_task = per_gallery.groupby(["learner", "arm", "query_task"], observed=True)[
        ["ba", "fmr", "fsr", "hit1", "gallery_auc"]
    ].mean()

    rank_rows = []
    for (learner, arm, task), group in regular.groupby(
            ["learner", "arm", "query_task"], sort=False, observed=True):
        rank_rows.append((learner, arm, task, float(average_precision_score(
            group.label.to_numpy(dtype=int), group.ranking_score.to_numpy(dtype=float)
        ))))
    pair_ap = pd.DataFrame(
        rank_rows, columns=["learner", "arm", "query_task", "pair_ap"]
    ).set_index(["learner", "arm", "query_task"])
    per_task = per_task.join(pair_ap, validate="one_to_one").sort_index()
    return per_task


def summarize() -> dict:
    rng = np.random.default_rng(SEED)
    output = {
        "target": "positive iff query and candidate share both task and recorded mode",
        "prediction_source": "research/results/same_mode_bst/*_predictions.csv.gz",
        "ranking": {
            "gallery_auc": "within each four-candidate gallery; half credit for score ties",
            "pair_ap": "average precision pooled within task at one positive in four candidates",
            "fallback": "if any candidate falls back, use E scores for the whole gallery",
        },
        "bootstrap": {"unit": "task", "draws": BOOTSTRAPS, "seed": SEED},
        "datasets": {},
    }

    for dataset in DATASETS:
        frame = pd.read_csv(RESULTS / f"{dataset}_predictions.csv.gz")
        values = task_metrics(frame)
        dataset_out = {}
        for learner in DATASETS[dataset]["learners"]:
            learner_values = values.xs(learner, level="learner")
            baseline = learner_values.xs("E", level="arm").sort_index()
            tasks = baseline.index
            learner_out = {}
            for arm in DATASETS[dataset]["arms"]:
                arm_values = learner_values.xs(arm, level="arm").sort_index()
                if not arm_values.index.equals(tasks):
                    raise ValueError(f"{dataset}/{learner}/{arm}: task set differs from E")
                estimate = arm_values[list(METRICS)].mean()
                delta = arm_values[list(METRICS)] - baseline[list(METRICS)]
                draws = rng.integers(0, len(tasks), size=(BOOTSTRAPS, len(tasks)))
                ci = np.quantile(delta.to_numpy()[draws].mean(axis=1), [0.025, 0.975], axis=0)
                learner_out[arm] = {
                    "tasks": len(tasks),
                    "estimate": {m: float(estimate[m]) for m in METRICS},
                    "delta_vs_e": {m: float(delta[m].mean()) for m in METRICS},
                    "delta_ci95_vs_e": {
                        m: [float(ci[0, i]), float(ci[1, i])]
                        for i, m in enumerate(METRICS)
                    },
                }
            dataset_out[learner] = learner_out
        summarize_target = frame[frame.target.eq("mode")]
        dataset_out["candidate_rows"] = int(summarize_target.position.lt(4).sum())
        dataset_out["same_task_ha_positive_rows"] = int(
            summarize_target.loc[
                summarize_target.query_mode.ne(summarize_target.candidate_mode)
                & summarize_target.query_task.eq(summarize_target.candidate_task), "label"
            ].sum()
        )
        summarize_path = RESULTS / f"{dataset}_metrics.json"
        existing = json.loads(summarize_path.read_text())
        for learner in DATASETS[dataset]["learners"]:
            for arm in DATASETS[dataset]["arms"]:
                key = f"mode:{learner}:{arm}"
                if key not in existing:
                    raise ValueError(f"{dataset}: missing analyzed metric {key}")
                record = dataset_out[learner][arm]
                for metric in ("ba", "fmr", "fsr", "hit1"):
                    analyzed = existing[key][metric]["value"]
                    if abs(record["estimate"][metric] - analyzed) > 1e-12:
                        raise ValueError(f"{dataset}/{learner}/{arm}/{metric}: analyzer mismatch")
        dataset_out["label_formula_and_candidate_identity_checks"] = "passed"
        dataset_out["BA_FMR_FSR_Hit1_match_primary_analyzer"] = "passed"
        output["datasets"][dataset.upper()] = dataset_out

    OUTPUT_JSON.write_text(json.dumps(output, indent=2) + "\n")
    return output


def color_for(delta_pp: float, higher_is_better: bool) -> str:
    if abs(delta_pp) < 1:
        return ""
    favorable = (delta_pp > 0) == higher_is_better
    kind = "AblGood" if favorable else "AblBad"
    magnitude = abs(delta_pp)
    level = "Light" if magnitude < 3 else "Mid" if magnitude < 8 else "Deep"
    return rf"\cellcolor{{{kind}{level}}}"


def cell(metric: str, record: dict, arm: str) -> str:
    estimate = 100 * record["estimate"][metric]
    if arm == "E":
        return rf"\textbf{{{estimate:.2f}}}"
    delta = 100 * record["delta_vs_e"][metric]
    change = f"({delta:+.2f})"
    color = color_for(delta, HIGHER_IS_BETTER[metric])
    return rf"{color}{estimate:.2f}{{\tiny\, {change}}}"


def write_table(results: dict) -> None:
    headers = "Learner & Feature arm & BA & FMR & FSR & Hit@1 & Gallery AUC & Pair AP " + r"\\"
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering\scriptsize",
        r"\setlength{\tabcolsep}{2.3pt}",
        r"\renewcommand{\arraystretch}{1.08}",
        r"\caption{Complete learner comparison for the current same-task, same-mode retrieval target. Each task-held-out gallery has one same-task, same-mode positive and three negatives, including the same-task cross-mode HA hard negative. CTH reports RBF-SVM, decision tree, and XGBoost; AIT reports XGBoost.}",
        r"\label{tab:same-mode-all-learners}",
        r"\begin{tabular}{@{}p{.78in}p{1.03in}rrrrrr@{}}",
        r"\toprule",
        headers,
        r"\midrule",
    ]
    for dataset_key, config in DATASETS.items():
        dataset_name = "CTH" if dataset_key == "cth" else "AIT"
        dataset_data = results["datasets"][dataset_name]
        lines.append(rf"\multicolumn{{8}}{{@{{}}l}}{{\textbf{{{config['label']}}}}} " + r"\\")
        for learner in config["learners"]:
            learner_data = dataset_data[learner]
            for index, arm in enumerate(config["arms"]):
                label = LEARNER_LABELS[learner] if index == 0 else ""
                values = [label, ARM_LABELS[arm]]
                values.extend(cell(metric, learner_data[arm], arm) for metric in METRICS)
                lines.append(" & ".join(values) + r" \\")
            if learner != config["learners"][-1]:
                lines.append(r"\addlinespace[.10em]")
        if dataset_key == "cth":
            lines.append(r"\midrule")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\smallskip{\tiny",
        r"Values are task-macro percentages; parentheses show paired percentage-point changes from E within the same dataset and learner. Same-task HA pairs are negative throughout fitting, threshold selection, and evaluation. FMR includes all negative types; FSR uses only same-task, same-mode positives. Gallery AUC is averaged within matched galleries; Pair AP is pooled within task at 25\% positive prevalence. Candidate identities are shared across arms. Whole-gallery E scores are used for ranking when any pair falls back. Paired 95\% task-cluster intervals are recorded in \texttt{research/results/same\_mode\_bst/all\_learner\_mode\_metrics.json}.}",
        r"\end{table}",
        "",
    ])
    OUTPUT_TEX.write_text("\n".join(lines))


def main() -> None:
    # Summarize each frozen, mode-target prediction file before writing the table.
    results = summarize()
    write_table(results)
    print(OUTPUT_TEX)
    print(OUTPUT_JSON)


if __name__ == "__main__":
    main()
