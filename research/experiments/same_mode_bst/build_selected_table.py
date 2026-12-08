#!/usr/bin/env python3
"""Generate the concise same-mode table from the two nested-selection batches."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "research/results"
OUTPUT = ROOT / "research/paper/same-mode-selected-results.tex"

METRICS = (("hit1", True), ("ba", True), ("fmr", False),
           ("fsr", False), ("no_match_accept", False))


def color_value(value, baseline, higher_is_better):
    difference = value - baseline
    if abs(difference) < 1:
        return f"{value:.2f}"
    direction = "AblGood" if (difference > 0) == higher_is_better else "AblBad"
    magnitude = abs(difference)
    level = "Light" if magnitude < 3 else "Mid" if magnitude < 8 else "Deep"
    return rf"\cellcolor{{{direction}{level}}}{value:.2f}"


def metric_values(entry):
    return [100 * entry[metric]["value"] for metric, _ in METRICS]


def build_table():
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering\small",
        r"\setlength{\tabcolsep}{3.6pt}",
        r"\renewcommand{\arraystretch}{1.08}",
        r"\caption{Exploratory same-task, same-mode retrieval. Task-macro rates are percentages. "
        r"Same-task cross-mode HA pairs are negative. Block selection and thresholds use training "
        r"tasks only. Teal and red mark changes from E; "
        r"changes below one point are unshaded. No-match is the share of no-match galleries with any accepted candidate.}",
        r"\label{tab:same-mode-selected}",
        r"\begin{tabular}{@{}llrrrrr@{}}",
        r"\toprule",
        r"Data & Method & Hit@1 $\uparrow$ & BA $\uparrow$ & FMR $\downarrow$ & FSR $\downarrow$ & No-match $\downarrow$ \\",
        r"\midrule",
    ]
    for dataset in ("cth", "ait"):
        selected = json.loads((RESULTS / "same_mode_bst_fold_selected" / f"{dataset}_metrics.json").read_text())
        guarded = json.loads((RESULTS / "same_mode_bst_guarded" / f"{dataset}_metrics.json").read_text())
        grouped = json.loads((RESULTS / "same_mode_bst_grouped" / f"{dataset}_metrics.json").read_text())
        base = metric_values(selected["mode:xgb:E"])
        full = metric_values(selected["mode:xgb:full"])
        for arm, expected in (("E", base), ("full", full)):
            other = metric_values(grouped[f"mode:xgb:{arm}"])
            if any(abs(a - b) > 1e-8 for a, b in zip(expected, other)):
                raise ValueError(f"{dataset}: fixed {arm} metrics differ between batches")
            other = metric_values(guarded[f"mode:xgb:{arm}"])
            if any(abs(a - b) > 1e-8 for a, b in zip(expected, other)):
                raise ValueError(f"{dataset}: fixed {arm} metrics differ in guarded batch")
        rows = (
            ("E", base),
            ("E + full B/S" if dataset == "cth" else "E + full B/S/T", full),
            ("Inner-selected blocks", metric_values(selected["mode:xgb:selected"])),
            ("Guarded threshold", metric_values(guarded["mode:xgb:selected_guarded"])),
            ("Grouped regularized", metric_values(grouped["mode:xgb:selected"])),
        )
        for index, (label, values) in enumerate(rows):
            cells = []
            for (metric, higher), value, reference in zip(METRICS, values, base):
                cells.append(f"{value:.2f}" if index == 0 else color_value(value, reference, higher))
            lines.append(" & ".join([dataset.upper() if index == 0 else "", label, *cells]) + r" \\")
        if dataset == "cth":
            lines.append(r"\midrule")
    lines.extend((r"\bottomrule", r"\end{tabular}", r"\end{table}", ""))
    return "\n".join(lines)


if __name__ == "__main__":
    OUTPUT.write_text(build_table())
    print(OUTPUT)
