#!/usr/bin/env python3
"""Generate the compact primary B/S/T ablation and appendix controls."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "research/results/same_mode_bst"
PAPER = ROOT / "research/paper"

CORE_ARMS = {
    "CTH": ("E", "B", "S", "BS"),
    "AIT": ("E", "B", "S", "T", "BS", "BT", "ST", "BST"),
}
CONTROL_ARMS = {
    "CTH": ("E", "C", "CBS", "WS"),
    "AIT": ("E", "C", "CBST", "WST"),
}
NAMES = {
    "E": "E", "B": "E+B", "S": "E+S", "T": "E+T", "BS": "E+B+S",
    "BT": "E+B+T", "ST": "E+S+T", "BST": "E+B+S+T",
    "C": "E+length+presence", "CBS": "E+length+presence+B+S",
    "CBST": "E+length+presence+B+S+T", "WS": "E+B$^{-}$+S",
    "WST": "E+B$^{-}$+S+T",
}
DIRECTIONS = {"hit1": True, "ba": True, "fmr": False,
              "fsr": False, "no_match_accept": False}
END_ROW = " " + "\\\\"
HEADERS = "Data & Features & Hit@1 & BA & FMR & FSR & No-match" + END_ROW


def color_value(value, baseline, higher_is_better):
    difference = value - baseline
    if abs(difference) < 1:
        return f"{value:.2f}"
    favorable = (difference > 0) == higher_is_better
    shade = "AblGood" if favorable else "AblBad"
    magnitude = abs(difference)
    level = "Light" if magnitude < 3 else "Mid" if magnitude < 8 else "Deep"
    return rf"\cellcolor{{{shade}{level}}}{value:.2f}"


def make_table(arms_by_data, caption, label, output):
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering\small",
        r"\setlength{\tabcolsep}{3.6pt}",
        r"\renewcommand{\arraystretch}{1.08}",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\begin{tabular}{@{}llrrrrr@{}}",
        r"\toprule",
        HEADERS,
        r"\midrule",
    ]
    for dataset, arms in arms_by_data.items():
        metrics = json.loads((RESULTS / f"{dataset.lower()}_metrics.json").read_text())
        baseline = metrics["mode:xgb:E"]
        for index, arm in enumerate(arms):
            row = metrics[f"mode:xgb:{arm}"]
            values = [dataset if index == 0 else "", NAMES[arm]]
            for metric, higher_is_better in DIRECTIONS.items():
                value = 100 * row[metric]["value"]
                reference = 100 * baseline[metric]["value"]
                values.append(f"{value:.2f}" if arm == "E" else
                              color_value(value, reference, higher_is_better))
            lines.append(" & ".join(values) + END_ROW)
        if dataset == "CTH":
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    output.write_text("\n".join(lines))
    return output


def main():
    primary = make_table(
        CORE_ARMS,
        "Fixed B/S/T ablation for same-task, same-mode retrieval with depth-3 XGBoost. "
        "Positive pairs share both task and recorded mode, so same-task HA pairs are negative. "
        "FMR includes all negative pair types. Task-macro rates are percentages. Green and red mark "
        "favorable and unfavorable changes relative to E; changes below one point are unshaded. "
        "T uses observed launch gaps. "
        "No-match is the share of no-match galleries with any accepted candidate.",
        "tab:same-mode-bst",
        PAPER / "same-mode-bst-results.tex",
    )
    controls = make_table(
        CONTROL_ARMS,
        "Length/presence and tool-overlap controls for same-task, same-mode retrieval. "
        "Same-task cross-mode HA pairs are negative. Rates are task-macro percentages; colors compare "
        "with E. B$^{-}$ omits tool-presence overlap.",
        "tab:same-mode-controls",
        PAPER / "same-mode-bst-controls-results.tex",
    )
    print(primary)
    print(controls)


if __name__ == "__main__":
    main()
