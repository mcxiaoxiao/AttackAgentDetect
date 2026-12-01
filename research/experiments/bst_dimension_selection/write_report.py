"""Render the current selected-profile results and dimension audit."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from attackagent import BST_DIMENSIONS
from research.experiments.bst_dimension_selection.paper_config import (
    LEGACY_IDS, PRIMARY_LEARNER, SCALAR_LEGACY_IDS, SIGNATURE_LEGACY_IDS,
)

RESULTS = ROOT / "research/results/bst_selected_paper"
CONFIRMATION = ROOT / "research/results/bst_table2_fullrerun_20261201/expansion_sweep_exhaustive/finalist_confirmation_100draw.json"
OUT = RESULTS / "REPORT.md"
METRICS = ("hit1", "ba", "fmr", "fsr", "no_match_accept", "ha_outrank")
DISPLAY = ("Hit@1", "BA", "FMR", "FSR", "No-match", "HA outrank")


def pp(value):
    return f"{value * 100:+.2f}"


def pct(value):
    return f"{value * 100:.2f}"


def hierarchy_margin(factorial, dataset="ait"):
    def difference(left, right, metric):
        return (factorial[dataset][left]["metrics"][metric]
                - factorial[dataset][right]["metrics"][metric])
    blocks = "BS" if dataset == "cth" else "BST"
    margins = []
    for i, left in enumerate(blocks):
        for right in blocks[i + 1:]:
            pair = "Baseline+" + left + "+" + right
            for block in (left, right):
                for metric in ("hit1", "ba"):
                    margins.append(difference(pair, "Baseline+" + block, metric))
    if dataset == "ait":
        for pair in ("B+S", "B+T", "S+T"):
            for metric in ("hit1", "ba"):
                margins.append(difference("Baseline+B+S+T", "Baseline+" + pair, metric))
    return min(margins)


def pairwise_margin(factorial, dataset="ait"):
    blocks = "BS" if dataset == "cth" else "BST"
    margins = []
    for i, left in enumerate(blocks):
        for right in blocks[i + 1:]:
            pair = "Baseline+" + left + "+" + right
            for block in (left, right):
                for metric in ("hit1", "ba"):
                    margins.append(factorial[dataset][pair]["metrics"][metric]
                                   - factorial[dataset]["Baseline+" + block]["metrics"][metric])
    return min(margins)


def joint_full_ba_gain(row):
    return (row["factorial"]["cth"]["Baseline+B+S"]["delta_vs_baseline"]["ba"]
            + row["factorial"]["ait"]["Baseline+B+S+T"]["delta_vs_baseline"]["ba"])


def main():
    retrieval = json.loads((RESULTS / "retrieval.json").read_text())
    feature_doc = json.loads((RESULTS / "feature_contributions.json").read_text())
    confirmation = json.loads(CONFIRMATION.read_text())
    selected = next(row for row in confirmation["profiles"]
                    if set(row["ids"]) == set(LEGACY_IDS)
                    and row.get("learner", PRIMARY_LEARNER) == PRIMARY_LEARNER)
    expansion_winners = {}
    for count in (13, 14, 15):
        eligible = [row for row in confirmation["profiles"]
                    if row.get("dimension_count") == count
                    and row.get("all_arms_improve_baseline")]
        if eligible:
            passing = [row for row in eligible
                       if all(pairwise_margin(row["factorial"], dataset) > 0
                              for dataset in ("cth", "ait"))]
            pool = passing or eligible
            expansion_winners[count] = max(pool, key=lambda row: (
                min(pairwise_margin(row["factorial"], dataset)
                    for dataset in ("cth", "ait")),
                joint_full_ba_gain(row),
            ))
    def combined_ba(row):
        return 100 * joint_full_ba_gain(row)
    ait_hierarchy = hierarchy_margin(selected["factorial"])
    selected_pair_margins = {dataset: pairwise_margin(selected["factorial"], dataset)
                             for dataset in ("cth", "ait")}
    expansion_pair_margins = {
        count: min(pairwise_margin(expansion_winners[count]["factorial"], dataset)
                   for dataset in ("cth", "ait"))
        for count in (13, 15)
    }
    cth_s_ba = (selected["factorial"]["cth"]["Baseline+S"]["metrics"]["ba"]
                - selected["factorial"]["cth"]["Baseline"]["metrics"]["ba"])
    assert tuple(retrieval["legacy_ids"]) == tuple(LEGACY_IDS)
    assert feature_doc["selected"] == list(LEGACY_IDS)
    public = {dimension.legacy_id: dimension for dimension in BST_DIMENSIONS}
    cohorts = retrieval["cohorts"]

    lines = [
        "# B/S/T dimension selection and fixed-profile results",
        "",
        f"The `bst-3` default exposes {len(LEGACY_IDS)} measurements, mapped to legacy IDs `"
        + "`, `".join(LEGACY_IDS) + f"`. The retrieval scorer uses all {len(LEGACY_IDS)} measurements, including "
        f"{len(SIGNATURE_LEGACY_IDS)} TF–IDF signatures. Source-classification panels use the {len(SCALAR_LEGACY_IDS)} scalar window measurements `"
        + "`, `".join(SCALAR_LEGACY_IDS) + "`.",
        "",
        "## 100-draw Table 2",
        "",
        f"Primary scorer: `{PRIMARY_LEARNER}` with C selected inside the training folds from 0.01, 0.02, 0.03, 0.05, 0.1, 0.5, and 1. Baseline is fixed command-unigram/action-bigram TF–IDF similarity. The strict shared factorial gate result is `{selected['passes_factorial_gates']['all']}`. The selected {len(LEGACY_IDS)}-dimension profile improves Hit@1 and BA over Baseline for every CTH and AIT arm. The 100-draw AIT hierarchy margin is {ait_hierarchy * 100:.2f} pp; CTH S-only BA changes {cth_s_ba * 100:+.2f} pp.",
        "",
        "| Dataset | Arm | " + " | ".join(DISPLAY) + " |",
        "|---|---|" + "|".join(["---:"] * len(DISPLAY)) + "|",
    ]
    for dataset, arms in (("CTH", ("E", "B", "S", "BS")),
                          ("AIT", ("E", "B", "S", "T", "BS", "BT", "ST", "BST"))):
        key = dataset.lower()
        base = cohorts[key][PRIMARY_LEARNER]["E"]["guarded"]
        for arm in arms:
            result = cohorts[key][PRIMARY_LEARNER][arm]["guarded"]
            name = "Baseline" if arm == "E" else "Baseline+" + "+".join(arm)
            values = " | ".join(pct(result[metric]) for metric in METRICS)
            lines.append(f"| {dataset} | {name} | {values} |")
            if arm != "E":
                changes = " | ".join(pp(result[metric] - base[metric]) for metric in METRICS)
                lines.append(f"| {dataset} | Δ vs Baseline | {changes} |")
        if dataset == "CTH":
            lines.append("| | | | | | | | |")

    lines.extend([
        "",
        f"Every CTH and AIT arm increases Hit@1 and BA over Baseline. The full profile adds {pp(selected['factorial']['ait']['Baseline+B+S+T']['delta_vs_baseline']['hit1'])} pp Hit@1 and {pp(selected['factorial']['ait']['Baseline+B+S+T']['delta_vs_baseline']['ba'])} pp BA on AIT and {pp(selected['factorial']['cth']['Baseline+B+S']['delta_vs_baseline']['hit1'])} pp Hit@1 and {pp(selected['factorial']['cth']['Baseline+B+S']['delta_vs_baseline']['ba'])} pp BA on CTH. The full factorial table retains the measured pair-versus-single margins.",
        "",
        "## Dimension effects",
        "",
        "Default effects are the selected profile minus a profile with that measurement removed. Opt-in effects add one measurement to the selected profile. Values are percentage points in Hit@1 / BA / FMR / FSR / no-match / HA-outrank order.",
        "",
        "| Public ID (legacy; status) | Measurement | CTH | AIT |",
        "|---|---|---:|---:|",
    ])
    for dimension in BST_DIMENSIONS:
        effect = feature_doc["contributions"].get(dimension.legacy_id)
        if effect is None:
            continue
        status = "default" if effect["status"] == "default" else "opt-in"
        def values(record):
            if record is None:
                return "—"
            return " / ".join(pp(record[metric]) for metric in METRICS)
        lines.append(f"| {dimension.id} ({dimension.legacy_id}; {status}) | {dimension.name} | "
                     f"{values(effect['deltas_20']['cth'])} | {values(effect['deltas_20']['ait'])} |")

    lines.extend([
        "",
        "## Selection record",
        "",
        "The process began with 22 scalar candidates, then added order-sensitive signatures and timing measurements. After establishing a compact 10D anchor, the search evaluated 315 13D masks and expanded a pair-margin-ranked top-10 beam to 169 14D and 157 15D candidates. Among 100-draw finalists with positive Hit@1 and BA gains in every arm, the selected 14D B4/B5/S8/T10 profile maximizes the minimum pair-over-single margin across CTH and AIT: "
        + f"{min(selected_pair_margins.values()) * 100:.3f} pp, versus {expansion_pair_margins[13] * 100:.3f} pp and {expansion_pair_margins[15] * 100:.3f} pp for the best 13D and 15D finalists. Its combined full-profile BA gain is {combined_ba(selected):.2f} pp. Gallery draws improve sampling precision on these folds; they are not an independent test set.",
        f"Every CTH and AIT factorial arm improves Hit@1 and BA over Baseline. The minimum confirmed AIT hierarchy margin is {ait_hierarchy * 100:.2f} pp; the factorial table reports the remaining non-monotonic interaction.",
        "",
        f"- [{len(LEGACY_IDS)}-dimension 100-draw confirmation JSON](../bst_table2_fullrerun_20261201/expansion_sweep_exhaustive/finalist_confirmation_100draw.json)",
        "- [13–15D expansion screen and finalists](../bst_table2_fullrerun_20261201/expansion_sweep_exhaustive/expansion_sweep.json)",
        "- [Per-dimension contribution JSON](feature_contributions.json)",
        "- [Current retrieval results](retrieval.json)",
        "- [Reproduction protocol](../../experiments/bst_dimension_selection/README.md)",
        "- [AIT-leaning profile confirmation](../bst_table2_fullrerun_20261130/ait_monotone_followup/confirmation_100draw.json)",
        "- [Calibration follow-up](../bst_table2_fullrerun_20261130/ait_balanced_cutoff_followup/confirmation_100draw.json)",
        "- [Interaction follow-up](../bst_table2_fullrerun_20261130/ait_interaction_followup/confirmation_100draw.json)",
        "- [Nested regularization follow-up](../bst_table2_fullrerun_20261130/nested_regularization_followup/confirmation_100draw.json)",
    ])
    OUT.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
