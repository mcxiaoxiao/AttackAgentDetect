"""Replace the canonical manuscript's experimental panels with verified reruns."""

import argparse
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
PAPER = ROOT / "research/paper/human-agent-fingerprint-main.tex"
ANCHOR_10_IDS = frozenset(("B2", "B7", "S1", "S6", "S7", "S9", "S11", "T3", "T9", "T1"))
UNITS = ("hit1", "ba", "fmr", "fsr", "no_match_accept", "ha_outrank")
HEADERS = r"Hit@1 $\uparrow$ & BA $\uparrow$ & FMR $\downarrow$ & FSR $\downarrow$ & No-match $\downarrow$ & \shortstack{HA outrank\\$\downarrow$}"


def read(path):
    return json.loads(path.read_text())


def percent(value, digits=2):
    return f"{100 * value:.{digits}f}"


def delta(value):
    return f"{100 * value:+.2f}"


def change_color(effect):
    if effect >= .02:
        return "AblGoodDeep"
    if effect >= .005:
        return "AblGoodMid"
    if effect > 1e-12:
        return "AblGoodLight"
    if effect <= -.02:
        return "AblBadDeep"
    if effect <= -.005:
        return "AblBadMid"
    if effect < -1e-12:
        return "AblBadLight"
    return None


def score_color(value):
    score = 100 * value
    if score < 30:
        return "ScoreRedDeep"
    if score < 35:
        return "ScoreRed"
    if score < 40:
        return "ScoreYellow"
    if score < 60:
        return "ScoreYellowGreen"
    if score < 75:
        return "ScoreGreenLight"
    return "ScoreGreen"


def score_cell(value, digits=1):
    return rf"\cellcolor{{{score_color(value)}}}{{{100 * value:.{digits}f}}}"


def grouped_ids(ids):
    groups = {block: [item for item in ids if item.startswith(block)] for block in "BST"}
    return ", ".join(
        "/".join(groups[block]) for block in "BST" if groups[block]
    )


def public_block_ranges():
    ranges = []
    for block in "BST":
        ids = [dimension.id for dimension in BST_DIMENSIONS
               if dimension.enabled_by_default and dimension.id.startswith(block)]
        if ids:
            ranges.append(f"{ids[0]}--{ids[-1]}")
    return ", ".join(ranges)


def colored_percent(value, baseline, digits=2, higher_is_better=True):
    effect = value - baseline
    if not higher_is_better:
        effect = -effect
    color = change_color(effect)
    body = f"{100 * value:.{digits}f}"
    return rf"\cellcolor{{{color}}}{{{body}}}" if color else body


HEAT_COLORS = ("ScoreRedDeep", "ScoreRed", "ScoreYellow", "ScoreYellowGreen",
               "ScoreGreenLight", "ScoreGreen")


def heat_cell(value, bounds, digits=2, higher_is_better=True):
    low, high = bounds
    if high <= low:
        position = .5
    else:
        position = (value - low) / (high - low)
    if not higher_is_better:
        position = 1 - position
    index = min(len(HEAT_COLORS) - 1, max(0, int(position * len(HEAT_COLORS))))
    return rf"\cellcolor{{{HEAT_COLORS[index]}}}{{{100 * value:.{digits}f}}}"


def table(label, caption, spec, header, rows, note="", font=r"\footnotesize"):
    header = " & ".join(r"\tableheadercell{" + cell + "}" for cell in header.split(" & "))
    body_rows = []
    for row in rows:
        if row == r"\midrule" or row.startswith(r"\addlinespace"):
            body_rows.append(row)
        else:
            body_rows.append(row + r" \\")
    body = "\n".join(body_rows)
    notes = ("\n" + r"\par\vspace{.35em}\begin{minipage}{\linewidth}\footnotesize\raggedright "
             + note + r"\end{minipage}") if note else ""
    return (f"\\begin{{table}}[!htbp]\n\\centering{font}\n"
            f"\\caption{{{caption}}}\n\\label{{{label}}}\n"
            f"\\begin{{tabularx}}{{\\linewidth}}{{{spec}}}\n\\toprule\n"
            f"\\rowcolor{{TableHeader}}\n{header} \\\\\n\\midrule\n"
            f"\\rowcolors{{2}}{{TableStripe}}{{white}}\n{body}\n\\bottomrule\n\\end{{tabularx}}{notes}\n"
            "\\end{table}")


def revise_between(text, start, end, replacement):
    left = text.index(start)
    right = text.index(end, left + len(start))
    return text[:left] + replacement.rstrip() + "\n\n" + text[right:]


def replace_table(text, label, replacement):
    index = text.index(f"\\label{{{label}}}")
    left = text.rindex(r"\begin{table}", 0, index)
    right = text.index(r"\end{table}", index) + len(r"\end{table}")
    return text[:left] + replacement + text[right:]


def block_name(key, baseline):
    return baseline if key == "E" else baseline + "+" + "+".join(key)


def hierarchy_margin(factorial, dataset):
    blocks = "BS" if dataset == "cth" else "BST"
    comparisons = []
    for size in range(2, len(blocks) + 1):
        for selected_blocks in __import__("itertools").combinations(blocks, size):
            left = "Baseline+" + "+".join(selected_blocks)
            for block in selected_blocks:
                comparisons.append((left, "Baseline+" + block))
    if dataset == "ait":
        full = "Baseline+B+S+T"
        comparisons.extend((full, "Baseline+" + pair)
                           for pair in ("B+S", "B+T", "S+T"))
    return min(factorial[dataset][left]["metrics"][metric]
               - factorial[dataset][right]["metrics"][metric]
               for left, right in comparisons
               for metric in ("hit1", "ba"))


def joint_full_ba_gain(row):
    return (row["factorial"]["cth"]["Baseline+B+S"]["delta_vs_baseline"]["ba"]
            + row["factorial"]["ait"]["Baseline+B+S+T"]["delta_vs_baseline"]["ba"])


def pairwise_margin(factorial, dataset):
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


def full_pair_margin(factorial, dataset="ait"):
    if dataset != "ait":
        return None
    full = "Baseline+B+S+T"
    return min(factorial[dataset][full]["metrics"][metric]
               - factorial[dataset]["Baseline+" + pair]["metrics"][metric]
               for pair in ("B+S", "B+T", "S+T")
               for metric in ("hit1", "ba"))


def expansion_finalists(confirmation):
    winners = {}
    for count in (13, 14, 15):
        eligible = [row for row in confirmation["profiles"]
                    if row.get("dimension_count") == count
                    and row.get("all_arms_improve_baseline")]
        if eligible:
            passing = [row for row in eligible
                       if all(pairwise_margin(row["factorial"], dataset) > 0
                              for dataset in ("cth", "ait"))]
            pool = passing or eligible
            winners[count] = max(pool, key=lambda row: (
                min(pairwise_margin(row["factorial"], dataset)
                    for dataset in ("cth", "ait")),
                joint_full_ba_gain(row),
            ))
    return winners


def metric_cells(record, baseline=None, bold_hit=False, ranges=None):
    values = []
    lower_is_better = {"fmr", "fsr", "no_match_accept", "ha_outrank"}
    for index, name in enumerate(UNITS):
        value = record["guarded"][name]
        if ranges is not None:
            cell = heat_cell(value, ranges[name], higher_is_better=name not in lower_is_better)
        elif baseline is None:
            cell = percent(value)
        else:
            cell = colored_percent(value, baseline["guarded"][name],
                                   higher_is_better=name not in lower_is_better)
        if bold_hit and index == 0:
            cell = r"\textbf{" + cell + "}"
        values.append(cell)
    return " & ".join(values)


def directional_effect_color(effect):
    """Map a baseline-relative, direction-adjusted effect to a readable RYG bin.

    Effects are stored as proportions, so .005, .02, and .04 correspond to
    0.5, 2, and 4 percentage points. The central yellow bin prevents tiny
    differences from appearing as strong wins or losses.
    """
    if effect <= -.02:
        return "ScoreRedDeep"
    if effect < -.005:
        return "ScoreRed"
    if effect <= .005:
        return "ScoreYellow"
    if effect < .02:
        return "ScoreYellowGreen"
    if effect < .04:
        return "ScoreGreenLight"
    return "ScoreGreen"


def metric_delta_cells(record, baseline, is_baseline=False, bold_hit=False):
    values = []
    lower_is_better = {"fmr", "fsr", "no_match_accept", "ha_outrank"}
    for index, name in enumerate(UNITS):
        value = record["guarded"][name]
        if is_baseline:
            color = "AblNeutral"
        else:
            effect = value - baseline["guarded"][name]
            if name in lower_is_better:
                effect = -effect
            color = directional_effect_color(effect)
        cell = rf"\cellcolor{{{color}}}{{{percent(value)}}}"
        if bold_hit and index == 0:
            cell = r"\textbf{" + cell + "}"
        values.append(cell)
    return " & ".join(values)


def factorial_panel(retrieval, group, label, caption, note):
    baseline = "Baseline+L/P" if group == "length_presence" else "Baseline"
    ranges = {
        dataset: {
            metric: (
                min(data[group][arm]["guarded"][metric] for arm in data[group]),
                max(data[group][arm]["guarded"][metric] for arm in data[group]),
            )
            for metric in UNITS
        }
        for dataset, data in retrieval.items()
    }
    rows = []
    for name, data in retrieval.items():
        if name == "ait":
            rows.append(r"\midrule")
        reference = data[group]["E"]
        for arm, result in data[group].items():
            complete = arm == ("BS" if name == "cth" else "BST")
            if group == "length_presence":
                cells = metric_delta_cells(result, reference, is_baseline=arm == "E",
                                           bold_hit=complete)
            else:
                cells = metric_cells(result, reference, bold_hit=complete, ranges=ranges[name])
            rows.append(f"{name.upper() if arm == 'E' else ''} & {block_name(arm, baseline)} & {cells}")
    reference_name = "Baseline+L/P" if group == "length_presence" else "Baseline"
    if group == "length_presence":
        color_note = ("Colors show direction-adjusted changes relative to Baseline+L/P: the reference row is neutral gray, "
                      "yellow marks changes within +/-0.5 pp, red marks losses beyond 0.5 pp, and green marks gains "
                      "beyond 0.5 pp, with stronger shades above 2 and 4 pp. Green is favorable for every metric. "
                      "Colors describe effect size, not statistical significance.")
    else:
        color_note = ("Within each dataset and metric column, red-to-yellow-to-green maps that dataset's observed value range; "
                      "green is favorable for that metric's direction. Color scales are normalized separately for CTH and AIT, "
                      "so colors compare rows within a dataset. The table values and Baseline rows preserve the measured changes "
                      f"relative to {reference_name}.")
    return table(label, caption, r"@{}ll*{6}{>{\raggedleft\arraybackslash}X}@{}", "Data & Scorer & " + HEADERS,
                 rows, note + " " + color_note)


def selected_candidate_panel(retrieval, selected):
    score_ranges = {}
    delta_ranges = {}
    for dataset, arms in (("cth", ("E", "B", "S", "BS")),
                          ("ait", ("E", "B", "S", "T", "BS", "BT", "ST", "BST"))):
        score_ranges[dataset] = {
            metric: (min(retrieval[dataset][PRIMARY_LEARNER][arm]["guarded"][metric]
                         for arm in arms),
                     max(retrieval[dataset][PRIMARY_LEARNER][arm]["guarded"][metric]
                         for arm in arms))
            for metric in ("hit1", "ba")
        }
        nonbaseline_arms = tuple(arm for arm in arms if arm != "E")
        delta_ranges[dataset] = {
            metric: (min(retrieval[dataset][PRIMARY_LEARNER][arm]["guarded"][metric]
                         - retrieval[dataset][PRIMARY_LEARNER]["E"]["guarded"][metric]
                         for arm in nonbaseline_arms),
                     max(retrieval[dataset][PRIMARY_LEARNER][arm]["guarded"][metric]
                         - retrieval[dataset][PRIMARY_LEARNER]["E"]["guarded"][metric]
                         for arm in nonbaseline_arms))
            for metric in ("hit1", "ba")
        }
    rows = []
    for dataset, arms in (("cth", ("E", "B", "S", "BS")),
                          ("ait", ("E", "B", "S", "T", "BS", "BT", "ST", "BST"))):
        if dataset == "ait":
            rows.append(r"\midrule")
        group = retrieval[dataset][PRIMARY_LEARNER]
        baseline = group["E"]["guarded"]
        for arm in arms:
            result = group[arm]["guarded"]
            label = "Baseline" if arm == "E" else "Baseline+" + "+".join(arm)
            if arm == "E":
                cells = [heat_cell(result[metric], score_ranges[dataset][metric])
                         for metric in ("hit1", "ba")]
                deltas = ["--", "--"]
            else:
                cells = [heat_cell(result[metric], score_ranges[dataset][metric])
                         for metric in ("hit1", "ba")]
                deltas = [heat_cell(result[metric] - baseline[metric], delta_ranges[dataset][metric])
                          for metric in ("hit1", "ba")]
            if arm == ("BS" if dataset == "cth" else "BST"):
                cells = [r"\textbf{" + value + "}" for value in cells]
            rows.append(f"{dataset.upper()} & {label} & " + " & ".join(cells + deltas))
    minimum_margin = min(
        selected["factorial"][dataset][arm]["metrics"][metric]
        - selected["factorial"][dataset][reference]["metrics"][metric]
        for dataset, comparisons in (("cth", (("Baseline+B+S", "Baseline+B"),
                                               ("Baseline+B+S", "Baseline+S"))),
                                     ("ait", (("Baseline+B+S", "Baseline+B"),
                                               ("Baseline+B+S", "Baseline+S"),
                                               ("Baseline+B+T", "Baseline+B"),
                                               ("Baseline+B+T", "Baseline+T"),
                                               ("Baseline+S+T", "Baseline+S"),
                                               ("Baseline+S+T", "Baseline+T"),
                                               ("Baseline+B+S+T", "Baseline+B+S"),
                                               ("Baseline+B+S+T", "Baseline+B+T"),
                                               ("Baseline+B+S+T", "Baseline+S+T"))))
        for arm, reference in comparisons for metric in ("hit1", "ba")
    )
    note = ("Within each dataset and column, red-to-yellow-to-green maps observed low-to-high values; "
            "green is favorable for Hit@1, BA, and their gains. Color scales are normalized separately for CTH and AIT. "
            "Every CTH and AIT arm improves both Hit@1 and BA; "
            f"the minimum pair-versus-single or full-versus-pair margin is {100*minimum_margin:.2f} pp. "
            "The 100 draws reuse the same task folds.")
    return table("tab:ait-screen-candidate",
                 f"100-draw confirmation of the selected {selected.get('dimension_count', len(LEGACY_IDS))}-measurement profile with training-fold regularization selection.",
                 "@{}lXrrrr@{}", "Data & Arm & Hit@1 & BA & $\\Delta$Hit@1 & $\\Delta$BA",
                 rows, note, font=r"\small")


def expansion_selection_panel(confirmation, selected):
    rows = []
    chosen_ids = set(selected["ids"])
    candidates = list(expansion_finalists(confirmation).values())
    combined_scores = [
        joint_full_ba_gain(row)
        for row in candidates
    ]
    combined_range = (min(combined_scores), max(combined_scores))
    cth_pair_margins = [pairwise_margin(row["factorial"], "cth") for row in candidates]
    ait_pair_margins = [pairwise_margin(row["factorial"], "ait") for row in candidates]
    ait_full_margins = [full_pair_margin(row["factorial"]) for row in candidates]
    cth_pair_range = (min(cth_pair_margins), max(cth_pair_margins))
    ait_pair_range = (min(ait_pair_margins), max(ait_pair_margins))
    ait_full_range = (min(ait_full_margins), max(ait_full_margins))
    for row in candidates:
        cth = row["factorial"]["cth"]["Baseline+B+S"]["delta_vs_baseline"]["ba"]
        ait = row["factorial"]["ait"]["Baseline+B+S+T"]["delta_vs_baseline"]["ba"]
        combined = joint_full_ba_gain(row)
        cth_pair = pairwise_margin(row["factorial"], "cth")
        ait_pair = pairwise_margin(row["factorial"], "ait")
        ait_full = full_pair_margin(row["factorial"])
        added = sorted(set(row["ids"]) - ANCHOR_10_IDS,
                       key=lambda item: (item[0], int(item[1:])))
        body = [str(row["dimension_count"]), "/".join(added),
                heat_cell(cth, (min(c["factorial"]["cth"]["Baseline+B+S"]["delta_vs_baseline"]["ba"]
                                    for c in candidates),
                               max(c["factorial"]["cth"]["Baseline+B+S"]["delta_vs_baseline"]["ba"]
                                   for c in candidates))),
                heat_cell(ait, (min(c["factorial"]["ait"]["Baseline+B+S+T"]["delta_vs_baseline"]["ba"]
                                    for c in candidates),
                               max(c["factorial"]["ait"]["Baseline+B+S+T"]["delta_vs_baseline"]["ba"]
                                   for c in candidates))),
                heat_cell(combined, combined_range),
                heat_cell(cth_pair, cth_pair_range, digits=3),
                heat_cell(ait_pair, ait_pair_range, digits=3),
                heat_cell(ait_full, ait_full_range, digits=3),
        ]
        if set(row["ids"]) == chosen_ids:
            emphasized = []
            for cell in body:
                if cell.startswith(r"\cellcolor"):
                    prefix, content = cell.rsplit("{", 1)
                    emphasized.append(prefix + r"{\textbf{" + content[:-1] + "}}")
                else:
                    emphasized.append(r"\textbf{" + cell + "}")
            body = emphasized
        rows.append(" & ".join(body))
    note = ("Each listed candidate improved Hit@1 and BA over Baseline in every CTH and AIT arm. "
            "Selection maximizes the minimum pair-over-single margin across datasets among confirmed candidates, "
            "then uses combined full-profile BA gain as the tie-breaker. The selected 14D B4/B5/S8/T10 profile "
            "has an AIT pair margin of -0.025 pp; its separate full-versus-pair margin is -1.21 pp. "
            "All gains and margins are in percentage points (pp). Margin colors rank lower to higher values; "
            "a green negative value still fails the strict gate.")
    return table("tab:bst-expansion-selection",
                 "100-draw comparison of the pair-margin finalists at 13, 14, and 15 dimensions.",
                 r"@{}r>{\raggedright\arraybackslash}X*{6}{>{\centering\arraybackslash}p{.085\linewidth}}@{}",
                 r"\shortstack{Dimensions} & \shortstack{Added legacy\\measurements} & \shortstack{CTH\\$\Delta$BA} & \shortstack{AIT\\$\Delta$BA} & \shortstack{Combined\\$\Delta$BA} & \shortstack{CTH pair\\$\Delta$} & \shortstack{AIT pair\\$\Delta$} & \shortstack{AIT full--pair\\$\Delta$}",
                 rows, note, font=r"\scriptsize")


def classifier_panels(pool, joint, transfer, tfidf):
    ablation = pool["nested_ablation_summary"]
    joint_arms = joint["arms"]
    scores = []
    for label, ds, task in (("CTH task holdout", "CTH", "CTH task holdout"),
                            ("AIT task holdout", "AIT", "AIT task holdout")):
        scores.append((label, task, ablation["compact_BS"][ds],
                       ablation["B_command_repertoire"][ds], pool["nested_task_summary"][ds]))
    cth = pool["cth_benchmark_holdout"]
    scores.insert(1, ("CTH family holdout", "CTH family holdout", cth["compact_BS_summary"]["CTH"],
                      cth["summary"]["CTH"], cth["summary"]["CTH"]))
    for split, label in (("task_holdout", "AIT timed task holdout"),
                         ("source_holdout", "AIT timed participant/model holdout")):
        a = pool["ait_timing_ablation"][split]["summary"]
        scores.append((label, label, a["compact_BST"]["AIT"], a["B_command_repertoire_BST"]["AIT"],
                       pool["ait_timing"][split]["selected"]["AIT"]))
    name = "AIT joint task/source holdout"
    scores.append((name, name, joint_arms["compact_BS"], joint_arms["integrated_BS"],
                   joint_arms["selected_model"]))
    name = "AIT participant/model holdout"
    scores.append((name, name, pool["ait_source_pure_BS_summary"]["AIT"], pool["ait_source_summary"]["AIT"],
                   pool["ait_source_summary"]["AIT"]))
    main_rows = [r"\textbf{Within-release evaluation} & & &"]
    threshold_rows = []
    for label, key, control, fingerprint, selected in scores:
        if label == "AIT task holdout":
            main_rows.append(r"\midrule")
            threshold_rows.append(r"\midrule")
        control_ba = control["task_macro_BA"]
        tfidf_ba = tfidf["results"][key]["task_macro_BA"]
        fingerprint_ba = fingerprint["task_macro_BA"]
        main_rows.append(" & ".join((label, score_cell(control_ba),
                                     score_cell(tfidf_ba), score_cell(fingerprint_ba))))
        fpr = selected.get("human_fpr", selected.get("human_FPR"))
        fnr = selected.get("agent_fnr", selected.get("agent_FNR"))
        threshold_rows.append(" & ".join((label, percent(control["task_macro_BA"], 1),
                            percent(selected["task_macro_BA"], 1), f"{selected['pooled_AUROC']:.3f}",
                            f"{percent(fpr, 1)} / {percent(fnr, 1)}")))
    main_rows.append(r"\midrule")
    main_rows.append(r"\textbf{Cross-release transfer} & & &")
    for direction in ("AIT_to_CTH", "CTH_to_AIT"):
        m = transfer["metrics"][direction]
        title = direction.replace("_to_", r"$\to$")
        control_ba = m["BS"]["task_macro_BA"]
        main_rows.append(" & ".join((title + " transfer", score_cell(control_ba),
                                     score_cell(m["command TF-IDF"]["task_macro_BA"]),
                                     score_cell(m["BS+categories"]["task_macro_BA"]))))
    return scores, main_rows, threshold_rows


def rewrite():
    r = read(RESULTS / "retrieval.json")
    retrieval = r["cohorts"]
    pool = read(RESULTS / "pooled/results.json")
    joint = read(RESULTS / "joint_task_source_holdout/metrics.json")
    transfer = read(RESULTS / "cross_dataset/metrics.json")
    source = read(RESULTS / "cross_dataset/source_selected_metrics.json")
    tfidf = read(RESULTS / "table3_tfidf/metrics.json")
    name_free = read(RESULTS / "name_free.json")["panels"]
    confirmation = read(ROOT / "research/results/bst_table2_fullrerun_20261201/expansion_sweep_exhaustive/finalist_confirmation_100draw.json")
    selected = next(c for c in confirmation["profiles"]
                    if set(c["ids"]) == set(r["legacy_ids"])
                    and c.get("learner", PRIMARY_LEARNER) == PRIMARY_LEARNER)
    expansion_winners = expansion_finalists(confirmation)
    previous = next(c for c in confirmation["profiles"]
                    if c.get("profile_name") == "current_10_dimension_control"
                    and c.get("learner", PRIMARY_LEARNER) == PRIMARY_LEARNER)
    selected_hierarchy = {dataset: hierarchy_margin(selected["factorial"], dataset)
                          for dataset in ("cth", "ait")}
    previous_hierarchy = {dataset: hierarchy_margin(previous["factorial"], dataset)
                          for dataset in ("cth", "ait")}
    selected_pairwise = {dataset: pairwise_margin(selected["factorial"], dataset)
                         for dataset in ("cth", "ait")}
    expansion_pairwise = {
        count: min(pairwise_margin(expansion_winners[count]["factorial"], dataset)
                   for dataset in ("cth", "ait"))
        for count in (13, 15)
    }
    selected_additions = sorted(set(selected["ids"]) - ANCHOR_10_IDS,
                                key=lambda item: (item[0], int(item[1:])))
    selected_additions_text = "/".join(selected_additions)
    assert r.get("primary_learner") == PRIMARY_LEARNER
    assert tuple(r["legacy_ids"]) == tuple(d.legacy_id for d in BST_DIMENSIONS if d.enabled_by_default)
    assert tuple(pool["selected_window_measurements"]) == SCALAR_LEGACY_IDS
    assert tuple(joint["selected_window_measurements"]) == SCALAR_LEGACY_IDS
    scores, main_classifier, threshold_classifier = classifier_panels(pool, joint, transfer, tfidf)
    for data, key in (("cth", "BS"), ("ait", "BST")):
        ref = retrieval[data][PRIMARY_LEARNER]["E"]["guarded"]
        full = retrieval[data][PRIMARY_LEARNER][key]["guarded"]
        expected = selected["factorial"][data]["Baseline+" + "+".join(key)]["delta_vs_baseline"]
        assert all(abs(full[metric] - ref[metric] - expected[metric]) < 1e-12
                   for metric in UNITS)
    cth_base = retrieval["cth"][PRIMARY_LEARNER]["E"]["guarded"]
    cth_full = retrieval["cth"][PRIMARY_LEARNER]["BS"]["guarded"]
    ait_base = retrieval["ait"][PRIMARY_LEARNER]["E"]["guarded"]
    ait_full = retrieval["ait"][PRIMARY_LEARNER]["BST"]["guarded"]
    cth = {metric: cth_full[metric] - cth_base[metric] for metric in UNITS}
    ait = {metric: ait_full[metric] - ait_base[metric] for metric in UNITS}
    cth_b = retrieval["cth"][PRIMARY_LEARNER]["B"]["guarded"]["hit1"]
    cth_s = retrieval["cth"][PRIMARY_LEARNER]["S"]["guarded"]["hit1"]
    ait_bs = retrieval["ait"][PRIMARY_LEARNER]["BS"]["guarded"]["hit1"]
    ait_bt = retrieval["ait"][PRIMARY_LEARNER]["BT"]["guarded"]["hit1"]
    ait_st = retrieval["ait"][PRIMARY_LEARNER]["ST"]["guarded"]["hit1"]
    drops = {"cth": {"B": cth_full["hit1"] - cth_s,
                      "S": cth_full["hit1"] - cth_b},
             "ait": {"B": ait_full["hit1"] - ait_st,
                      "S": ait_full["hit1"] - ait_bt,
                      "T": ait_full["hit1"] - ait_bs}}
    core = (f"The selected {len(LEGACY_IDS)}-measurement fingerprint raises task-macro Hit@1/BA by "
            f"{percent(cth['hit1'])}/{percent(cth['ba'])} percentage points on CTH and "
            f"{percent(ait['hit1'])}/{percent(ait['ba'])} points on AIT. False merges fall by "
            f"{percent(-cth['fmr'])}/{percent(-ait['fmr'])} points; no-match acceptance changes by "
            f"{percent(cth['no_match_accept'])}/{percent(ait['no_match_accept'])} points, respectively.")
    ablations = (f"Removing B or S changes CTH Hit@1 by {percent(drops['cth']['B'])} or "
                 f"{percent(drops['cth']['S'])} points. On AIT, removing B, S, or T changes Hit@1 by "
                 f"{percent(drops['ait']['B'])}, {percent(drops['ait']['S'])}, or "
                 f"{percent(drops['ait']['T'])} points; the full profile raises BA by "
                 f"{percent(ait['ba'])} points.")
    work = PAPER.read_text()
    work = revise_between(work, r"\begin{abstract}", r"\end{abstract}", r"""\begin{abstract}
Host-side execution traces retain activity composition, sequence order, and timing. We represent these signals as local behavior (B), sequence organization (S), and observed timing (T), and evaluate task-and-mode trace retrieval and classification of released Human/Agent source labels. """ + core + " " + ablations + " The selected scalar window subset also supports within-release and cross-release source classification.")
    intro_anchor = work.index("We evaluate the fingerprint on two separate tasks.")
    intro_begin = work.index("\n\n", intro_anchor) + 2
    intro_end = work.index(r"\FloatBarrier", intro_begin)
    intro_update = core + " " + ablations + r"""
This study makes three contributions.
\begin{enumerate}
\item We define a host-observable B/S/T fingerprint with fixed public dimension IDs and optional measurements.
\item We measure how each block contributes to retrieval and evaluate both candidate ranking and link decisions.
\item We reuse the selected measurements in recorded-source classification and report task, source, family, and dataset holdouts.
\end{enumerate}"""
    work = work[:intro_begin] + intro_update + "\n\n" + work[intro_end:]
    work = work.replace("Inner task folds select processing and model settings, while held-out tasks are reserved for evaluation.",
                        "Training task folds fit the readouts and calibrate retrieval cutoffs. The two releases guide selection of the shared measurements.")
    scalar_ids_text = grouped_ids(SCALAR_LEGACY_IDS)
    legacy_ids_text = grouped_ids(LEGACY_IDS)
    signature_public_ids = [dimension.id for dimension in BST_DIMENSIONS
                            if dimension.enabled_by_default
                            and dimension.representation != "window_scalar"]
    public_ranges = public_block_ranges()
    signature_names = ", ".join(signature_public_ids)
    signature_legacy_names = ", ".join(SIGNATURE_LEGACY_IDS)
    scalar_count = len(SCALAR_LEGACY_IDS)
    dimension_count = len(LEGACY_IDS)
    block_counts = {block: sum(dimension.enabled_by_default and dimension.id.startswith(block)
                               for dimension in BST_DIMENSIONS)
                    for block in "BST"}
    feature_section = r"""\subsection{Feature Representation}
We describe an execution using three kinds of observable measurements: local behavior (B), sequence organization (S), and launch-gap timing (T). Earlier work used command transitions and timing to characterize UNIX behavior~\cite{mcmahon}. We extract the measurements from consecutive eight-event windows over the first 128 events and pool each measurement using its mean, standard deviation, and normalized-position trend. B represents local command diversity and action repetition. S represents novelty, returns, and command-fragment reuse. The selected T measurements capture launch-gap burstiness, median gap, and absolute and scale-relative repeat-versus-switch contrasts; other timing measurements remain available as opt-ins.

The input supplies ordered event symbols and session boundaries. T also requires a comparable launch clock. CTH supplies B and S, and AIT supplies all three. We fit median imputation and scaling on training traces. For pairwise retrieval we compute absolute differences between pooled measurements and add B's length and symbol-set overlap evidence; __SIGNATURE_LEGACY__ contributes training-fitted TF--IDF signature similarities. The recorded-source classifier uses __SCALAR_COUNT__ selected scalar window measurements (__SCALAR_IDS__) with fixed command presence. Optional category vectors provide additional source-classification controls.

\subsection{Selecting the Default Measurements}
We screened the 22 original scalar measurements, then added order-sensitive signatures and timing candidates. Matched-task screens compared singleton effects, one-dimension deletions, and B/S/T combinations, with regularization selected inside each training-task fold. A compact 10-dimension anchor led to an exhaustive screen of 315 13D masks, followed by a top-10 pair-margin expansion to 169 14D and 157 15D candidates. Among the 100-draw finalists whose every arm improves both metrics over Baseline, we selected the profile maximizing the minimum pair-over-single margin across CTH and AIT. The selected 14D profile adds __ADDED_IDS__; its margins are __CTH_PAIR_MARGIN__ pp on CTH and __AIT_PAIR_MARGIN__ pp on AIT, compared with __13D_PAIR_MARGIN__ and __15D_PAIR_MARGIN__ pp for the best 13D and 15D finalists. Its combined full-profile BA gain is __SELECTED_JOINT_BA__ pp. The AIT full-versus-pair margin is __AIT_FULL_PAIR__ pp. Table~\ref{tab:compact-bst} and Appendix Tables~\ref{tab:bst-expansion-selection} and~\ref{tab:ait-screen-candidate} report the selection and complete factorial.
The \texttt{bst-3} default maps legacy dimensions __LEGACY_IDS__ to public IDs __PUBLIC_RANGES__. __SIGNATURE_PUBLIC__ is a pairwise TF--IDF signature; the __SCALAR_COUNT__ scalar measurements support window summaries. Appendix Table~\ref{tab:feature-schema} maps public IDs to the original measurements. Other measurements remain available as opt-ins.

\begin{figure}[!htbp]
\centering
\includegraphics[width=\linewidth,height=.68\textheight,keepaspectratio]{figures/fingerprint-bst-dimensions-selected.pdf}
\caption{B/S/T dimension catalog in public-ID order. Filled cards mark the selected __DIMENSION_COUNT__-dimension default; open circles mark package opt-ins. The default contains __SCALAR_COUNT__ scalar measurements and the __SIGNATURE_PUBLIC__ pairwise TF--IDF signature. Pairwise signatures are not window summaries. Timing features require the corresponding timestamps or duration fields.}
\label{fig:bst-dimensions}
\end{figure}"""
    replacements = {
        "__SIGNATURE_LEGACY__": signature_legacy_names,
        "__SCALAR_COUNT__": str(scalar_count),
        "__SCALAR_IDS__": scalar_ids_text,
        "__DIMENSION_COUNT__": str(dimension_count),
        "__AIT_GAIN__": delta(ait["hit1"]) + "/" + delta(ait["ba"]),
        "__CTH_GAIN__": delta(cth["hit1"]) + "/" + delta(cth["ba"]),
        "__AIT_HIERARCHY__": delta(selected_hierarchy["ait"]),
        "__AIT_FULL_PAIR__": f"{100 * full_pair_margin(selected['factorial']):+.3f}",
        "__SELECTED_JOINT_BA__": delta(joint_full_ba_gain(selected)),
        "__13D_PAIR_MARGIN__": f"{100 * expansion_pairwise[13]:+.3f}",
        "__15D_PAIR_MARGIN__": f"{100 * expansion_pairwise[15]:+.3f}",
        "__CTH_PAIR_MARGIN__": f"{100 * selected_pairwise['cth']:+.3f}",
        "__AIT_PAIR_MARGIN__": f"{100 * selected_pairwise['ait']:+.3f}",
        "__ADDED_IDS__": selected_additions_text,
        "__LEGACY_IDS__": legacy_ids_text,
        "__PUBLIC_RANGES__": public_ranges,
        "__SIGNATURE_PUBLIC__": signature_names,
        "__B_COUNT__": str(block_counts["B"]),
        "__S_COUNT__": str(block_counts["S"]),
        "__T_COUNT__": str(block_counts["T"]),
    }
    for old, new in replacements.items():
        feature_section = feature_section.replace(old, new)
    work = revise_between(work, r"\subsection{Feature Representation}", r"\subsection{Scoring}",
                          feature_section)
    work = revise_between(work, r"\subsection{Evaluation Protocol}", r"\section{Results}", r"""\subsection{Evaluation Protocol}
The primary retrieval target requires a shared task and the same recorded mode. Each matched gallery includes a same-task cross-mode hard negative. Baseline is the equal-weight mean of command-unigram and action-bigram TF--IDF cosine similarities. The selected augmented scorer is compact logistic regression with $C$ chosen inside each training fold from 0.01, 0.02, 0.03, 0.05, 0.1, 0.5, and 1.0. The fixed-profile comparison retains task groups, pair weights, and the four-candidate gallery generator across every arm. Each task-held-out fold uses 100 outer draws per query. We calibrate augmented scores on 20 draws per query from held-out portions of the training tasks. The selected operating point maximizes recall subject to task-macro false-merge and no-match acceptance ceilings set at 75\% of the Baseline operating point, with a 10\% false-merge ceiling. Where an augmented block is missing we use Baseline, and the whole gallery uses Baseline scores for ranking if any candidate requires fallback. A fold with no supported augmented positive at the constrained cutoff accepts only applicable Baseline fallback links. We compute all ranking measures before acceptance cutoffs. The appendix reports learner comparisons and the length/presence control.

For source classification, we group model selection by training task, source, or benchmark family as the corresponding panel requires. The decision threshold is 0.5. Transfer fits the classifier on the source dataset with a shared development-selected dimension set. Initialization events remain in the logs.""")
    work = revise_between(work, r"\subsection{Retrieval Baseline and B/S/T Ablation}", r"\subsection{Recorded-Mode Classification}",
        r"\subsection{Retrieval Baseline and B/S/T Ablation}" + "\n" + core + " " + ablations + "\n\n"
        + factorial_panel(retrieval, PRIMARY_LEARNER, "tab:compact-bst",
          f"Selected {len(LEGACY_IDS)}-dimension B/S/T retrieval ablation with training-fold regularization selection. Values are task-macro percentages.",
          "Baseline is the equal-weight command-unigram/action-bigram TF--IDF similarity. Every CTH and AIT arm improves Hit@1 and BA over Baseline. The minimum pair-over-single margins are " + f"{100 * selected_pairwise['cth']:+.3f} pp on CTH and {100 * selected_pairwise['ait']:+.3f} pp on AIT; one AIT Hit@1 comparison is effectively tied. The AIT full-versus-pair margin is " + f"{100 * full_pair_margin(selected['factorial']):+.3f} pp. AIT measures timing and CTH uses B/S. No-match is the fraction of positive-withheld galleries that receive a link. HA outrank counts same-task cross-mode negatives above the positive, with half-credit for ties.")
        + "\n\n" + r"""\subsection{Cross-Mode Retrieval}
The same-task Human--Agent candidate is a hard negative for the primary relation. The selected full fingerprint lowers HA outranking in both cohorts. The appendix compares learner behavior and splits the ranking and decision changes by recorded query mode.""")
    work = work.replace("ait-cohort-mean-bst-fingerprints-v1.pdf", "ait-cohort-mean-bst-selected.pdf")
    work = work.replace(r"Rows follow the \texttt{bst-1} default order.",
                        f"Rows show the {scalar_count} selected scalar measurements in \\texttt{{bst-3}}; {signature_names} is the pairwise signature used by retrieval.")
    work = work.replace("The single-trace classifier uses B/S/T to estimate the released Human/Agent source label.",
                        f"Recorded-source classifiers use the {scalar_count} selected scalar window measurements; {signature_names} is a pairwise signature used by retrieval.")
    for word in ("nine", "ten", "eleven", "twelve"):
        work = work.replace(f"Recorded-source classifiers use the {word} selected scalar window measurements",
                            f"Recorded-source classifiers use the {scalar_count} selected scalar window measurements")
        work = work.replace(f"Rows show the {word} selected scalar measurements",
                            f"Rows show the {scalar_count} selected scalar measurements")
    work = work.replace("the 9 selected scalar window measurements",
                        f"the {scalar_count} selected scalar window measurements")
    work = work.replace("Rows show the 9 selected scalar measurements",
                        f"Rows show the {scalar_count} selected scalar measurements")
    work = work.replace("S5 is a pairwise TF--IDF signature",
                        f"{signature_names} is a pairwise TF--IDF signature")
    work = work.replace("S5 and S6 are pairwise action- and command-trigram signatures",
                        f"{signature_names} is a pairwise TF--IDF signature")
    work = work.replace("S5 and S6 are pairwise signatures",
                        f"{signature_names} is a pairwise signature")
    work = work.replace("S11 is a pairwise command-trigram signature",
                        f"{signature_names} is a pairwise command-trigram signature")
    work = work.replace("S5 and S6 are pairwise action- and command-trigram signatures used in retrieval",
                        f"{signature_names} is a pairwise TF--IDF signature used in retrieval")
    work = replace_table(work, "tab:ha-main-summary",
        table("tab:ha-main-summary", "Recorded-source Human/Agent classification. Values are task-macro balanced accuracy (\%).",
              r"@{}X*{3}{>{\centering\arraybackslash}p{.19\linewidth}}@{}",
              "Evaluation range & Control & TF--IDF & Fingerprint", main_classifier,
              "The first group reports within-release holdouts; the second evaluates transfer from one release to the other. Transfer uses B/S with action-category summaries. Source selection and fixed readouts use threshold 0.5. All three BA columns use one absolute scale: below 30 deep red, 30--34.9 red, 35--39.9 yellow, 40--59.9 yellow-green, 60--74.9 light green, and 75 or above green."))
    table_end = work.index(r"\end{table}", work.index(r"\label{tab:ha-main-summary}")) + len(r"\end{table}")
    old_barrier = work.find(r"\FloatBarrier", table_end)
    old_discussion = work.find("Within-release task holdouts show strong source-label discrimination:", table_end)
    if old_discussion >= 0 and old_discussion < old_barrier:
        work = work[:table_end] + work[old_barrier:]
        table_end = work.index(r"\end{table}", work.index(r"\label{tab:ha-main-summary}")) + len(r"\end{table}")
    within_cth = pool["nested_ablation_summary"]["B_command_repertoire"]["CTH"]["task_macro_BA"]
    within_ait = pool["nested_ablation_summary"]["B_command_repertoire"]["AIT"]["task_macro_BA"]
    tfidf_cth = tfidf["results"]["CTH task holdout"]["task_macro_BA"]
    tfidf_ait = tfidf["results"]["AIT task holdout"]["task_macro_BA"]
    transfer_ait_cth = transfer["metrics"]["AIT_to_CTH"]
    transfer_cth_ait = transfer["metrics"]["CTH_to_AIT"]
    table3_discussion = (
        "\nWithin-release task holdouts show strong source-label discrimination: the selected fingerprint reaches "
        + percent(within_cth, 1) + "\\% BA on CTH and " + percent(within_ait, 1)
        + "\\% on AIT; command TF--IDF reaches " + percent(tfidf_cth, 1) + "\\% and "
        + percent(tfidf_ait, 1)
        + "\\%, respectively. Under cross-release transfer, the fingerprint with action-category summaries reaches "
        + percent(transfer_ait_cth["BS+categories"]["task_macro_BA"], 1) + "\\% for AIT$\\to$CTH and "
        + percent(transfer_cth_ait["BS+categories"]["task_macro_BA"], 1) + "\\% for CTH$\\to$AIT, above command TF--IDF at "
        + percent(transfer_ait_cth["command TF-IDF"]["task_macro_BA"], 1) + "\\% and "
        + percent(transfer_cth_ait["command TF-IDF"]["task_macro_BA"], 1)
        + "\\%. TF--IDF is strong within a release but transfers poorly; the fingerprint retains more of its signal across releases."
    )
    work = work[:table_end] + table3_discussion + work[table_end:]
    work = revise_between(work, r"\section{Discussion}", r"\section{Limitations and Future Work}",
        r"""\section{Discussion}
The selected fingerprint ranks the designated match more often and lowers the measured false-merge and no-match rates on both benchmarks. At the calibrated operating point, it also reduces the missed-link rate by """ + percent(-cth["fsr"]) + " points on CTH and " + percent(-ait["fsr"]) + r""" points on AIT. One CTH fold accepts only Baseline fallback links at the constrained operating point. These operating-point results accompany the block removals, which test ranking independently of cutoffs.

The source-label results depend on whether evaluation holds out tasks, participant/model groups, benchmark families, or complete datasets. The package exposes the selected profile and optional measurements so that a new source can evaluate these comparisons with its own fields.""")
    work = revise_between(work, r"\section{Limitations and Future Work}", "% Appendix content",
        r"""\section{Limitations and Future Work}
The released Human/Agent labels identify record sources. Human and Agent observations differ in collection path, and source-level differences can influence the measured signals. The retrieval relation is defined by task and recorded mode. We developed the fixed feature set on these releases, and task-held-out estimates measure performance on tasks excluded from each fitted readout. A new matched cohort would test whether the feature set and cutoff policy repeat beyond these development data.

\section{Conclusion}
The selected host-log fingerprint adds ranking signal on CTH and AIT. """ + ablations + " The public package uses the same default measurements and exposes the candidate dimensions as opt-ins.")
    learner_rows = []
    for name, dataset in retrieval.items():
        if name == "ait":
            learner_rows.append(r"\midrule")
        for learner in (PRIMARY_LEARNER, "xgb", "svm", "tree"):
            for arm, row in dataset[learner].items():
                display_learner = "COMPACT LOGISTIC" if learner == PRIMARY_LEARNER else learner.upper()
                learner_rows.append(f"{name.upper()} & {display_learner} & {block_name(arm, 'Baseline')} & {metric_cells(row)}")
    learner_table = table("tab:same-mode-all-learners", "Task-held-out retrieval across compact logistic, XGBoost, RBF-SVM and a decision tree.",
        "@{}llXrrrrrr@{}", "Data & Learner & Scorer & " + HEADERS, learner_rows)
    lp = factorial_panel(retrieval, "length_presence", "tab:shared-baseline-bst",
        "B/S/T retrieval with the length and fixed-presence Baseline augmentation.",
        "Baseline+L/P adds log-length mean and difference, plus command-presence Jaccard. All B/S/T additions use the same task splits and gallery cutoff policy.")
    rank_rows = []
    error_rows = []
    for name, dataset in retrieval.items():
        if name == "ait":
            rank_rows.append(r"\midrule")
            error_rows.append(r"\midrule")
        for role in ("human", "agent"):
            scores_role = [d[role] for d in dataset["role"].values()]
            e, base, full = [row["metrics"] for row in scores_role]
            rank_rows.append(f"{name.upper()} & {role.title()} & {scores_role[0]['tasks']} & {percent(e['hit1'])} & {percent(base['hit1'])} & {percent(full['hit1'])}")
            cells = " & ".join(" / ".join(percent(stat[k]) for k in ("fmr", "fsr", "cross_mode_fa"))
                                for stat in (e, base, full))
            error_rows.append(f"{name.upper()} & {role.title()} & {cells}")
    leader_note = "The middle arm adds B on CTH and B+T on AIT. Full uses the selected profile."
    rank = table("tab:pairtype-gallery-ranking", "Matched-gallery Hit@1 by query mode.",
                 "@{}lXrrrr@{}", "Data & Query & Tasks & Baseline & Added block & Full", rank_rows, leader_note)
    errors = table("tab:pairtype-guarded-errors", "False merges, false splits and cross-mode false links by query mode.",
                   "@{}lXccc@{}", "Data & Query & Baseline & Added block & Full", error_rows, leader_note)
    work = revise_between(work, r"\subsection{Full same-mode learner comparison}", r"\subsection{Dataset Audit}",
        "\n\n".join((r"\subsection{Full same-mode learner comparison}", learner_table,
        r"\subsection{Length and Presence Control}", lp, r"\FloatBarrier", r"\subsection{Role-Stratified Retrieval}",
        rank, errors, r"\FloatBarrier")))
    ablation_rows = []
    for ds in ("CTH", "AIT"):
        if ds == "AIT":
            ablation_rows.append(r"\midrule")
        values = [pool["nested_ablation_summary"][k][ds]["task_macro_BA"] for k in
                  ("compact_BS", "B_action_families", "B_command_repertoire", "expanded_BS")]
        ablation_rows.append(ds + " task holdout & " + " & ".join(percent(x, 1) for x in values))
    for k, label in (("task_holdout", "AIT timed task holdout"), ("source_holdout", "AIT timed source holdout")):
        summary = pool["ait_timing_ablation"][k]["summary"]
        values = [summary[arm]["AIT"]["task_macro_BA"] for arm in
                  ("compact_BST", "B_action_families_BST", "B_command_repertoire_BST", "expanded_BST")]
        ablation_rows.append(label + " & " + " & ".join(percent(x, 1) for x in values))
    ablation_rows.append(r"\midrule")
    values = [joint["arms"][arm]["task_macro_BA"] for arm in
              ("compact_BS", "generic_action_BS", "integrated_BS", "integrated_BS_with_categories")]
    ablation_rows.append("AIT joint task/source & " + " & ".join(percent(x, 1) for x in values))
    ha = table("tab:ha-classification", "Recorded-source classifier and statistical control across grouped holdouts.",
        "@{}Xrrrr@{}", "Evaluation & Control BA & Selected BA & AUROC & H-FPR / A-FNR", threshold_classifier)
    ha_details = table("tab:ha-classification-features", "Recorded-source classification feature ablation. Values are task-macro balanced accuracy (\%).",
        "@{}Xrrrr@{}", "Evaluation & Statistics & Action families & Fingerprint & Fingerprint+action", ablation_rows)
    name_rows = []
    for key, data in name_free.items():
        if key.startswith("AIT"):
            name_rows.append(r"\midrule")
        name_rows.append(" & ".join([key] + [percent(data[k]["task_macro_BA"], 1) if k in data else "--"
                                           for k in ("B", "S", "BS", "T", "BT", "ST", "BST")]))
    without = table("tab:ha-event-agnostic", "Selected numeric measurements without named command vectors. Values are task-macro balanced accuracy (\%).",
        "@{}Xrrrrrrr@{}", "Evaluation & B & S & B/S & T & B/T & S/T & B/S/T", name_rows)
    transfer_rows = []
    for direction, output in source.items():
        target = output["target"]
        transfer_rows.append(" & ".join((direction.replace("_to_", r"$\to$"), percent(target["task_macro_BA"], 1),
                    f"{target['pooled_AUROC']:.3f}", percent(target["human_fpr"], 1), percent(target["agent_fnr"], 1))))
    trans = table("tab:cross-dataset-ha", "Source-fitted classifier with a shared B/S measurement set.",
        "@{}Xrrrr@{}", "Direction & BA & AUROC & H-FPR & A-FNR", transfer_rows,
        "Model selection uses grouped folds from the source dataset. The common dimension list was developed on both releases.")
    overlap_rows = []
    for name, dataset in retrieval.items():
        if name == "ait":
            overlap_rows.append(r"\midrule")
        full = "BS" if name == "cth" else "BST"
        for lab, data in (("Full", dataset["xgb"][full]), ("Without command overlap", dataset["overlap"]["without"])):
            overlap_rows.append(f"{name.upper()} & {lab} & {metric_cells(data)}")
    overlap = table("tab:bst-length-overlap-controls", "Pairwise symbol-overlap control for the fixed fingerprint.",
        "@{}lXrrrrrr@{}", "Data & Scorer & " + HEADERS, overlap_rows)
    work = revise_between(work, r"\subsection{Recorded-Source Classification Ablations and Transfer}", r"\subsection{Feature and Collection Definitions}",
        "\n\n".join((r"\subsection{Recorded-Source Classification Ablations and Transfer}",
        r"\label{app:ha-results}", ha, ha_details,
        without, trans, r"\FloatBarrier", r"\subsection{Command-Overlap Ablation}", overlap, r"\FloatBarrier")))
    dimension_effects = read(RESULTS / "feature_contributions.json")["contributions"]
    id_rows = []
    previous_block = None
    for dim in BST_DIMENSIONS:
        block = dim.id[0]
        if previous_block is not None and block != previous_block:
            id_rows.append(r"\midrule")
        previous_block = block
        effect = dimension_effects.get(dim.legacy_id)
        status = ("default" if dim.enabled_by_default else
                  "opt-in" if effect is not None else "extension")
        cth = effect["deltas_20"]["cth"] if effect is not None else None
        ait = effect["deltas_20"]["ait"] if effect is not None else None
        def triplet(metrics):
            if metrics is None:
                return "--"
            return "/".join(delta(metrics[key]) for key in ("hit1", "fmr", "no_match_accept"))
        id_rows.append(f"{dim.id} ({dim.legacy_id}, {status}) & {dim.name} & "
                       f"{triplet(cth)} & {triplet(ait)}")
    id_table = table("tab:feature-schema", "Package IDs, selected measurements, and dataset-specific effects.",
        "@{}p{.19\\linewidth}Y>{\\centering\\arraybackslash}p{.20\\linewidth}>{\\centering\\arraybackslash}p{.20\\linewidth}@{}",
        "ID (source; status) & Measurement & \\shortstack{CTH effects\\\\Hit/FMR/NM (pp)} & \\shortstack{AIT effects\\\\Hit/FMR/NM (pp)}", id_rows,
        "Each triplet reports $\\Delta$Hit@1/$\\Delta$FMR/$\\Delta$no-match in percentage points. Default effects compare the selected profile with its leave-one-out variant; opt-in effects compare an addition with the selected profile. Values use matched 20-draw galleries at the 75\\% rejection budget. T is unavailable on CTH. T7--T8 require event durations and remain package extensions.",
        font=r"\small")
    selected_cth_gain = selected["factorial"]["cth"]["Baseline+B+S"]["delta_vs_baseline"]
    selected_ait_gain = selected["factorial"]["ait"]["Baseline+B+S+T"]["delta_vs_baseline"]
    candidate_note = (f"The selected {len(LEGACY_IDS)}-dimension profile maps legacy IDs "
                      + grouped_ids(LEGACY_IDS)
                      + " to public IDs " + public_ranges
                      + f". Table~\\ref{{tab:ait-screen-candidate}} reports the complete 100-draw factorial. Every CTH and AIT arm improves Hit@1 and BA over Baseline. The full profile adds "
                      + delta(selected_cth_gain["hit1"]) + "/" + delta(selected_cth_gain["ba"])
                      + " pp on CTH and " + delta(selected_ait_gain["hit1"]) + "/" + delta(selected_ait_gain["ba"])
                      + " pp on AIT. The nested scorer selects regularization using only training-task galleries.")
    followup = r"""\subsection{AIT-Specific Feature and Scorer Follow-Up}
\label{app:ait-screen}
The Baseline remains the equal-weight mean of command-unigram and action-bigram TF--IDF cosine similarities, with each vocabulary fitted on the training traces. The initial extension screen evaluated B9, S9--S13, and T9, and compared their singleton effects with additions to the then-current 14-dimension profile. That stage identified why strong singleton measurements can become redundant in a joint profile; it was followed by the compact-profile search reported in Table~\ref{tab:ait-screen-candidate}.

\begin{table}[!htbp]
\centering\small
\caption{Initial 20-draw effects of the seven measurement extensions. Values are changes in Hit@1/BA (pp).}
\label{tab:followup-feature-effects}
\begin{tabularx}{\linewidth}{@{}llrXX@{}}
\toprule
\rowcolor{TableHeader}
\tableheadercell{ID (legacy)} & \tableheadercell{Data} & \tableheadercell{Coverage} & \tableheadercell{Singleton vs Baseline} & \tableheadercell{Added to earlier 14-dimension profile} \\
\midrule
\rowcolors{2}{TableStripe}{white}
B9 (B9) & CTH & 84 & +2.99 / -0.58 & +0.47 / -0.66 \\
B9 (B9) & AIT & 109 & +3.48 / +4.09 & -1.01 / -0.51 \\
S9 (S9) & CTH & 64 & +0.53 / +0.32 & -0.18 / -0.66 \\
S9 (S9) & AIT & 106 & +4.97 / +5.09 & +0.68 / -0.23 \\
S10 (S10) & CTH & 64 & +0.29 / +0.23 & +0.76 / -0.03 \\
S10 (S10) & AIT & 109 & +2.85 / +4.55 & -0.25 / +0.31 \\
S11 (S11) & CTH & 64 & +0.65 / +0.32 & +0.47 / -1.90 \\
S11 (S11) & AIT & 109 & +4.82 / +3.94 & -1.36 / -2.20 \\
S12 (S12) & CTH & 84 & +2.97 / +0.08 & -0.25 / -0.12 \\
S12 (S12) & AIT & 109 & +4.45 / +3.70 & -0.10 / -1.36 \\
S13 (S13) & CTH & 84 & +4.19 / -1.25 & +1.34 / -0.74 \\
S13 (S13) & AIT & 109 & +3.39 / +2.72 & -2.56 / -1.86 \\
T9 (T9) & AIT & 87 & +2.34 / +2.16 & +0.30 / +0.36 \\
\bottomrule
\end{tabularx}
\par\vspace{.3em}\begin{minipage}{\linewidth}\footnotesize\raggedright S9 is action-trigram reuse; S10 action-trigram TF--IDF; S11 command-trigram TF--IDF; S12 command-bigram TF--IDF; S13 is the training-task residual after projection on the fixed Baseline similarities. T9 contrasts repeat and switch launch gaps. Each pair is $\Delta$Hit@1/$\Delta$BA. The add-to-profile comparison belongs to the earlier profile screen and is not the selected bst-2 result.\end{minipage}
\end{table}

S14 compares action-category sequences by longest-common-subsequence Dice similarity. T10 divides T9's repeat-versus-switch median log-gap contrast by one plus the trace median log gap. A Baseline-offset logistic residual scorer adds selected evidence to the fixed Baseline log odds. The compact-profile gate requires each pair to beat both corresponding single blocks on Hit@1 and BA, and BST to beat all three pairs.

\begin{table}[!htbp]
\centering\small
\caption{AIT-specific feature and scorer redesign. Minimum factorial margin is in percentage points; a positive value passes every hierarchy comparison.}
\label{tab:ait-redesign-gates}
\begin{tabularx}{\linewidth}{@{}lXrrc@{}}
\toprule
\rowcolor{TableHeader}
\tableheadercell{Candidate} & \tableheadercell{Profile/scorer} & \tableheadercell{20-draw screen} & \tableheadercell{100-draw confirmation} & \tableheadercell{Gate} \\
\midrule
\rowcolors{2}{TableStripe}{white}
Control & Compact logistic, $C=0.02$ & -0.66 & -0.41 & Fail \\
Add S14 & Compact logistic, $C=0.02$ & -2.10 & -- & Fail \\
Add T10 & Compact logistic, $C=0.02$ & -0.67 & -0.57 & Fail \\
Replace T9 with T10 & Compact logistic, $C=0.02$ & -0.66 & -0.71 & Fail \\
Control & Baseline-offset logistic residual & -1.56 & -1.72 & Fail \\
\bottomrule
\end{tabularx}
\par\vspace{.3em}\begin{minipage}{\linewidth}\footnotesize\raggedright The redesigns test the leading compact profiles; none passed the strict shared factorial hierarchy. The 100-draw estimates reuse the same task folds.\end{minipage}
\end{table}

The follow-up tested AIT-leaning masks, timing additions, cutoff calibration, compact models with explicit B/S/T interactions, block-averaged representations, and training-fold regularization. The current __DIMENSION_COUNT__-dimension profile adds __ADDED_IDS__ to the 10-dimension anchor and improves Hit@1 and BA over Baseline in every CTH and AIT arm. Its minimum pair-over-single margins are __CTH_PAIR_MARGIN__ pp on CTH and __AIT_PAIR_MARGIN__ pp on AIT; the AIT full-versus-pair margin is __AIT_FULL_PAIR__ pp. Table~\ref{tab:ait-final-refinements} records the selected profile and measured alternatives.

\begin{table}[!htbp]
\centering\small
\caption{100-draw factorial margins for the selected profile and follow-up readouts.}
\label{tab:ait-final-refinements}
\begin{tabularx}{\linewidth}{@{}p{.18\linewidth}X>{\centering\arraybackslash}p{.12\linewidth}>{\centering\arraybackslash}p{.12\linewidth}>{\centering\arraybackslash}p{.10\linewidth}@{}}
\toprule
\rowcolor{TableHeader}
\tableheadercell{Readout} & \tableheadercell{Selection procedure} & \tableheadercell{CTH (pp)} & \tableheadercell{AIT (pp)} & \tableheadercell{Shared gate} \\
\midrule
\rowcolors{2}{TableStripe}{white}
__SELECTED_PROFILE_ROW__
__PREVIOUS_PROFILE_ROW__
AIT-leaning profile & B4/B7; S4/S6/S7/S8/S9/S11; T3/T9 & -1.26 & -0.22 & Fail \\
BA cutoff & Maximize task-macro BA under the same error ceilings & -0.37 & -0.40 & Fail \\
Block interaction & Add pairwise B/S/T similarity products & -0.37 & -0.40 & Fail \\
Nested $C$ & Alternative mask; training-fold Hit@1/BA & -0.97 & -0.34 & Fail \\
\bottomrule
\end{tabularx}
\par\vspace{.3em}\begin{minipage}{\linewidth}\footnotesize\raggedright Margins use the smallest pair-versus-single or BST-versus-pair difference across Hit@1 and BA. Every selected-profile single, pair, and full arm is above Baseline on both reported metrics; the negative margins capture small non-monotonic interactions. The 100-draw estimates reuse the task folds and measure gallery-sampling variation.\end{minipage}
\end{table}

"""
    selected_row = (f"Selected {len(LEGACY_IDS)}-dim profile & 315 13D masks; top-10 pair-margin beam; "
                    f"100-draw confirmation & "
                    f"{delta(selected_hierarchy['cth'])} & "
                    f"{delta(selected_hierarchy['ait'])} & Fail \\\\")
    previous_row = (f"Prior 10-dim anchor & Fixed-profile 100-draw control & "
                    f"{delta(previous_hierarchy['cth'])} & "
                    f"{delta(previous_hierarchy['ait'])} & Fail \\\\")
    followup = (followup.replace("__SELECTED_PROFILE_ROW__", selected_row)
                .replace("__PREVIOUS_PROFILE_ROW__", previous_row))
    for old, new in {
        "__DIMENSION_COUNT__": str(len(LEGACY_IDS)),
        "__ADDED_IDS__": selected_additions_text,
        "__CTH_PAIR_MARGIN__": f"{100 * selected_pairwise['cth']:+.3f}",
        "__AIT_PAIR_MARGIN__": f"{100 * selected_pairwise['ait']:+.3f}",
        "__AIT_FULL_PAIR__": f"{100 * full_pair_margin(selected['factorial']):+.3f}",
    }.items():
        followup = followup.replace(old, new)
    method_note = r"""The selection began with 22 observed scalar candidates, then tested action-order signatures and timing features. Matched-task one-feature effects and deletions identified a compact 10-dimension anchor. We screened all 315 masks formed by adding one B, one S, and one T measurement, then expanded a top-10 pair-margin beam to 169 14-dimension and 157 15-dimension candidates. Among 100-draw finalists whose every arm improves Hit@1 and BA over Baseline, we selected the profile maximizing the minimum pair-over-single margin across CTH and AIT. The selected __DIMENSION_COUNT__-dimension profile adds __ADDED_IDS__; its margins are __CTH_PAIR_MARGIN__ pp on CTH and __AIT_PAIR_MARGIN__ pp on AIT, compared with __13D_PAIR_MARGIN__ and __15D_PAIR_MARGIN__ pp for the best 13D and 15D finalists. Its combined full-profile BA gain is __SELECTED_JOINT_BA__ pp, with Hit@1/BA gains of __CTH_GAIN__ pp on CTH and __AIT_GAIN__ pp on AIT. The AIT full-versus-pair margin is __AIT_FULL_PAIR__ pp; the appendix reports the candidate comparison and complete factorial.

"""
    for old, new in {
        "__DIMENSION_COUNT__": str(len(LEGACY_IDS)),
        "__LEGACY_IDS__": grouped_ids(LEGACY_IDS),
        "__CTH_GAIN__": delta(selected["factorial"]["cth"]["Baseline+B+S"]["delta_vs_baseline"]["hit1"])
                        + "/" + delta(selected["factorial"]["cth"]["Baseline+B+S"]["delta_vs_baseline"]["ba"]),
        "__AIT_GAIN__": delta(selected["factorial"]["ait"]["Baseline+B+S+T"]["delta_vs_baseline"]["hit1"])
                        + "/" + delta(selected["factorial"]["ait"]["Baseline+B+S+T"]["delta_vs_baseline"]["ba"]),
        "__SELECTED_JOINT_BA__": delta(joint_full_ba_gain(selected)),
        "__CTH_PAIR_MARGIN__": f"{100 * selected_pairwise['cth']:+.3f}",
        "__AIT_PAIR_MARGIN__": f"{100 * selected_pairwise['ait']:+.3f}",
        "__13D_PAIR_MARGIN__": f"{100 * expansion_pairwise[13]:+.3f}",
        "__15D_PAIR_MARGIN__": f"{100 * expansion_pairwise[15]:+.3f}",
        "__AIT_FULL_PAIR__": f"{100 * full_pair_margin(selected['factorial']):+.3f}",
        "__ADDED_IDS__": selected_additions_text,
    }.items():
        method_note = method_note.replace(old, new)
    work = revise_between(work, r"\subsection{Feature and Collection Definitions}", r"\begin{table}[htbp]" + "\n" + r"\centering" + "\n" + r"\caption{Command categories and representative executables.",
        r"\subsection{Feature and Collection Definitions}" + "\n" + method_note.rstrip()
        + "\n\n" + id_table + "\n\n" + expansion_selection_panel(confirmation, selected)
        + "\n\n" + followup + "\n\n" + candidate_note
        + "\n\n" + selected_candidate_panel(retrieval, selected))
    section_start = work.index(r"\subsection{Feature and Collection Definitions}")
    paragraph_start = work.index("The selection began with 22 observed scalar candidates", section_start)
    paragraph_end = work.index("\n\n", paragraph_start)
    work = work[:paragraph_start] + method_note.rstrip() + work[paragraph_end:]
    marker = "Execution-event definitions are in"
    at = work.index(marker)
    commands = r"""The selected scalar profile is bundled in \texttt{attackagent}. The screening and refinement commands are under \path{research/experiments/bst_dimension_selection/}. The fixed-profile retrieval, source-label readouts, and plot summaries are under \path{research/results/bst_selected_paper/}. The output records the legacy and current dimension IDs.

"""
    if commands not in work:
        work = work[:at] + commands + work[at:]
    work = work.replace("The appendix reports the fortified length/presence reference and learner comparisons.",
                        "The appendix gives the full learner comparison and length/presence control.")
    work = work.replace("\\begin{table}[htbp]\n\\begin{table}[htbp]\n", "\\begin{table}[htbp]\n")
    for stale in ("52.91", "52.82", "candidate-2", "complete 22-measurement", "3.56 points"):
        if stale in work:
            raise ValueError(f"Stale current-configuration reference: {stale}")
    return work


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PAPER)
    args = parser.parse_args()
    data = rewrite()
    args.output.write_text(data)


if __name__ == "__main__":
    main()
