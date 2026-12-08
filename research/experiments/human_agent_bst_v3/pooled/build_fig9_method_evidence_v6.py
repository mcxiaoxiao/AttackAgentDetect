#!/usr/bin/env python3
"""Build Figure 9: held-out recognition evidence and its transfer limits."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[4]
RESULTS = ROOT / "research/results/human_agent_bst_v3/pooled/results.json"
SOURCE_PREDICTIONS = ROOT / "research/results/human_agent_bst_v3/pooled/ait_timed_source_ablation_predictions.csv"
TRACEML = ROOT / "research/results/human_agent_bst_v3/traceml_external/metrics.json"
ARC3 = ROOT / "research/results/human_agent_bst_v3/arc3_external/metrics.json"
FIG_DIR = ROOT / "research/paper/figures"
OUT = ROOT / "research/results/human_agent_bst_v3/pooled/fig9_method_evidence_v6_provenance.json"

NAVY = "#203743"
TEAL = "#268c8b"
ORANGE = "#d17b35"
BLUE = "#5276a7"
GRAY = "#89979c"
MUTED = "#617684"
GRID = "#dce5e8"

COLORS = {
    "compact_BS": ORANGE,
    "B_command_repertoire": BLUE,
    "expanded_BS": TEAL,
    "length": GRAY,
    "B": BLUE,
    "B+S": TEAL,
    "B_composition": "#8db6cf",
    "B_composition+S": "#7669ad",
    "B/S": TEAL,
}
MARKERS = {
    "compact_BS": "s",
    "B_command_repertoire": "D",
    "expanded_BS": "o",
    "length": "x",
    "B": "s",
    "B+S": "o",
    "B_composition": "s",
    "B_composition+S": "o",
    "B/S": "D",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7,
    "axes.titlesize": 8,
    "axes.labelsize": 7,
    "xtick.labelsize": 6.2,
    "ytick.labelsize": 6.0,
    "text.color": NAVY,
    "axes.labelcolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.edgecolor": GRID,
    "axes.linewidth": 0.65,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.bbox": "tight",
})


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def style_axis(ax, *, ygrid: bool = False) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y" if ygrid else "x", color=GRID, linewidth=0.55, zorder=0)
    ax.tick_params(axis="both", length=0, pad=3)


def group_rates(rows: list[dict[str, str]]) -> tuple[dict[str, float], dict[str, int], float, float, float]:
    by_source: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_source[row["source"]].append(row)
    rates: dict[str, float] = {}
    labels: dict[str, int] = {}
    human, agent = [], []
    for source, source_rows in sorted(by_source.items()):
        source_labels = {int(row["label"]) for row in source_rows}
        if len(source_labels) != 1:
            raise ValueError(f"Source group {source} contains both labels")
        label = source_labels.pop()
        rate = float(np.mean([int(row["prediction"]) == label for row in source_rows]))
        rates[source], labels[source] = rate, label
        (agent if label else human).append(rate)
    return rates, labels, float(np.mean(human)), float(np.mean(agent)), float((np.mean(human) + np.mean(agent)) / 2)


def add_labeled_point(ax, metric: dict, y: float, color: str, marker: str,
                      *, label: bool = True, fontsize: float = 5.4) -> None:
    value = 100 * metric["task_macro_BA"]
    low, high = [100 * v for v in metric["task_ci95"]]
    ax.errorbar(
        value, y, xerr=[[value - low], [high - value]], fmt=marker,
        color=color, mfc=color, mec="white", mew=0.35,
        ms=4.0, capsize=1.8, lw=0.9, zorder=3,
    )
    if label:
        ax.text(high + 0.75, y, f"{value:.1f}", ha="left", va="center",
                fontsize=fontsize, color=color)
    return None


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    results = json.loads(RESULTS.read_text())
    traceml = json.loads(TRACEML.read_text())
    arc3 = json.loads(ARC3.read_text())
    with SOURCE_PREDICTIONS.open(newline="") as handle:
        source_prediction_rows = list(csv.DictReader(handle))
    source_rows: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in source_prediction_rows:
        if row["panel"] == "AIT_T_source_holdout":
            source_rows[row["arm"]].append(row)

    core_rows = source_rows["compact_BST"]
    repertoire_rows = source_rows["B_command_repertoire_BST"]
    if len(core_rows) != 109 or len(repertoire_rows) != 109:
        raise ValueError("Expected one out-of-fold prediction per AIT run and arm")
    core_rates, source_labels, core_h, core_a, core_macro = group_rates(core_rows)
    repertoire_rates, repertoire_labels, rep_h, rep_a, rep_macro = group_rates(repertoire_rows)
    if set(core_rates) != set(repertoire_rates) or source_labels != repertoire_labels:
        raise ValueError("Source holdout groups differ across feature arms")

    figure = plt.figure(figsize=(7.12, 7.0))
    grid = figure.add_gridspec(
        3, 2, width_ratios=[1.16, 1.0], height_ratios=[1.0, 1.0, 1.35],
        left=0.095, right=0.985, top=0.885, bottom=0.145,
        hspace=0.60, wspace=0.43,
    )
    figure.text(
        0.095, 0.973,
        "Integrated fingerprints help within-source recognition; transfer remains limited",
        ha="left", va="top", fontsize=8.4, fontweight="bold", color=NAVY,
    )
    figure.text(
        0.095, 0.934,
        "External action tests add bounded support; strict host-log transfer remains limited.",
        ha="left", va="top", fontsize=6.7, color=MUTED,
    )

    # A: task-held-out ablation in the two host-log releases.
    ax = figure.add_subplot(grid[0, 0])
    ablation = results["nested_ablation_summary"]
    arm_order = ["compact_BS", "B_command_repertoire", "expanded_BS"]
    rows = [
        ("CTH · B/S, no command IDs", "CTH", "compact_BS"),
        ("CTH · B: command repertoire", "CTH", "B_command_repertoire"),
        ("CTH · Integrated B/S", "CTH", "expanded_BS"),
        ("AIT · B/S, no command IDs", "AIT", "compact_BS"),
        ("AIT · B: command repertoire", "AIT", "B_command_repertoire"),
        ("AIT · Integrated B/S", "AIT", "expanded_BS"),
    ]
    y_positions = np.arange(len(rows))[::-1]
    for y, (_, dataset, arm) in zip(y_positions, rows):
        m = results["nested_ablation_summary"][arm][dataset]
        add_labeled_point(ax, m, float(y), COLORS[arm], MARKERS[arm], fontsize=5.0)
    ax.axvline(50, color=MUTED, lw=0.7, ls=(0, (3, 2)), zorder=0)
    ax.axhline(2.5, color=GRID, lw=0.75)
    ax.set_xlim(48, 104)
    ax.set_xticks([50, 60, 70, 80, 90, 100])
    ax.set_ylim(-0.55, 5.55)
    ax.set_yticks(y_positions, [r[0] for r in rows])
    ax.set_xlabel("Task-macro BA (%)")
    ax.set_title("A · Task-held-out feature-arm ablation", loc="left", fontweight="bold", pad=6)
    style_axis(ax)
    ax.spines["left"].set_visible(False)

    # B: AIT participant/model-family holdout, tasks may overlap.
    axb = figure.add_subplot(grid[0, 1])
    source_names = sorted(core_rates)
    human_names = sorted(name for name in source_names if source_labels[name] == 0)
    agent_names = sorted(set(source_names) - set(human_names))
    ordered = human_names + agent_names
    source_tick_labels = [f"H{i + 1}" for i in range(len(human_names))] + [
        f"A{i + 1}" for i in range(len(agent_names))
    ]
    x = np.arange(len(ordered))
    for i, name in enumerate(ordered):
        axb.plot(
            [x[i] - 0.06, x[i] + 0.06],
            [100 * core_rates[name], 100 * repertoire_rates[name]],
            color="#b8c4c8", linewidth=0.9, zorder=1,
        )
    axb.scatter(x - 0.06, [100 * core_rates[name] for name in ordered],
                s=21, marker="s", color=ORANGE, edgecolor="white", linewidth=0.35, zorder=3)
    axb.scatter(x + 0.06, [100 * repertoire_rates[name] for name in ordered],
                s=23, marker="o", color=TEAL, edgecolor="white", linewidth=0.35, zorder=4)
    axb.axhline(50, color=MUTED, lw=0.7, ls=(0, (3, 2)), zorder=0)
    axb.axvline(len(human_names) - 0.5, color=GRID, lw=0.8)
    axb.set_xlim(-0.55, len(ordered) - 0.45)
    axb.set_ylim(0, 130)
    axb.set_yticks([0, 25, 50, 75, 100])
    axb.set_xticks(x, source_tick_labels)
    axb.set_ylabel("Group accuracy (%)")
    axb.set_title("B · AIT source-group holdout", loc="left", fontweight="bold", pad=6)
    axb.text(
        0.03, 0.97,
        f"Source-macro BA  {100 * core_macro:.1f} → {100 * rep_macro:.1f}%\n"
        f"Human  {100 * core_h:.1f} → {100 * rep_h:.1f}% · Agent  {100 * core_a:.1f} → {100 * rep_a:.1f}%",
        transform=axb.transAxes, ha="left", va="top", fontsize=5.2, color=NAVY,
        bbox={"boxstyle": "round,pad=.22", "facecolor": "white", "edgecolor": GRID, "alpha": .94},
    )
    axb.grid(axis="y", color=GRID, linewidth=0.5, zorder=0)
    axb.spines[["left", "bottom"]].set_visible(False)
    axb.tick_params(axis="x", length=0, pad=3)
    axb.tick_params(axis="y", length=0, pad=3)

    # C: strict transfer; the near-chance result is intentionally visible.
    axc = figure.add_subplot(grid[1, 0])
    transfer_specs = [
        ("AIT → CTH · core", "AIT_to_CTH", "CTH", "compact_BS_summary", "compact_BS"),
        ("AIT → CTH · integrated", "AIT_to_CTH", "CTH", "selected_summary", "expanded_BS"),
        ("CTH → AIT · core", "CTH_to_AIT", "AIT", "compact_BS_summary", "compact_BS"),
        ("CTH → AIT · integrated", "CTH_to_AIT", "AIT", "selected_summary", "expanded_BS"),
    ]
    for y, (label, direction, target, summary_key, arm) in zip(range(3, -1, -1), transfer_specs):
        metric = results["cross_dataset_transfer"][direction][summary_key][target]
        add_labeled_point(axc, metric, float(y), COLORS[arm], MARKERS[arm], fontsize=5.0)
    axc.axvline(50, color=MUTED, lw=0.7, ls=(0, (3, 2)), zorder=0)
    axc.axhline(1.5, color=GRID, lw=0.75)
    axc.set_xlim(35, 82)
    axc.set_xticks([40, 50, 60, 70, 80])
    axc.set_ylim(-0.55, 3.55)
    axc.set_yticks(range(4), [row[0] for row in transfer_specs[::-1]])
    axc.set_xlabel("Target-task BA (%)")
    axc.set_title("C · Strict host-log transfer", loc="left", fontweight="bold", pad=6)
    style_axis(axc)
    axc.spines["left"].set_visible(False)

    # D: external annotated action sequences, plotted separately from host logs.
    axd = figure.add_subplot(grid[1, 1])
    macro_rows = {
        (row["protocol"], row["arm"]): row
        for row in traceml["summaries"] if row["competition"] == "macro"
    }
    competition_rows: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in traceml["summaries"]:
        if row["competition"] != "macro":
            competition_rows[(row["protocol"], row["arm"])].append(row)
    trace_specs = [
        ("Full · length", "full trajectory", "length"),
        ("Full · B comp.", "full trajectory", "B_composition"),
        ("Full · B", "full trajectory", "B"),
        ("Full · B comp.+S", "full trajectory", "B_composition+S"),
        ("Full · B/S", "full trajectory", "B/S"),
        ("4-step · length", "fixed 4-version prefix", "length"),
        ("4-step · B comp.", "fixed 4-version prefix", "B_composition"),
        ("4-step · B", "fixed 4-version prefix", "B"),
        ("4-step · B comp.+S", "fixed 4-version prefix", "B_composition+S"),
        ("4-step · B/S", "fixed 4-version prefix", "B/S"),
    ]
    jitter = np.linspace(-0.095, 0.095, 7)
    trace_macro: dict[str, dict[str, float]] = defaultdict(dict)
    for y, (label, protocol, arm) in zip(range(len(trace_specs) - 1, -1, -1), trace_specs):
        rows_for_arm = competition_rows[(protocol, arm)]
        if len(rows_for_arm) != 7:
            raise ValueError(f"Expected seven competition rows for {protocol}/{arm}")
        color, marker = COLORS[arm], MARKERS[arm]
        values = np.asarray([100 * row["balanced_accuracy"] for row in rows_for_arm])
        mean = 100 * macro_rows[(protocol, arm)]["balanced_accuracy"]
        axd.hlines(y, float(values.min()), float(values.max()), color=color, lw=0.75, alpha=0.6, zorder=1)
        axd.scatter(values, y + jitter, s=7, marker="o", color=color, alpha=0.48,
                    linewidth=0, zorder=2)
        if marker == "x":
            axd.scatter([mean], [y], s=25, marker=marker, color=color,
                        linewidth=0.8, zorder=4)
        else:
            axd.scatter([mean], [y], s=25, marker=marker, color=color, edgecolor="white",
                        linewidth=0.4, zorder=4)
        axd.text(max(float(values.max()), mean) + 0.65, y, f"{mean:.1f}",
                 ha="left", va="center", fontsize=5.0, color=color)
        trace_macro[protocol][arm] = mean
    axd.axhline(4.5, color=GRID, lw=0.75)
    axd.set_xlim(40, 105)
    axd.set_xticks([40, 60, 80, 100])
    axd.set_ylim(-0.55, len(trace_specs) - 0.45)
    axd.set_yticks(range(len(trace_specs)), [row[0] for row in trace_specs[::-1]])
    axd.set_xlabel("Competition-macro BA (%)")
    axd.set_title("D · TraceML annotated action traces", loc="left", fontweight="bold", pad=6)
    style_axis(axd)
    axd.spines["left"].set_visible(False)

    # E: paired ARC3 action sequences, separate from host telemetry. This
    # displays the full B definition (composition + activity volume) and the
    # order block as a clean ablation under two held-out-group protocols.
    subgrid = grid[2, :].subgridspec(1, 2, wspace=0.38)
    arc_specs = [
        ("B/S", "B/S"),
        ("B", "B"),
        ("B composition + S", "B_composition+S"),
        ("B composition", "B_composition"),
        ("S", "S"),
        ("Length only", "length"),
    ]
    arc_rows = [
        ("Game-held-out", "leave_one_game_out"),
        ("Joint game + source-group holdout", "joint_game_source_holdout"),
    ]
    arc_axes = [figure.add_subplot(subgrid[0, 0]), figure.add_subplot(subgrid[0, 1])]
    arc3_values: dict[str, dict[str, dict[str, float]]] = {}
    for ax_e, (split_label, split_key) in zip(arc_axes, arc_rows):
        arms = arc3["metrics"]["all_outcomes"][split_key]
        ys = np.arange(len(arc_specs))[::-1]
        for y, (arm_label, arm) in zip(ys, arc_specs):
            metric = arms[arm]
            value = 100 * metric["task_macro_BA"]
            low, high = [100 * v for v in metric["task_macro_BA_95pct_task_bootstrap"]]
            color = {
                "B/S": TEAL,
                "B": BLUE,
                "B_composition+S": "#7669ad",
                "B_composition": "#8db6cf",
                "S": ORANGE,
                "length": GRAY,
            }[arm]
            marker = {"length": "x", "S": "^", "B/S": "D", "B_composition+S": "o", "B_composition": "s", "B": "s"}[arm]
            ax_e.errorbar(
                value, y, xerr=[[value - low], [high - value]], fmt=marker,
                color=color, mfc=color, mec="white", mew=0.35,
                ms=3.7, capsize=1.4, lw=0.8, zorder=3,
            )
            ax_e.text(high + 0.55, y, f"{value:.1f}", ha="left", va="center",
                      fontsize=4.7, color=color)
            arc3_values.setdefault(split_key, {})[arm] = {
                "task_macro_BA": metric["task_macro_BA"],
                "task_ci95": metric["task_macro_BA_95pct_task_bootstrap"],
            }
        ax_e.axvline(50, color=MUTED, lw=0.65, ls=(0, (3, 2)), zorder=0)
        ax_e.set_xlim(46, 91)
        ax_e.set_xticks([50, 60, 70, 80, 90])
        ax_e.set_ylim(-0.55, len(arc_specs) - 0.45)
        ax_e.set_yticks(ys, [row[0] for row in arc_specs])
        ax_e.set_xlabel("Task-macro BA (%)")
        ax_e.set_title(split_label, loc="left", fontweight="bold", pad=4, fontsize=6.8)
        style_axis(ax_e)
        ax_e.spines["left"].set_visible(False)
        ax_e.tick_params(axis="y", labelsize=5.1, pad=2)
    arc_axes[0].set_title("E · Leave-one-game-out", loc="left", fontweight="bold", pad=4, fontsize=6.8)
    arc_axes[1].set_title("Joint game + source-group holdout", loc="left", fontweight="bold", pad=4, fontsize=6.8)

    host_handles = [
        Line2D([0], [0], marker="s", color="white", markerfacecolor=ORANGE,
               markeredgecolor=ORANGE, markersize=4.0, label="B/S(/T) without named commands"),
        Line2D([0], [0], marker="D", color="white", markerfacecolor=BLUE,
               markeredgecolor=BLUE, markersize=3.8, label="Command presence in B"),
        Line2D([0], [0], marker="o", color="white", markerfacecolor=TEAL,
               markeredgecolor=TEAL, markersize=4.0, label="B/S(/T) with command/family evidence"),
    ]
    figure.legend(handles=host_handles, loc="lower center", bbox_to_anchor=(0.49, 0.062),
                  ncol=3, frameon=False, fontsize=5.8, handletextpad=0.3,
                  columnspacing=0.9)
    figure.text(
        0.985, 0.018,
        "ARC3 joint holdout excludes games and source groups; both external datasets use different action interfaces from host logs.",
        ha="right", va="bottom", fontsize=5.0, color=MUTED,
    )

    base = FIG_DIR / "ha-recognition-method-evidence-v6"
    for ext in ("pdf", "svg", "png"):
        figure.savefig(base.with_suffix(f".{ext}"), dpi=300 if ext == "png" else None)
    plt.close(figure)

    provenance = {
        "inputs_sha256": {
            "pooled_results": digest(RESULTS),
            "ait_source_predictions": digest(SOURCE_PREDICTIONS),
            "traceml_metrics": digest(TRACEML),
            "arc3_metrics": digest(ARC3),
        },
        "panels": {
            "A_task_holdout": {
                dataset: {
                    arm: results["nested_ablation_summary"][arm][dataset]["task_macro_BA"]
                    for arm in arm_order
                }
                for dataset in ("CTH", "AIT")
            },
            "B_AIT_source_groups": {
                "core_source_macro_BA": core_macro,
                "repertoire_source_macro_BA": rep_macro,
                "core_group_accuracy": {tick: core_rates[name] for tick, name in zip(source_tick_labels, ordered)},
                "repertoire_group_accuracy": {tick: repertoire_rates[name] for tick, name in zip(source_tick_labels, ordered)},
                "human_source_groups": len(human_names),
                "agent_model_groups": len(agent_names),
            },
            "C_strict_transfer": {
                "AIT_to_CTH": results["cross_dataset_transfer"]["AIT_to_CTH"]["selected_summary"]["CTH"]["task_macro_BA"],
                "CTH_to_AIT": results["cross_dataset_transfer"]["CTH_to_AIT"]["selected_summary"]["AIT"]["task_macro_BA"],
            },
            "D_traceml": {
                protocol: {
                    arm: macro_rows[(protocol, arm)]["balanced_accuracy"]
                    for arm in ("length", "B_composition", "B", "B_composition+S", "B/S")
                }
                for protocol in ("full trajectory", "fixed 4-version prefix")
            },
            "E_arc3": {
                split: values for split, values in arc3_values.items()
            },
        },
        "interpretation": (
            "Integrated host B/S(/T) improves task-held-out source-label classification within CTH and AIT; "
            "AIT participant/model-family holdout is positive but task-overlapping; strict cross-release host-log "
            "transfer remains limited. TraceML supports order-aware action-sequence transfer on full trajectories, "
            "but the gain is not retained on the fixed four-transition prefix. ARC3 provides a separate paired-game "
            "action-sequence test: full B/S adds 2.7 points over B in leave-one-game-out and 2.6 points in "
            "joint game/source-group holdout; the paired interval for the latter includes zero. The joint split "
            "prevents task and source-group overlap but retains the Human UI versus Agent replay difference."
        ),
    }
    OUT.write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n")
    print(base)
    print(json.dumps(provenance["panels"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
