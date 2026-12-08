#!/usr/bin/env python3
"""Build Figure 9: H/A evidence across task, source, and dataset holdouts."""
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
PREDICTIONS = ROOT / "research/results/human_agent_bst_v3/pooled/ait_timed_source_ablation_predictions.csv"
FIG_DIR = ROOT / "research/paper/figures"
OUT = ROOT / "research/results/human_agent_bst_v3/pooled/fig9_method_evidence_v2_provenance.json"

NAVY = "#203743"
TEAL = "#268c8b"
ORANGE = "#d17b35"
BLUE = "#5276a7"
MUTED = "#617684"
GRID = "#dce5e8"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7,
    "axes.titlesize": 8,
    "axes.labelsize": 7,
    "xtick.labelsize": 6.2,
    "ytick.labelsize": 6.2,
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


def group_rates(rows: list[dict[str, str]]) -> tuple[dict[str, float], float, float, float]:
    by_source: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_source[row["source"]].append(row)
    rates: dict[str, float] = {}
    human, agent = [], []
    for source, source_rows in sorted(by_source.items()):
        labels = {int(row["label"]) for row in source_rows}
        if len(labels) != 1:
            raise ValueError(f"Source group {source} contains both labels")
        label = labels.pop()
        rate = float(np.mean([int(row["prediction"]) == label for row in source_rows]))
        rates[source] = rate
        (agent if label else human).append(rate)
    return rates, float(np.mean(human)), float(np.mean(agent)), float((np.mean(human) + np.mean(agent)) / 2)


def metric(results: dict, family: str, arm: str, dataset: str) -> dict:
    return results[family][arm][dataset]


def style_axis(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color=GRID, linewidth=0.55, zorder=0)
    ax.tick_params(axis="both", length=0, pad=3)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    results = json.loads(RESULTS.read_text())
    with PREDICTIONS.open(newline="") as handle:
        prediction_rows = list(csv.DictReader(handle))
    source_rows: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in prediction_rows:
        if row["panel"] == "AIT_T_source_holdout":
            source_rows[row["arm"]].append(row)

    core_rows = source_rows["compact_BST"]
    repertoire_rows = source_rows["B_command_repertoire_BST"]
    if len(core_rows) != 109 or len(repertoire_rows) != 109:
        raise ValueError("Expected one out-of-fold prediction per AIT run and arm")
    core_rates, core_h, core_a, core_macro = group_rates(core_rows)
    repertoire_rates, rep_h, rep_a, rep_macro = group_rates(repertoire_rows)
    if set(core_rates) != set(repertoire_rates):
        raise ValueError("Source folds differ across feature arms")

    fig = plt.figure(figsize=(7.15, 3.55))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.32, 1.48, 1.22], wspace=0.43)
    fig.text(0.075, 0.975,
             "Repertoire-aware B/S(/T) improves held-out recognition within both releases",
             ha="left", va="top", fontsize=8.1, fontweight="bold", color=NAVY)
    fig.text(0.075, 0.942,
             "Cross-release transfer remains limited (62.7% / 54.6% task-macro BA).",
             ha="left", va="top", fontsize=6.3, color=MUTED)

    # A: leave out Human participants and Agent model families.
    ax = fig.add_subplot(gs[0, 0])
    source_names = sorted(core_rates)
    source_label = {row["source"]: int(row["label"]) for row in core_rows}
    human_names = sorted(name for name in source_names if source_label[name] == 0)
    agent_names = sorted(set(source_names) - set(human_names))
    ordered = human_names + agent_names
    labels = [f"H{i + 1}" for i in range(len(human_names))] + [f"A{i + 1}" for i in range(len(agent_names))]
    x = np.arange(len(ordered))
    for i, name in enumerate(ordered):
        ax.plot([x[i], x[i]], [100 * core_rates[name], 100 * repertoire_rates[name]],
                color="#b8c4c8", linewidth=0.9, zorder=1)
    ax.scatter(x - 0.055, [100 * core_rates[name] for name in ordered], s=21,
               marker="s", color=ORANGE, edgecolor="white", linewidth=0.35, zorder=3)
    ax.scatter(x + 0.055, [100 * repertoire_rates[name] for name in ordered], s=23,
               marker="o", color=TEAL, edgecolor="white", linewidth=0.35, zorder=4)
    ax.axvline(len(human_names) - 0.5, color=GRID, lw=0.9)
    ax.axhline(50, color=MUTED, lw=0.75, ls=(0, (3, 2)), zorder=0)
    ax.set_ylim(0, 128)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlim(-0.55, len(ordered) - 0.45)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Accuracy in held-out group (%)")
    ax.set_title("A · AIT source groups", loc="left", fontweight="bold", pad=6)
    ax.text(0.02, 0.98,
            f"Source-macro BA  {100 * core_macro:.1f} → {100 * rep_macro:.1f}%\n"
            f"Human groups  {100 * core_h:.1f} → {100 * rep_h:.1f}%   ·   Agent groups  {100 * core_a:.1f} → {100 * rep_a:.1f}%",
            transform=ax.transAxes, ha="left", va="top", fontsize=5.05,
            color=NAVY, bbox={"boxstyle": "round,pad=.24", "facecolor": "white", "edgecolor": GRID, "alpha": .94})
    ax.grid(axis="y", color=GRID, linewidth=0.55)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.tick_params(axis="x", length=0, pad=3)
    ax.tick_params(axis="y", length=0, pad=3)

    # B: task-held-out ablation from both releases.
    axb = fig.add_subplot(gs[0, 1])
    ablation = results["nested_ablation_summary"]
    arm_specs = [
        ("compact_BS", ORANGE, "s", 0.18),
        ("B_command_repertoire", BLUE, "D", 0.0),
        ("expanded_BS", TEAL, "o", -0.18),
    ]
    y_centers = {"CTH": 1, "AIT": 0}
    for dataset, y_center in y_centers.items():
        for arm, color, marker, offset in arm_specs:
            m = metric(results, "nested_ablation_summary", arm, dataset)
            value = 100 * m["task_macro_BA"]
            low, high = [100 * v for v in m["task_ci95"]]
            axb.errorbar(value, y_center + offset,
                         xerr=[[value - low], [high - value]],
                         fmt=marker, color=color, mfc=color, mec="white",
                         mew=0.35, ms=4.0, capsize=1.8, lw=0.9, zorder=3)
            axb.text(high + 0.8, y_center + offset, f"{value:.1f}",
                     ha="left", va="center", fontsize=5.0, color=color)
    axb.set_xlim(48, 102)
    axb.set_xticks([50, 60, 70, 80, 90, 100])
    axb.set_ylim(-0.48, 1.48)
    axb.set_yticks([1, 0], ["CTH (54)", "AIT (12)"])
    axb.axhline(0.5, color=GRID, lw=0.8)
    axb.set_xlabel("Task-macro BA (%)")
    axb.set_title("B · Task-held-out ablation", loc="left", fontweight="bold", pad=6)
    style_axis(axb)
    axb.spines["left"].set_visible(False)
    axb.tick_params(axis="y", pad=4)

    # C: strict bidirectional dataset transfer; models are selected on source only.
    axc = fig.add_subplot(gs[0, 2])
    transfers = [
        ("AIT → CTH\n54 tasks", results["cross_dataset_transfer"]["AIT_to_CTH"], "CTH"),
        ("CTH → AIT\n12 tasks", results["cross_dataset_transfer"]["CTH_to_AIT"], "AIT"),
    ]
    y = np.arange(len(transfers))[::-1]
    for yi, (label, entry, target) in zip(y, transfers):
        core = entry["compact_BS_summary"][target]
        selected = entry["selected_summary"][target]
        for offset, m, color, marker in [(0.11, core, ORANGE, "s"), (-0.11, selected, TEAL, "o")]:
            value = 100 * m["task_macro_BA"]
            low, high = [100 * v for v in m["task_ci95"]]
            axc.errorbar(value, yi + offset,
                         xerr=[[value - low], [high - value]],
                         fmt=marker, color=color, mfc=color, mec="white",
                         mew=0.35, ms=4.0, capsize=1.8, lw=0.9, zorder=3)
            axc.text(high + 0.8, yi + offset, f"{value:.1f}",
                     ha="left", va="center", fontsize=5.0, color=color)
    axc.axvline(50, color=MUTED, lw=0.75, ls=(0, (3, 2)), zorder=0)
    axc.set_yticks(y, [row[0] for row in transfers])
    axc.set_xlim(35, 82)
    axc.set_xticks([40, 50, 60, 70, 80])
    axc.set_xlabel("Task-macro BA (%)")
    axc.set_title("C · Strict dataset transfer", loc="left", fontweight="bold", pad=6)
    style_axis(axc)
    axc.spines["left"].set_visible(False)
    axc.tick_params(axis="y", pad=4)

    handles = [
        Line2D([0], [0], marker="s", color="white", markerfacecolor=ORANGE,
               markeredgecolor=ORANGE, markersize=4.3, label="Core B/S(/T)"),
        Line2D([0], [0], marker="D", color="white", markerfacecolor=BLUE,
               markeredgecolor=BLUE, markersize=4.0, label="B with command repertoire"),
        Line2D([0], [0], marker="o", color="white", markerfacecolor=TEAL,
               markeredgecolor=TEAL, markersize=4.3, label="Repertoire-aware B/S(/T)"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.52, 0.095),
               ncol=3, frameon=False, fontsize=5.8, handletextpad=0.3,
               columnspacing=0.9)
    fig.text(0.995, 0.022,
             "Source holdout: 6 Human participants + 3 Agent families; tasks overlap. Transfer models selected on source data. Whiskers: task bootstrap.",
             ha="right", va="bottom", fontsize=5.1, color=MUTED)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.865, bottom=0.265)

    base = FIG_DIR / "ha-recognition-method-evidence-v2"
    for ext in ("pdf", "svg", "png"):
        fig.savefig(base.with_suffix(f".{ext}"), dpi=300 if ext == "png" else None)
    plt.close(fig)

    provenance = {
        "results_sha256": digest(RESULTS),
        "source_predictions_sha256": digest(PREDICTIONS),
        "source_holdout": {
            "n_runs": len(core_rows), "human_groups": len(human_names), "agent_groups": len(agent_names),
            "core_BST_source_macro_BA": core_macro,
            "repertoire_BST_source_macro_BA": rep_macro,
            "core_BST_group_rates": {label: core_rates[name] for label, name in zip(labels, ordered)},
            "repertoire_BST_group_rates": {label: repertoire_rates[name] for label, name in zip(labels, ordered)},
        },
        "task_holdout_ablation": {
            dataset: {
                arm: metric(results, "nested_ablation_summary", arm, dataset)["task_macro_BA"]
                for arm, _, _, _ in arm_specs
            }
            for dataset in ("CTH", "AIT")
        },
        "strict_transfer": {
            direction: {
                "core_BS": item["compact_BS_summary"][target]["task_macro_BA"],
                "source_selected_BS": item["selected_summary"][target]["task_macro_BA"],
            }
            for direction, item, target in [
                ("AIT_to_CTH", results["cross_dataset_transfer"]["AIT_to_CTH"], "CTH"),
                ("CTH_to_AIT", results["cross_dataset_transfer"]["CTH_to_AIT"], "AIT"),
            ]
        },
        "interpretation": "Within-release task and source-group holdouts support bounded H/A source-label utility; strict cross-dataset transfer remains limited.",
    }
    OUT.write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n")
    print(base)
    print(json.dumps(provenance["task_holdout_ablation"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
