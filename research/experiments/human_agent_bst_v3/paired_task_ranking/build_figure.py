#!/usr/bin/env python3
"""Publication plot for same-task H/A pairwise ranking and transfer."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[4]
RESULTS = ROOT / "research/results/human_agent_bst_v3/paired_task_ranking/metrics.json"
PAPER = ROOT / "research/paper/figures"
PAPER.mkdir(parents=True, exist_ok=True)

NAVY = "#17324f"
TEAL = "#238b8e"
ORANGE = "#d17b35"
BLUE = "#4b86a5"
MUTED = "#64758a"
GRID = "#d9e2ec"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.0,
    "axes.titlesize": 8.3, "axes.labelsize": 7.1,
    "xtick.labelsize": 6.4, "ytick.labelsize": 6.0,
    "text.color": NAVY, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "axes.linewidth": 0.7,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "savefig.bbox": "tight",
})


def point(ax, metric: dict, y: float, color: str, marker: str):
    value = 100 * metric["task_pairwise_accuracy"]
    lo, hi = [100 * x for x in metric["task_bootstrap_ci95"]]
    ax.errorbar(value, y, xerr=[[value - lo], [hi - value]], fmt=marker,
                ms=4.5, capsize=2.2, lw=1.25, color=color,
                mfc=color, mec=color, zorder=3)


def transfer_point(ax, metric: dict, y: float, color: str, marker: str):
    value = 100 * metric["target_task_pairwise_accuracy"]
    lo, hi = [100 * x for x in metric["target_task_bootstrap_ci95"]]
    ax.errorbar(value, y, xerr=[[value - lo], [hi - value]], fmt=marker,
                ms=4.5, capsize=2.2, lw=1.25, color=color,
                mfc=color, mec=color, zorder=3)


def main():
    data = json.loads(RESULTS.read_text())
    within = data["results"]
    arm_names = {
        "compact_BS": "Compact B/S",
        "command_repertoire": "B command repertoire",
        "BS_plus_repertoire": "B/S + repertoire",
        "BS_plus_categories": "B/S + action families",
        "expanded_BS": "Expanded B/S",
        "compact_BST": "Compact B/S/T (AIT)",
        "expanded_BST": "Expanded B/S/T (AIT)",
    }
    plot_arms = list(arm_names)
    fig, (ax0, ax1) = plt.subplots(
        1, 2, figsize=(7.05, 3.35), gridspec_kw={"width_ratios": [1.08, 1.0]})

    y0 = np.arange(len(plot_arms))[::-1]
    for y, arm in zip(y0, plot_arms):
        if arm in within["CTH"]["arms"]:
            point(ax0, within["CTH"]["arms"][arm], y + 0.105, TEAL, "o")
        if arm in within["AIT"]["arms"]:
            point(ax0, within["AIT"]["arms"][arm], y - 0.105, ORANGE, "s")
    ax0.set_yticks(y0, [arm_names[arm] for arm in plot_arms])
    ax0.set_xlim(50, 101)
    ax0.set_xticks([50, 60, 70, 80, 90, 100])
    ax0.set_ylim(-0.55, len(plot_arms) - 0.45)
    ax0.axvline(50, color=MUTED, lw=0.8, ls=(0, (3, 3)), alpha=0.85, zorder=0)
    ax0.set_xlabel("Task-macro pairwise accuracy (%)")
    ax0.set_title("A  Held-out task · same-dataset", loc="left", weight="bold", color=NAVY)
    ax0.grid(axis="x", color=GRID, linewidth=0.6)
    ax0.spines[["top", "right", "left"]].set_visible(False)
    ax0.tick_params(axis="y", length=0, pad=4)

    transfer = data["strict_cross_dataset_pairwise_ranking"]
    cross_arms = ["compact_BS", "command_repertoire", "BS_plus_repertoire",
                  "BS_plus_categories", "expanded_BS"]
    transfer_names = ["Compact B/S", "Repertoire", "B/S + rep.",
                      "B/S + cat.", "Expanded B/S"]
    y1 = np.arange(len(cross_arms))[::-1]
    for y, arm in zip(y1, cross_arms):
        transfer_point(ax1, transfer["AIT_to_CTH"]["arms"][arm], y + 0.11, BLUE, "D")
        transfer_point(ax1, transfer["CTH_to_AIT"]["arms"][arm], y - 0.11, NAVY, "^")
    ax1.set_yticks(y1, transfer_names)
    ax1.set_xlim(40, 101)
    ax1.set_xticks([40, 50, 60, 70, 80, 90, 100])
    ax1.set_ylim(-0.55, len(cross_arms) - 0.45)
    ax1.axvline(50, color=MUTED, lw=0.8, ls=(0, (3, 3)), alpha=0.85, zorder=0)
    ax1.set_xlabel("Task-macro pairwise accuracy (%)")
    ax1.set_title("B  Strict dataset transfer", loc="left", weight="bold", color=NAVY)
    ax1.grid(axis="x", color=GRID, linewidth=0.6)
    ax1.spines[["top", "right", "left"]].set_visible(False)
    ax1.tick_params(axis="y", length=0, pad=4)

    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=TEAL,
               markeredgecolor=TEAL, markersize=4.8, label="CTH within-release"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=ORANGE,
               markeredgecolor=ORANGE, markersize=4.8, label="AIT within-release"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=BLUE,
               markeredgecolor=BLUE, markersize=4.8, label="AIT → CTH"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=NAVY,
               markeredgecolor=NAVY, markersize=4.8, label="CTH → AIT"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.54, 0.055),
               ncol=4, frameon=False, fontsize=6.4, handletextpad=0.35,
               columnspacing=1.0)
    fig.text(0.995, 0.005,
             "Dots: task-macro pair ranking; whiskers: 95% task-bootstrap CI. Dashed line: chance (50%).",
             ha="right", va="bottom", fontsize=5.4, color=MUTED)
    fig.subplots_adjust(left=0.20, right=0.995, top=0.89, bottom=0.25, wspace=0.46)

    base = PAPER / "ha-recognition-paired-ranking-v1"
    for extension in ("pdf", "svg", "png"):
        fig.savefig(base.with_suffix("." + extension), dpi=300 if extension == "png" else None)
    plt.close(fig)

    provenance = {
        "input_metrics_sha256": hashlib.sha256(RESULTS.read_bytes()).hexdigest(),
        "builder_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "figure": str(base.relative_to(ROOT)),
        "style": "paired task-ranking feature ablation and strict cross-dataset transfer",
    }
    path = RESULTS.parent / "figure_provenance.json"
    path.write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    main()
