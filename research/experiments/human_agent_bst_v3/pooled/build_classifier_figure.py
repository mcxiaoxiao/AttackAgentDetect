#!/usr/bin/env python3
"""Publication figures for the pooled exploratory H/A classifier rerun."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "research/results/human_agent_bst_v3/pooled"
PAPER = ROOT / "research/paper/figures"
RESULTS = OUT / "results.json"
PAPER.mkdir(parents=True, exist_ok=True)

NAVY = "#17324f"
TEAL = "#238b8e"
ORANGE = "#d17b35"
MUTED = "#64758a"
GRID = "#d9e2ec"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "text.color": NAVY,
    "axes.labelcolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.edgecolor": GRID,
    "axes.linewidth": 0.7,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.bbox": "tight",
})


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def point(ax, x: float, ci: list[float], y: float, color: str, marker: str):
    lo, hi = ci
    ax.errorbar(
        x, y, xerr=[[x - lo], [hi - x]], fmt=marker, ms=5.4,
        capsize=2.6, lw=1.45, color=color, mfc=color, mec=color, zorder=3,
    )


def main():
    data = json.loads(RESULTS.read_text())
    # Include strict transfers so within-dataset performance is not mistaken for
    # cross-dataset generalization.
    rows = [
        ("CTH · task holdout · 54 tasks", data["nested_task_summary"]["CTH"],
         data["nested_pure_BS_summary"]["CTH"], "Integrated B/S", "Core B/S"),
        ("CTH · benchmark-family holdout · 5 families",
         data["cth_benchmark_holdout"]["summary"]["CTH"],
         data["cth_benchmark_holdout"]["compact_BS_summary"]["CTH"],
         "Integrated B/S", "Core B/S"),
        ("AIT · task holdout · 12 tasks", data["nested_task_summary"]["AIT"],
         data["nested_pure_BS_summary"]["AIT"], "Integrated B/S", "Core B/S"),
        ("AIT · participant/model holdout", data["ait_source_summary"]["AIT"],
         data["ait_source_pure_BS_summary"]["AIT"], "Integrated B/S", "Core B/S"),
        ("AIT · timed task holdout · 12 tasks",
         data["ait_timing"]["task_holdout"]["selected"]["AIT"],
         data["ait_timing"]["task_holdout"]["pure_BST"]["AIT"],
         "Integrated B/S/T", "Core B/S/T"),
        ("AIT · timed participant/model holdout",
         data["ait_timing"]["source_holdout"]["selected"]["AIT"],
         data["ait_timing"]["source_holdout"]["pure_BST"]["AIT"],
         "Integrated B/S/T", "Core B/S/T"),
        ("AIT → CTH · dataset transfer · 54 tasks",
         data["cross_dataset_transfer"]["AIT_to_CTH"]["selected_summary"]["CTH"],
         data["cross_dataset_transfer"]["AIT_to_CTH"]["compact_BS_summary"]["CTH"],
         "AIT-trained integrated B/S", "AIT-trained core B/S"),
        ("CTH → AIT · dataset transfer · 12 tasks",
         data["cross_dataset_transfer"]["CTH_to_AIT"]["selected_summary"]["AIT"],
         data["cross_dataset_transfer"]["CTH_to_AIT"]["compact_BS_summary"]["AIT"],
         "CTH-trained integrated B/S", "CTH-trained core B/S"),
    ]

    fig, ax = plt.subplots(figsize=(7.0, 4.45))
    ys = np.arange(len(rows))[::-1]
    for y, (label, selected, pure, _, _) in zip(ys, rows):
        point(ax, 100 * selected["task_macro_BA"],
              [100 * v for v in selected["task_ci95"]], y + 0.14, TEAL, "o")
        point(ax, 100 * pure["task_macro_BA"],
              [100 * v for v in pure["task_ci95"]], y - 0.14, ORANGE, "s")
    ax.axvline(50, color=MUTED, lw=0.9, ls=(0, (4, 3)), alpha=0.85, zorder=0)
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.set_xlim(25, 100)
    ax.set_xticks([25, 50, 75, 100])
    ax.set_xlabel("Task-macro balanced accuracy (%)")
    ax.set_ylim(-0.58, len(rows) - 0.42)
    ax.grid(axis="x", color=GRID, linewidth=0.65)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.tick_params(axis="x", length=0, pad=4)
    ax.set_title("Recorded Human/Agent mode · grouped holdouts and dataset transfer",
                 loc="left", fontsize=8.7, weight="bold", color=NAVY, pad=8)
    from matplotlib.lines import Line2D
    legend = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=TEAL,
               markeredgecolor=TEAL, markersize=5.5,
               label="Training-fold-selected B/S(/T) model"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=ORANGE,
               markeredgecolor=ORANGE, markersize=5.5,
               label="Sequence-statistics-only control"),
    ]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.66, 0.075),
               ncol=2, frameon=False, fontsize=6.8,
               handletextpad=0.5, columnspacing=1.5)
    fig.text(0.99, 0.012,
             "Whiskers: 95% task-bootstrap CIs. CTH family holdout uses the same event view; dataset transfer uses source data only.",
             ha="right", va="bottom", fontsize=6.0, color=MUTED)
    fig.subplots_adjust(left=0.32, right=0.99, top=0.88, bottom=0.20)
    base = PAPER / "ha-recognition-generalization-v2"
    for ext in ("pdf", "svg", "png"):
        fig.savefig(base.with_suffix(f".{ext}"), dpi=300 if ext == "png" else None)
    plt.close(fig)

    # Source-held-out AIT confusion matrices use the already persisted OOF scores.
    import csv
    panels = [
        (OUT / "ait_source_predictions.csv", "Integrated B/S fingerprint", TEAL,
         data["ait_source_summary"]["AIT"]),
        (OUT / "ait_source_pure_bs_predictions.csv", "Core B/S statistics", ORANGE,
         data["ait_source_pure_BS_summary"]["AIT"]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(5.4, 2.45))
    for ax, (path, title, color, metrics) in zip(axes, panels):
        with path.open() as handle:
            records = list(csv.DictReader(handle))
        cm = np.zeros((2, 2), dtype=int)
        for record in records:
            cm[int(record["label"]), int(record["prediction"])] += 1
        row_fraction = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(row_fraction, cmap="Blues", vmin=0, vmax=1, aspect="equal")
        ax.set_xticks([0, 1], ["Human", "Agent"])
        ax.set_yticks([0, 1], ["Human", "Agent"])
        ax.set_title(f"{title}\nBA {100*metrics['task_macro_BA']:.1f}% · AUROC {metrics['pooled_AUROC']:.2f}",
                     loc="left", fontsize=8.1, weight="bold", color=color, pad=7)
        for i in range(2):
            for j in range(2):
                fraction = row_fraction[i, j]
                ax.text(j, i, f"{cm[i,j]}\n({100*fraction:.0f}%)",
                        ha="center", va="center", fontsize=8,
                        color="white" if fraction > 0.57 else NAVY)
        ax.set_xticks(np.arange(-0.5, 2, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 2, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.5)
        ax.tick_params(which="both", length=0, pad=3)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel("Recorded label")
    fig.supxlabel("Predicted label", y=0.025, fontsize=7.2, color=MUTED)
    fig.suptitle("AIT source-group holdout · 109 runs (61 Human, 48 Agent)",
                 x=0.02, ha="left", y=1.02, fontsize=8.8, weight="bold")
    fig.subplots_adjust(left=0.12, right=0.99, top=0.77, bottom=0.22, wspace=0.35)
    base = PAPER / "ha-recognition-source-confusion-v2"
    for ext in ("pdf", "svg", "png"):
        fig.savefig(base.with_suffix(f".{ext}"), dpi=300 if ext == "png" else None)
    plt.close(fig)

    # Nested feature-block ablation. Every arm receives its own inner-fold
    # classifier selection; B components remain within the fingerprint schema.
    ablation_rows = [
        ("CTH · task holdout · 54 tasks", data["nested_ablation_summary"]),
        ("AIT · task holdout · 12 tasks", data["nested_ablation_summary"]),
        ("AIT · timed task holdout · 12 tasks", data["ait_timing_ablation"]["task_holdout"]["summary"]),
        ("AIT · timed participant/model holdout", data["ait_timing_ablation"]["source_holdout"]["summary"]),
    ]
    arms = [
        ("compact_BS", "Core B/S(/T)", "#687b8c", "o"),
        ("B_action_families", "Generic families in B", "#4b86a5", "^"),
        ("B_command_repertoire", "Repertoire-aware B", ORANGE, "s"),
        ("expanded_BS", "Integrated B/S(/T)", TEAL, "D"),
    ]
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    ys = np.arange(len(ablation_rows))[::-1]
    for y, (label, summaries) in zip(ys, ablation_rows):
        if label.startswith("CTH"):
            cohort = summaries
            dataset = "CTH"
            names = [(key, key) for key, _, _, _ in arms]
        elif label.startswith("AIT · task holdout"):
            cohort = summaries
            dataset = "AIT"
            names = [(key, key) for key, _, _, _ in arms]
        else:
            cohort = summaries
            dataset = "AIT"
            timed = "timed" in label
            suffix_map = {
                "compact_BS": "compact_BST",
                "B_action_families": "B_action_families_BST",
                "B_command_repertoire": "B_command_repertoire_BST",
                "expanded_BS": "expanded_BST",
            }
            names = [(key, suffix_map[key] if timed else key)
                     for key, _, _, _ in arms]
        for offset, (arm_key, arm_label, color, marker) in zip(
                np.linspace(-0.25, 0.25, len(arms)), arms):
            lookup = dict(names)[arm_key]
            summary = cohort[lookup][dataset]
            point(ax, 100 * summary["task_macro_BA"],
                  [100 * v for v in summary["task_ci95"]], y + offset, color, marker)
    ax.axvline(50, color=MUTED, lw=0.9, ls=(0, (4, 3)), alpha=0.85, zorder=0)
    ax.set_yticks(ys, [r[0] for r in ablation_rows])
    ax.set_xlim(40, 100)
    ax.set_xticks([40, 50, 60, 70, 80, 90, 100])
    ax.set_xlabel("Task-macro balanced accuracy (%)")
    ax.set_ylim(-0.62, len(ablation_rows) - 0.38)
    ax.grid(axis="x", color=GRID, linewidth=0.65)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.tick_params(axis="x", length=0, pad=4)
    ax.set_title("Nested feature ablation · fixed threshold 0.5",
                 loc="left", fontsize=8.7, weight="bold", color=NAVY, pad=8)
    legend = [Line2D([0], [0], marker=m, color="w", markerfacecolor=c,
                     markeredgecolor=c, markersize=5.4, label=l)
              for _, l, c, m in arms]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.65, 0.045),
               ncol=2, frameon=False, fontsize=6.6,
               handletextpad=0.45, columnspacing=1.0)
    fig.text(0.99, 0.006,
             "Whiskers: 95% task-bootstrap CIs. Each feature arm selects model settings in training folds; AIT source folds reuse tasks.",
             ha="right", va="bottom", fontsize=5.9, color=MUTED)
    fig.subplots_adjust(left=0.32, right=0.99, top=0.86, bottom=0.25)
    base = PAPER / "ha-recognition-feature-ablation-v1"
    for ext in ("pdf", "svg", "png"):
        fig.savefig(base.with_suffix(f".{ext}"), dpi=300 if ext == "png" else None)
    plt.close(fig)

    provenance = {
        "results_sha256": digest(RESULTS),
        "script_sha256": digest(Path(__file__)),
        "source_predictions_sha256": digest(OUT / "ait_source_predictions.csv"),
        "pure_bs_predictions_sha256": digest(OUT / "ait_source_pure_bs_predictions.csv"),
        "figures": [
            "ha-recognition-generalization-v2",
            "ha-recognition-source-confusion-v2",
            "ha-recognition-feature-ablation-v1",
        ],
        "uncertainty": "95% task-bootstrap intervals; not participant/model-family intervals",
    }
    (OUT / "figure_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )
    print("Wrote pooled H/A recognition figures to", PAPER)


if __name__ == "__main__":
    main()
