#!/usr/bin/env python3
"""Build the manuscript's Figure 9 from frozen grouped H/A outputs."""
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

ROOT = Path(__file__).resolve().parents[4]
RESULTS = ROOT / "research/results/human_agent_bst_v3/pooled/results.json"
PREDICTIONS = ROOT / "research/results/human_agent_bst_v3/pooled/ait_timed_source_ablation_predictions.csv"
FIG_DIR = ROOT / "research/paper/figures"
OUT = ROOT / "research/results/human_agent_bst_v3/pooled/fig9_method_evidence_provenance.json"

NAVY = "#203743"
TEAL = "#268c8b"
ORANGE = "#d17b35"
MUTED = "#617684"
GRID = "#dce5e8"
PALE = "#eff5f4"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7,
    "axes.titlesize": 8,
    "axes.labelsize": 7,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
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


def confusion(rows: list[dict[str, str]]) -> np.ndarray:
    result = np.zeros((2, 2), dtype=int)
    for row in rows:
        result[int(row["label"]), int(row["prediction"])] += 1
    return result


def source_group_rates(rows: list[dict[str, str]]) -> tuple[dict[str, float], float, float, float]:
    by_source: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_source[row["source"]].append(row)
    rates: dict[str, float] = {}
    human, agent = [], []
    for source in sorted(by_source):
        source_rows = by_source[source]
        label = int(source_rows[0]["label"])
        if any(int(row["label"]) != label for row in source_rows):
            raise ValueError(f"Source group {source} contains both labels")
        rate = float(np.mean([
            int(row["prediction"]) == label for row in source_rows
        ]))
        rates[source] = rate
        (agent if label else human).append(rate)
    return rates, float(np.mean(human)), float(np.mean(agent)), float((np.mean(human) + np.mean(agent)) / 2)


def draw_confusion(ax, matrix: np.ndarray, title: str, color: str) -> None:
    row_share = matrix / matrix.sum(axis=1, keepdims=True)
    ax.imshow(row_share, cmap="Blues", vmin=0, vmax=1, aspect="equal")
    ax.set_xticks([0, 1], ["H", "A"])
    ax.set_yticks([0, 1], ["H", "A"])
    ax.set_title(title, loc="left", color=color, fontsize=7, fontweight="bold", pad=5)
    for i in range(2):
        for j in range(2):
            value = row_share[i, j]
            ax.text(j, i, f"{matrix[i, j]}\n{100 * value:.0f}%", ha="center", va="center",
                    fontsize=6.5, color="white" if value >= 0.62 else NAVY)
    ax.set_xticks(np.arange(-0.5, 2, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 2, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.tick_params(which="both", length=0, pad=2)
    for spine in ax.spines.values():
        spine.set_visible(False)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    results = json.loads(RESULTS.read_text())
    with PREDICTIONS.open(newline="") as handle:
        prediction_rows = list(csv.DictReader(handle))
    rows_by_arm: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in prediction_rows:
        if row["panel"] == "AIT_T_source_holdout":
            rows_by_arm[row["arm"]].append(row)

    core_rows = rows_by_arm["compact_BST"]
    fingerprint_rows = rows_by_arm["B_command_repertoire_BST"]
    if len(core_rows) != 109 or len(fingerprint_rows) != 109:
        raise ValueError("Expected one out-of-fold prediction per AIT run and arm")
    core_rates, core_h, core_a, core_macro = source_group_rates(core_rows)
    fp_rates, fp_h, fp_a, fp_macro = source_group_rates(fingerprint_rows)
    if set(core_rates) != set(fp_rates):
        raise ValueError("Source folds differ across feature arms")

    fig = plt.figure(figsize=(7.0, 3.45))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.20, 1.20, 1.24], wspace=0.40)

    # A: each point is an entirely held-out participant or Agent model family.
    ax = fig.add_subplot(gs[0, 0])
    source_names = sorted(core_rates)
    # Keep actual identities out of the figure; only role and anonymous group index are shown.
    source_label = {row["source"]: int(row["label"]) for row in core_rows}
    human_names = sorted([name for name in source_names if source_label[name] == 0])
    agent_names = sorted(set(source_names) - set(human_names))
    ordered = human_names + agent_names
    labels = [f"H{i + 1}" for i in range(len(human_names))] + [f"A{i + 1}" for i in range(len(agent_names))]
    x = np.arange(len(ordered))
    for i, name in enumerate(ordered):
        ax.plot([x[i], x[i]], [100 * core_rates[name], 100 * fp_rates[name]],
                color="#b8c4c8", linewidth=0.9, zorder=1)
    ax.scatter(x - 0.055, [100 * core_rates[name] for name in ordered], s=22,
               marker="s", color=ORANGE, edgecolor="white", linewidth=0.35, zorder=3)
    ax.scatter(x + 0.055, [100 * fp_rates[name] for name in ordered], s=24,
               marker="o", color=TEAL, edgecolor="white", linewidth=0.35, zorder=4)
    ax.axvline(len(human_names) - 0.5, color=GRID, lw=0.9)
    ax.axhline(50, color=MUTED, lw=0.75, ls=(0, (3, 2)), zorder=0)
    ax.set_ylim(0, 125)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlim(-0.55, len(ordered) - 0.45)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Correct source-group classification (%)")
    ax.set_title("A · AIT source-group holdout", loc="left", fontweight="bold", pad=6)
    ax.text(0.02, 0.98,
            f"Source-macro BA  {100 * core_macro:.1f} to {100 * fp_macro:.1f}%\n"
            f"Human groups  {100 * core_h:.1f} to {100 * fp_h:.1f}%   ·   Agent groups  {100 * core_a:.1f} to {100 * fp_a:.1f}%",
            transform=ax.transAxes, ha="left", va="top", fontsize=5.4,
            color=NAVY, bbox={"boxstyle": "round,pad=.25", "facecolor": "white", "edgecolor": GRID, "alpha": .92})
    ax.grid(axis="y", color=GRID, linewidth=0.55)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.tick_params(axis="x", length=0, pad=3)
    ax.tick_params(axis="y", length=0, pad=3)

    # B: show counts and row-normalized rates for the same source-held-out predictions.
    sub = gs[0, 1].subgridspec(1, 2, wspace=0.42)
    axb1 = fig.add_subplot(sub[0, 0])
    axb2 = fig.add_subplot(sub[0, 1])
    draw_confusion(axb1, confusion(core_rows), "B · Core B/S/T\nBA 53.8%", ORANGE)
    draw_confusion(axb2, confusion(fingerprint_rows), "Repertoire-aware\nB/S/T · BA 81.1%", TEAL)
    axb1.set_ylabel("True label")
    axb1.text(0.5, -0.25, "Predicted: H / A", transform=axb1.transAxes, ha="center", va="top", fontsize=5.7, color=MUTED)
    axb2.text(0.5, -0.25, "Predicted: H / A", transform=axb2.transAxes, ha="center", va="top", fontsize=5.7, color=MUTED)
    # These are the same source-fold predictions as panel A, shown as counts.

    # C: strict transfer, using source-only model selection and frozen threshold.
    axc = fig.add_subplot(gs[0, 2])
    transfers = [
        ("AIT → CTH\n54 target tasks", results["cross_dataset_transfer"]["AIT_to_CTH"], "CTH"),
        ("CTH → AIT\n12 target tasks", results["cross_dataset_transfer"]["CTH_to_AIT"], "AIT"),
    ]
    y = np.arange(len(transfers))[::-1]
    for yi, (label, entry, target) in zip(y, transfers):
        full = entry["selected_summary"][target]
        core = entry["compact_BS_summary"][target]
        for offset, metric, color, marker in [
            (0.12, core, ORANGE, "s"), (-0.12, full, TEAL, "o"),
        ]:
            mean = 100 * metric["task_macro_BA"]
            lo, hi = [100 * v for v in metric["task_ci95"]]
            axc.errorbar(mean, yi + offset, xerr=[[mean - lo], [hi - mean]], fmt=marker,
                         color=color, mfc=color, mec=color, ms=4.2, capsize=2.2,
                         lw=1.1, zorder=3)
    axc.axvline(50, color=MUTED, lw=0.75, ls=(0, (3, 2)), zorder=0)
    axc.set_yticks(y, [row[0] for row in transfers])
    axc.set_xlim(35, 78)
    axc.set_xticks([40, 50, 60, 70])
    axc.set_xlabel("Task-macro BA (%)")
    axc.set_title("C · Strict dataset transfer", loc="left", fontweight="bold", pad=6)
    axc.grid(axis="x", color=GRID, linewidth=0.55)
    axc.spines[["top", "right", "left"]].set_visible(False)
    axc.tick_params(axis="y", length=0, pad=4)
    axc.tick_params(axis="x", length=0, pad=3)

    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker="s", color="white", markerfacecolor=ORANGE,
               markeredgecolor=ORANGE, markersize=4.5, label="Core B/S/T"),
        Line2D([0], [0], marker="o", color="white", markerfacecolor=TEAL,
               markeredgecolor=TEAL, markersize=4.5,
               label="Integrated B/S/T · fixed command repertoire encoded in B"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.53, 0.105),
               ncol=2, frameon=False, fontsize=6.0, handletextpad=0.35,
               columnspacing=1.0)
    fig.text(0.995, 0.025,
             "AIT source folds hold out 6 Human participants and 3 Agent families; tasks overlap. Transfer uses source data only. Whiskers: task bootstrap.",
             ha="right", va="bottom", fontsize=5.4, color=MUTED)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.86, bottom=0.27)

    base = FIG_DIR / "ha-recognition-method-evidence-v1"
    for ext in ("pdf", "svg", "png"):
        fig.savefig(base.with_suffix(f".{ext}"), dpi=300 if ext == "png" else None)
    plt.close(fig)

    provenance = {
        "results_sha256": digest(RESULTS),
        "source_predictions_sha256": digest(PREDICTIONS),
        "source_holdout": {
            "n_runs": len(core_rows),
            "human_groups": len(human_names),
            "agent_groups": len(agent_names),
            "core_BST_source_macro_BA": core_macro,
            "integrated_BST_source_macro_BA": fp_macro,
            "core_BST_group_rates": {label: core_rates[name] for label, name in zip(labels, ordered)},
            "integrated_BST_group_rates": {label: fp_rates[name] for label, name in zip(labels, ordered)},
        },
        "cross_dataset_transfer": {
            direction: {
                "core_task_macro_BA": item["compact_BS_summary"][target]["task_macro_BA"],
                "integrated_task_macro_BA": item["selected_summary"][target]["task_macro_BA"],
            }
            for direction, item, target in [
                ("AIT_to_CTH", results["cross_dataset_transfer"]["AIT_to_CTH"], "CTH"),
                ("CTH_to_AIT", results["cross_dataset_transfer"]["CTH_to_AIT"], "AIT"),
            ]
        },
        "caption_note": "Released-label source-mode classification; not actor attribution. AIT task groups overlap across source folds.",
    }
    OUT.write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n")
    print(base)
    print(json.dumps(provenance["source_holdout"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
