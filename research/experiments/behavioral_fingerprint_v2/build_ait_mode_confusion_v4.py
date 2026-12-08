#!/usr/bin/env python3
"""Build Figure 7 from the latest AIT source-group holdout metrics."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PAPER = ROOT / "research/paper/figures"
SITE = ROOT / "site/assets/behavioral-fingerprint-v2"
METRICS = ROOT / "research/results/behavioral_fingerprint_v2/ait_recognition/metrics.json"
PROVENANCE = ROOT / "research/results/behavioral_fingerprint_v2/ait_recognition/figure_provenance_v4.json"
DATASET = "extended_all_eligible_min4"

NAVY = "#17324f"
PURPLE = "#7b5ea7"
GREEN = "#2e8b57"
MUTED = "#64758a"
GRID = "#d9e2ec"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.titlesize": 8.2,
        "axes.labelsize": 7.5,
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
    }
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get_source_result(rows: list[dict], method: str) -> dict:
    return next(
        row
        for row in rows
        if row["dataset"] == DATASET
        and row["panel"] == "source_holdout"
        and row["method"] == method
    )


def main() -> None:
    PAPER.mkdir(parents=True, exist_ok=True)
    SITE.mkdir(parents=True, exist_ok=True)
    rows = json.loads(METRICS.read_text())
    panels = [
        ("fingerprint_full", "Full fingerprint", PURPLE),
        ("command_tfidf", "Command TF–IDF", NAVY),
        ("command_profile", "Fixed tool presence", GREEN),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.8))
    provenance_panels = []
    for ax, (method, title, title_color) in zip(axes, panels):
        result = get_source_result(rows, method)
        counts = np.asarray(result["confusion_human_agent"], dtype=int)
        row_percent = counts / counts.sum(axis=1, keepdims=True)
        ax.imshow(row_percent, cmap="Blues", vmin=0, vmax=1, aspect="equal")
        ax.set_xticks([0, 1], ["Human", "Agent"])
        ax.set_yticks([0, 1], ["Human", "Agent"])
        ax.set_title(
            f"{title}\nBA {100 * result['task_macro_ba']:.1f}% · AUROC {result['auroc']:.2f}",
            color=title_color,
            fontweight="bold",
            pad=6,
        )
        for true_label in range(2):
            for predicted_label in range(2):
                share = row_percent[true_label, predicted_label]
                ax.text(
                    predicted_label,
                    true_label,
                    f"{counts[true_label, predicted_label]}\n({100 * share:.0f}%)",
                    ha="center",
                    va="center",
                    fontsize=7.4,
                    color="white" if share > 0.58 else NAVY,
                )
        ax.set_xticks(np.arange(-0.5, 2, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 2, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.5)
        ax.tick_params(which="both", length=0, pad=3)
        for spine in ax.spines.values():
            spine.set_visible(False)
        provenance_panels.append(
            {
                "method": method,
                "balanced_accuracy_task_macro": result["task_macro_ba"],
                "auroc_pooled": result["auroc"],
                "confusion_human_agent": counts.tolist(),
            }
        )

    axes[0].set_ylabel("Recorded label")
    fig.supxlabel("Predicted label", y=0.015, color=MUTED, fontsize=7.5)
    fig.suptitle(
        "AIT source-group holdout · 109 runs (61 Human, 48 Agent)",
        x=0.02,
        ha="left",
        y=1.02,
        fontsize=9,
        fontweight="bold",
        color=NAVY,
    )
    fig.subplots_adjust(left=0.085, right=0.995, top=0.78, bottom=0.17, wspace=0.34)

    name = "ait-mode-recognition-confusion-v4"
    for extension in ("pdf", "svg", "png"):
        fig.savefig(PAPER / f"{name}.{extension}", dpi=300 if extension == "png" else None)
        fig.savefig(SITE / f"{name}.{extension}", dpi=300 if extension == "png" else None)
    plt.close(fig)

    provenance = {
        "source_metrics_sha256": sha256(METRICS),
        "script_sha256": sha256(Path(__file__)),
        "dataset": DATASET,
        "panel": "source_holdout",
        "methods": provenance_panels,
    }
    PROVENANCE.write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n")
    print(f"wrote {name} from {METRICS}")
    print(f"provenance: {PROVENANCE}")


if __name__ == "__main__":
    main()
