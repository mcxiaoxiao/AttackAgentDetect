#!/usr/bin/env python3
"""Build a relation-focused introduction figure with exact, typeset labels."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[3]
FIGURES = ROOT / "research/paper/figures"
ART = FIGURES / "association-pairs-artwork-v3.png"

INK = "#25364a"
MUTED = "#69798a"
TEAL = "#348a78"
AMBER = "#c18b3e"
RULE = "#cfd7df"
PALE_GREEN = "#e8f3ec"
PALE_AMBER = "#faf1df"
PALE_GRAY = "#f0f2f4"


def main():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 7,
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    })
    art = plt.imread(ART)
    fig = plt.figure(figsize=(7.1, 3.95), facecolor="white")

    # The artwork encodes only the visual comparison; the matrix below carries
    # the benchmark's exact, reproducible relation labels.
    image_ax = fig.add_axes([.035, .255, .93, .735])
    image_ax.imshow(art, aspect="auto")
    image_ax.axis("off")

    table_ax = fig.add_axes([.055, .018, .89, .218])
    table_ax.set_xlim(0, 1)
    table_ax.set_ylim(0, 1)
    table_ax.axis("off")
    table_ax.text(.015, .91, "Pair relation", color=MUTED,
                  fontsize=6.7, weight="bold", va="center")
    table_ax.text(.675, .91, "Historical  $z_{task}$", color=MUTED,
                  fontsize=6.6, weight="bold", ha="center", va="center")
    table_ax.text(.865, .91, "Primary  $z_{task,mode}$", color=MUTED,
                  fontsize=6.6, weight="bold", ha="center", va="center")
    table_ax.plot([.01, .99], [.77, .77], color=RULE, linewidth=.65)

    rows = [
        ("Same task · same mode", "+", "+", PALE_GREEN),
        ("Same task · cross mode", "+", "−", PALE_AMBER),
        ("Different task", "−", "−", PALE_GRAY),
    ]
    for (relation, historical, primary, face), y in zip(rows, (.59, .37, .15)):
        table_ax.add_patch(FancyBboxPatch((.005, y - .075), .99, .16,
                            boxstyle="round,pad=0.006,rounding_size=0.018",
                            facecolor=face, edgecolor="none", zorder=0))
        table_ax.text(.022, y, relation, color=INK, fontsize=6.9, va="center")
        table_ax.text(.675, y, historical,
                      color=TEAL if historical == "+" else MUTED,
                      fontsize=8.2, weight="bold", ha="center", va="center")
        table_ax.text(.865, y, primary,
                      color=TEAL if primary == "+" else AMBER,
                      fontsize=8.2, weight="bold", ha="center", va="center")

    fig.savefig(FIGURES / "association-task-example-v3.pdf", dpi=300,
                bbox_inches="tight", pad_inches=.025)
    fig.savefig(FIGURES / "association-task-example-v3.png", dpi=300,
                bbox_inches="tight", pad_inches=.025)
    plt.close(fig)


if __name__ == "__main__":
    main()
