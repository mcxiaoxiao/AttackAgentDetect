#!/usr/bin/env python3
"""Compose the task-relation schematic with generated artwork and exact labels."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[3]
FIGURES = ROOT / "research/paper/figures"
ART = FIGURES / "association-artwork-v2.png"

INK = "#223247"
MUTED = "#627286"
BLUE = "#3978ad"
TEAL = "#318777"
AMBER = "#c28a38"
PALE_GREEN = "#e8f3ec"
PALE_AMBER = "#fbf2df"
RULE = "#ccd5de"


def pill(ax, x, y, width, label, color):
    patch = FancyBboxPatch((x, y), width, .064,
                           boxstyle="round,pad=0.012,rounding_size=0.02",
                           transform=ax.transAxes, facecolor="#fffdf8",
                           edgecolor=color, linewidth=.75, alpha=.96, zorder=5)
    ax.add_patch(patch)
    ax.text(x + width / 2, y + .032, label, transform=ax.transAxes,
            ha="center", va="center", fontsize=6.2, weight="bold",
            color=color, zorder=6)


def main():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 7,
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    })
    art = plt.imread(ART)
    fig = plt.figure(figsize=(7.1, 4.15), facecolor="white")

    # Keep the generated artwork as the visual anchor; typeset labels and
    # relation truth below remain exact and reproducible.
    image_ax = fig.add_axes([.035, .205, .93, .795])
    image_ax.imshow(art, aspect="auto")
    image_ax.set_axis_off()
    pill(image_ax, .042, .88, .19, "A  OBSERVED LOGS", BLUE)
    pill(image_ax, .393, .88, .22, "B  B / S / T EVIDENCE", TEAL)
    pill(image_ax, .775, .88, .19, "C  CANDIDATE PAIRS", AMBER)

    table_ax = fig.add_axes([.055, .015, .89, .183])
    table_ax.set_xlim(0, 1)
    table_ax.set_ylim(0, 1)
    table_ax.axis("off")
    table_ax.text(.015, .91, "Candidate relation", color=MUTED,
                  fontsize=6.7, weight="bold", va="center")
    table_ax.text(.675, .91, "Historical  $z_{task}$", color=MUTED,
                  fontsize=6.6, weight="bold", ha="center", va="center")
    table_ax.text(.865, .91, "Primary  $z_{task,mode}$", color=MUTED,
                  fontsize=6.6, weight="bold", ha="center", va="center")
    table_ax.plot([.01, .99], [.77, .77], color=RULE, linewidth=.65)

    rows = [
        ("Same task · same mode", "+", "+", PALE_GREEN),
        ("Same task · cross mode", "+", "−", PALE_AMBER),
        ("Different task", "−", "−", "#f1f3f5"),
    ]
    ys = [.59, .37, .15]
    for (relation, old, new, face), y in zip(rows, ys):
        table_ax.add_patch(FancyBboxPatch((.005, y - .075), .99, .16,
                            boxstyle="round,pad=0.006,rounding_size=0.018",
                            facecolor=face, edgecolor="none", zorder=0))
        table_ax.text(.022, y, relation, color=INK, fontsize=6.9, va="center")
        table_ax.text(.675, y, old, color=TEAL if old == "+" else MUTED,
                      fontsize=8.2, weight="bold", ha="center", va="center")
        table_ax.text(.865, y, new, color=TEAL if new == "+" else AMBER,
                      fontsize=8.2, weight="bold", ha="center", va="center")

    fig.savefig(FIGURES / "association-task-example-v2.pdf", dpi=300,
                bbox_inches="tight", pad_inches=.025)
    fig.savefig(FIGURES / "association-task-example-v2.png", dpi=300,
                bbox_inches="tight", pad_inches=.025)
    plt.close(fig)


if __name__ == "__main__":
    main()
