#!/usr/bin/env python3
"""Build the publication-style target and evidence schematic for the introduction."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.table import Table

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research/paper/figures"

INK = "#202b36"
MUTED = "#5f6b76"
RULE = "#aeb8c2"
LIGHT_RULE = "#d9dfe5"
BLUE = "#0072B2"
GREEN = "#009E73"
ORANGE = "#E69F00"
PALE_BLUE = "#eaf3f8"
PALE_GREEN = "#e8f4ef"
PALE_ORANGE = "#fbf3df"
PAPER = "#ffffff"


def add_table(ax, data, col_widths, bbox, font_size=6.5, header_face="#eef1f4",
              body_faces=None, alignments=None, row_heights=None):
    tbl = Table(ax, bbox=bbox)
    nrows, ncols = len(data), len(data[0])
    for r in range(nrows):
        height = row_heights[r] if row_heights else 1 / nrows
        for c in range(ncols):
            face = header_face if r == 0 else (
                body_faces[r - 1][c] if body_faces else PAPER)
            cell = tbl.add_cell(r, c, col_widths[c], height,
                                text=data[r][c], loc="center",
                                facecolor=face, edgecolor=LIGHT_RULE)
            cell.set_linewidth(.45)
            cell.PAD = .035
            txt = cell.get_text()
            txt.set_color(INK if r else MUTED)
            txt.set_fontsize(font_size if r else font_size - .15)
            txt.set_fontweight("normal" if r else "bold")
            if alignments:
                txt.set_ha(alignments[c])
                if alignments[c] == "left":
                    cell.PAD = .055
    ax.add_table(tbl)
    return tbl


def main():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 7,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })
    fig = plt.figure(figsize=(7.1, 3.15), facecolor="white")
    left = fig.add_axes([.035, .25, .57, .67])
    right = fig.add_axes([.64, .25, .325, .67])
    for ax in (left, right):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    left.text(0, 1.06, "A  Observed trace records", transform=left.transAxes,
              fontsize=8.1, fontweight="bold", color=INK, va="bottom")
    left.text(0, .985, "Illustrative query and candidate logs", transform=left.transAxes,
              fontsize=6.3, color=MUTED, va="bottom")
    log_rows = [
        ["Trace", "Task", "Mode*", "Observed commands", "Starts (s)"],
        ["Query", "A", "H", "pwd  →  ls  →  cat  →  grep", "0, 7, 51, 149"],
        ["Candidate 1", "A", "H", "pwd  →  ls  →  cat  →  grep", "0, 6, 48, 155"],
        ["Candidate 2", "A", "A", "ls  →  pwd  →  grep  →  cat", "0, 28, 33, 41"],
        ["Candidate 3", "B", "H", "pwd  →  ls  →  cat  →  curl", "0, 6, 50, 160"],
    ]
    left_faces = [
        [PALE_BLUE, PALE_BLUE, PALE_ORANGE, PAPER, PAPER],
        [PAPER, PAPER, PALE_ORANGE, PAPER, PAPER],
        [PAPER, PAPER, PALE_ORANGE, PAPER, PAPER],
        [PAPER, PAPER, PALE_ORANGE, PAPER, PAPER],
    ]
    add_table(left, log_rows, [.19, .09, .085, .405, .23],
              [0, .19, 1, .73], font_size=6.15, body_faces=left_faces,
              alignments=["left", "center", "center", "left", "center"],
              row_heights=[.19, .2025, .2025, .2025, .2025])
    left.text(0, .09, "* Recorded mode is evaluation metadata; it is not supplied to the pair scorer.",
              transform=left.transAxes, fontsize=5.85, color=MUTED, va="center")

    right.text(0, 1.06, "B  Relation labels", transform=right.transAxes,
               fontsize=8.1, fontweight="bold", color=INK, va="bottom")
    right.text(0, .985, "Same pair, two benchmark targets", transform=right.transAxes,
               fontsize=6.3, color=MUTED, va="bottom")
    relations = [
        ["Pair type", "Task only", "Task + mode"],
        ["Same task, same mode", "+", "+"],
        ["Same task, cross mode", "+", "−"],
        ["Different task", "−", "−"],
    ]
    relation_faces = [
        [PAPER, PALE_GREEN, PALE_GREEN],
        [PAPER, PALE_GREEN, PALE_ORANGE],
        [PAPER, PALE_ORANGE, PALE_ORANGE],
    ]
    add_table(right, relations, [.54, .22, .24],
              [0, .32, 1, .60], font_size=6.0, body_faces=relation_faces,
              alignments=["left", "center", "center"],
              row_heights=[.25, .25, .25, .25])
    right.text(.02, .21,
               "z_task: shared task; z_task,mode: shared task and recorded mode",
               transform=right.transAxes, fontsize=5.65, color=INK, va="center",
               wrap=True)
    right.text(.02, .08,
               "Task and mode labels define the evaluation relation only.",
               transform=right.transAxes, fontsize=5.85, color=MUTED, va="center")

    # A restrained evidence key, set as a typographic baseline rather than flowchart.
    fig.add_artist(plt.Line2D([.035, .965], [.205, .205], transform=fig.transFigure,
                              color=RULE, linewidth=.55))
    items = [
        (.035, "E", "commands + action bigrams", BLUE),
        (.265, "B", "tool repertoire + organization", BLUE),
        (.535, "S", "sequence + revisits", GREEN),
        (.755, "T", "launch gaps if observed", MUTED),
    ]
    for x, marker, description, color in items:
        fig.text(x, .142, marker, fontsize=8.0, fontweight="bold",
                 color=color, va="center")
        fig.text(x + .023, .142, description, fontsize=5.9,
                 color=INK, va="center")
    fig.text(.035, .045,
             "Pair scoring uses E and observed B/S/T differences; T is omitted when timestamps are unavailable.",
             fontsize=5.9, color=MUTED, va="center")

    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png", "svg"):
        fig.savefig(OUT / f"association-task-example.{suffix}", dpi=300,
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
