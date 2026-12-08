#!/usr/bin/env python3
"""Compose the detailed method illustration with exact, vector-set labels."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
FIGURES = ROOT / "research/paper/figures"
ARTWORK = FIGURES / "fingerprint-method-detail-artwork-v1.png"
OUT = FIGURES / "fingerprint-method-detail-v1"

NAVY = "#17324f"
BLUE = "#2676bd"
TEAL = "#238b8e"
AMBER = "#b47718"
MUTED = "#64758a"


def main():
    image = Image.open(ARTWORK).convert("RGB")
    width, height = image.size
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
    })
    fig, ax = plt.subplots(figsize=(7.15, 7.15 * height / width), facecolor="white")
    ax.imshow(image, extent=(0, width, height, 0), interpolation="lanczos")
    ax.set(xlim=(0, width), ylim=(height, 0))
    ax.axis("off")

    # These captions are typeset here rather than generated into the artwork,
    # so every method term and relation is exact and searchable in the PDF.
    headings = [
        (230, "Observed command log", "ordered events → overlapping windows"),
        (925, "Per-trace B/S/T evidence", "window summaries + fixed per-trace vectors"),
        (1625, "Pairwise inputs", r"$E$ +$\;$pairwise B/S/T evidence"),
    ]
    for x, title, subtitle in headings:
        ax.text(x, 135, title, ha="center", va="center", fontsize=8.5,
                fontweight="bold", color=NAVY)
        ax.text(x, 166, subtitle, ha="center", va="center", fontsize=6.35,
                color=MUTED)

    # Block tags sit in the clear left margin of the generated evidence bands.
    tags = [("B", 296, BLUE, "#eff5fc"),
            ("S", 480, TEAL, "#eef8f4"),
            ("T", 656, AMBER, "#fbf4e8")]
    for label, center_y, color, fill in tags:
        ax.add_patch(FancyBboxPatch(
            (523, center_y - 13), 23, 26,
            boxstyle="round,pad=0.1,rounding_size=4",
            facecolor=fill, edgecolor=color, linewidth=.8,
        ))
        ax.text(534.5, center_y, label, ha="center", va="center",
                fontsize=8, fontweight="bold", color=color)

    # The two upper strips are individual trace summaries; the lower strip is
    # their componentwise distance. These short labels avoid relying on glyphs.
    ax.text(1440, 309, "Trace x", ha="left", va="center", fontsize=6.1,
            color=MUTED, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2})
    ax.text(1440, 406, "Trace y", ha="left", va="center", fontsize=6.1,
            color=MUTED, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2})
    ax.text(1440, 548, "B/S/T pair features", ha="left", va="center", fontsize=6.1,
            color=MUTED, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2})

    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    for ext in ("pdf", "png", "svg"):
        fig.savefig(OUT.with_suffix(f".{ext}"), dpi=300 if ext == "png" else None,
                    bbox_inches="tight", pad_inches=0)
    plt.close(fig)


if __name__ == "__main__":
    main()
