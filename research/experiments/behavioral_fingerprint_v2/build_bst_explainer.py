#!/usr/bin/env python3
"""Draw the package dimension atlas from its public-ID registry."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from paper_style import apply, save, PAGE_WIDTH, INK, BLUE, TEAL, MUTED

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from attackagent.bst import BST_DIMENSIONS
from research.experiments.bst_dimension_selection.paper_config import PAPER_OUT


BLOCKS = {
    "B": ("Local behavior", BLUE, "#eef5fc"),
    "S": ("Sequence organization", TEAL, "#eef8f4"),
    "T": ("Launch-gap timing", "#718096", "#f0f3f6"),
}

DEFINITIONS = {
    "B1": "Distinct command count divided by events.",
    "B2": "Entropy of command-name frequencies.",
    "B3": "Largest command-frequency share.",
    "B4": "Share of adjacent action changes.",
    "B5": "Conditional entropy of the next action.",
    "B6": "Longest same-action run divided by events.",
    "B7": "Repeated mapped action-bigram share.",
    "B8": "Share of adjacent identical commands.",
    "B9": "Entropy of action-category frequencies.",
    "S1": "Share of commands not seen earlier.",
    "S2": "Long-revisit share among repeated commands.",
    "S3": "Normalized log revisit span.",
    "S4": "Three-action A–B–A return share.",
    "S5": "Four-action first-to-last return share.",
    "S6": "Share of repeated command bigrams.",
    "S7": "Share of repeated command trigrams.",
    "S8": "Action-distribution drift between windows.",
    "S9": "Share of repeated action trigrams.",
    "S10": "Pairwise action-trigram TF–IDF cosine.",
    "S11": "Pairwise command-trigram TF–IDF cosine.",
    "S12": "Pairwise command-bigram TF–IDF cosine.",
    "S13": "Pairwise baseline-residualized TF–IDF cosine.",
    "S14": "Pairwise action-order LCS similarity.",
    "T1": "Median of log(1 + launch gap).",
    "T2": "Interquartile range of log launch gaps.",
    "T3": "Launch-gap burstiness.",
    "T4": "Share of launch gaps at most one second.",
    "T5": "Share of launch gaps at least ten seconds.",
    "T6": "Lag-one correlation of log launch gaps.",
    "T7": "Median log event duration.",
    "T8": "Median log idle interval.",
    "T9": "Repeat-action minus switch-action median log gap.",
    "T10": "Scale-normalized repeat/switch gap contrast.",
}

SHORT_NAMES = {
    "B1": "Distinct-command share",
    "B2": "Command entropy",
    "B3": "Dominant-command share",
    "B4": "Action-switch share",
    "B5": "Next-action entropy",
    "B6": "Longest action run",
    "B7": "Action-bigram repetition",
    "B8": "Adjacent-command repeats",
    "B9": "Action-category entropy",
    "S1": "First-seen command share",
    "S2": "Long-revisit share",
    "S3": "Normalized revisit span",
    "S4": "Three-action A–B–A returns",
    "S5": "Four-action return share",
    "S6": "Command-bigram reuse",
    "S7": "Command-trigram reuse",
    "S8": "Previous-window action drift",
    "S9": "Action-trigram reuse",
    "S10": "Action-trigram TF–IDF",
    "S11": "Command-trigram TF–IDF",
    "S12": "Command-bigram TF–IDF",
    "S13": "Residualized command TF–IDF",
    "S14": "Action-order signature",
    "T1": "Median log launch gap",
    "T2": "Log-gap interquartile range",
    "T3": "Launch-gap burstiness",
    "T4": "Fast-gap share (≤1 s)",
    "T5": "Long-gap share (≥10 s)",
    "T6": "Lag-one log-gap correlation",
    "T7": "Median log event duration",
    "T8": "Median log idle interval",
    "T9": "Repeat/switch median gap contrast",
    "T10": "Relative repeat/switch contrast",
}


def draw_card(ax, dimension, color, fill):
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    card_fill = fill if dimension.enabled_by_default else "#fbfcfd"
    ax.add_patch(Rectangle((0, 0), 1, 1, facecolor=card_fill,
                           edgecolor="#dce4ea", linewidth=.45))
    ax.add_patch(Rectangle((0, 0), .012, 1, facecolor=color,
                           edgecolor="none", alpha=.72))

    short_name = SHORT_NAMES[dimension.legacy_id]
    ax.text(.045, .69, dimension.id, ha="left", va="center",
            fontsize=6.5, weight="bold", color=color)
    ax.text(.18, .69, short_name, ha="left", va="center",
            fontsize=6.1, weight="medium", color=INK)
    ax.text(.045, .28, DEFINITIONS[dimension.legacy_id], ha="left", va="center",
            fontsize=5.7, color=MUTED, wrap=True)

    if dimension.enabled_by_default:
        ax.plot(.965, .69, marker="o", ms=2.4, color=color, clip_on=False)
    else:
        ax.plot(.965, .69, marker="o", ms=2.8, markerfacecolor="none",
                markeredgecolor=MUTED, markeredgewidth=.55, clip_on=False)


def main():
    apply()
    grouped = {
        block: [dimension for dimension in BST_DIMENSIONS
                if dimension.id.startswith(block)]
        for block in "BST"
    }
    defaults = [dimension for dimensions in grouped.values()
                for dimension in dimensions if dimension.enabled_by_default]
    if len(defaults) != 14 or {dimension.id[0] for dimension in defaults} != set("BST"):
        raise ValueError("The dimension atlas expects the confirmed 14-dimension B/S/T profile.")

    fig, axes = plt.subplots(14, 3, figsize=(PAGE_WIDTH, 7.1), squeeze=False)
    fig.subplots_adjust(left=.012, right=.995, bottom=.025, top=.925,
                        hspace=.075, wspace=.085)
    for column, block in enumerate("BST"):
        heading, color, fill = BLOCKS[block]
        position = axes[0, column].get_position()
        fig.text(position.x0 + .008, .965, f"{block}   {heading}",
                 fontsize=8.2, weight="bold", color=color)
        dimensions = grouped[block]
        for row in range(14):
            ax = axes[row, column]
            if row < len(dimensions):
                draw_card(ax, dimensions[row], color, fill)
            else:
                ax.axis("off")

    fig.text(.02, .005,
             "Filled cards are enabled by default; open circles are package opt-ins. "
             "Scalar summaries require ordered events; T measurements require the corresponding timing fields.",
             fontsize=5.8, color=MUTED, ha="left", va="bottom")
    name = "fingerprint-bst-dimensions-selected" if PAPER_OUT else "fingerprint-bst-dimensions"
    save(fig, name, (ROOT / "research/paper/figures",))


if __name__ == "__main__":
    main()
