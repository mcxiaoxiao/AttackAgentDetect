"""Shared visual contract for the paper's CTH mixture plots."""

import matplotlib.pyplot as plt

COLORS = {
    "command_cosine": "#0072B2",
    "action_bigram_cosine": "#D55E00",
}
MARKERS = {
    "command_cosine": "o",
    "action_bigram_cosine": "s",
}
LABELS = {
    "command_cosine": "Command similarity",
    "action_bigram_cosine": "Action bigrams",
}
METRICS = (
    ("fmr", "False merges"),
    ("fsr", "Missed links"),
    ("ba", "Balanced accuracy"),
)


def configure_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })


def create_axes():
    return plt.subplots(
        1, 3, figsize=(10.8, 3.6),
        constrained_layout=True, sharex=True,
    )


def draw_series(ax, method, x, y):
    ax.plot(
        x, y, marker=MARKERS[method], markersize=4, color=COLORS[method],
        linewidth=2, label=LABELS[method],
    )


def style_axis(ax, index, title):
    ax.set_title(f"{'abc'[index]}  {title}", loc="left",
                 fontweight="bold", color="#18324d")
    ax.set(xlim=(-3, 103), ylim=(0, 100),
           xticks=[0, 25, 50, 75, 100], xlabel="Agent roles (%)")
    ax.grid(axis="y", alpha=.25)
    ax.set_axisbelow(True)
    if index == 0:
        ax.set_ylabel("Task-macro rate (%)")


def add_legend(fig, axes):
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2,
               frameon=False)
