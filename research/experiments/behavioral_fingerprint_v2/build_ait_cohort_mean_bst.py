#!/usr/bin/env python3
"""Build descriptive Human/Agent B/S/T window profiles and densities for AIT."""
from __future__ import annotations

import collections
import hashlib
import importlib.util
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from attackagent.fingerprint_v2 import fingerprint_matrix, terminal_action  # noqa: E402

PILOT_PATH = ROOT / "research/experiments/log_fingerprint_pilot_v1/run.py"
FIGURES = ROOT / "research/paper/figures"
RESULTS = ROOT / "research/results/behavioral_fingerprint_v2/ait_cohort_mean_bst"
FIGURE_NAME = "ait-cohort-mean-bst-fingerprints-v1"
WINDOWS = 16
FEATURES = tuple(
    [f"B{i}" for i in range(1, 9)]
    + [f"S{i}" for i in range(1, 9)]
    + [f"T{i}" for i in range(1, 9)]
)
from research.experiments.bst_dimension_selection.paper_config import (
    PAPER_OUT, SCALAR_PUBLIC_IDS, output_path, selected_blocks,
)
from research.experiments.behavioral_fingerprint_v2.paper_style import (
    AMBER, BLUE, MISSING, PAGE_WIDTH, TEAL, apply, save,
)

if PAPER_OUT:
    FEATURES = SCALAR_PUBLIC_IDS
    FIGURE_NAME = "ait-cohort-mean-bst-selected"
    RESULTS = output_path(RESULTS, "ait_cohort_mean")

# The three scalars discussed with Figure 5. These have the largest absolute
# rank-biserial effects when comparing per-run means in the frozen AIT cohort.
DENSITY_FEATURES = (
    ("T1", "Launch-gap burstiness", -1.0, 1.0),
    ("T3", "Median log launch gap", 0.0, np.inf),
    ("S4", "Action distribution divergence", 0.0, 1.0),
)


def load_pilot():
    spec = importlib.util.spec_from_file_location("ait_pilot_for_cohort_mean", PILOT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def mean_and_sd(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    valid = np.isfinite(values)
    count = valid.sum(axis=0)
    total = np.where(valid, values, 0.0).sum(axis=0)
    mean = np.divide(total, count, out=np.zeros(values.shape[1]), where=count > 0)
    squared = np.where(valid, (values - mean) ** 2, 0.0).sum(axis=0)
    sd = np.sqrt(np.divide(squared, count, out=np.ones(values.shape[1]), where=count > 0))
    sd = np.where((count > 0) & (sd > 1e-12), sd, 1.0)
    return mean, sd, count


def build_cohort():
    pilot = load_pilot()
    runs = pilot.load_runs()
    records = []
    for run in runs:
        events = [event for event in run["events"] if event.get("login")][:128]
        commands = [str(event["command"]) for event in events]
        if len(commands) < 4:
            continue
        blocks, _ = fingerprint_matrix(
            commands,
            actions=[terminal_action(command) for command in commands],
            timestamps=[event.get("time") for event in events],
            window=8,
            min_window_events=4,
            max_events=128,
        )
        if blocks is None:
            continue
        if PAPER_OUT:
            blocks = selected_blocks(blocks)
        values = np.column_stack([blocks[name] for name in ("B", "S", "T")])
        records.append({"label": int(run["y"]), "values": values})

    counts = collections.Counter(record["label"] for record in records)
    if len(records) != 109 or counts != {0: 61, 1: 48}:
        raise RuntimeError(f"Unexpected AIT cohort: {len(records)} records, labels={dict(counts)}")

    pooled = np.concatenate([record["values"] for record in records], axis=0)
    center, scale, feature_counts = mean_and_sd(pooled)
    for record in records:
        z = np.clip((record["values"] - center) / scale, -2.5, 2.5)
        record["z"] = z

    summaries = {}
    for label, name in ((0, "Human"), (1, "Agent")):
        group = [record["z"] for record in records if record["label"] == label]
        group_mean = np.full((WINDOWS, len(FEATURES)), np.nan)
        cell_counts = np.zeros((WINDOWS, len(FEATURES)), dtype=int)
        window_counts = []
        for window in range(WINDOWS):
            rows = [matrix[window] for matrix in group if matrix.shape[0] > window]
            window_counts.append(len(rows))
            if not rows:
                continue
            values = np.vstack(rows)
            valid = np.isfinite(values)
            cell_counts[window] = valid.sum(axis=0)
            group_mean[window] = np.divide(
                np.where(valid, values, 0.0).sum(axis=0),
                cell_counts[window],
                out=np.full(len(FEATURES), np.nan),
                where=cell_counts[window] > 0,
            )
        summaries[name] = {
            "mean_z": group_mean,
            "cell_counts": cell_counts,
            "window_counts": window_counts,
        }
    return records, summaries, center, scale, feature_counts, pilot


def run_feature_samples(records, feature):
    index = FEATURES.index(feature)
    samples = [[], []]
    for record in records:
        values = record["values"][:, index]
        observed = values[np.isfinite(values)]
        if observed.size:
            samples[record["label"]].append(observed.mean())
    return tuple(np.asarray(group) for group in samples)


def reflected_density(grid, sample, bandwidth, lower, upper):
    def kernels(centers):
        offsets = (grid[:, None] - centers) / bandwidth
        return np.exp(-0.5 * offsets**2)

    weights = kernels(sample) + kernels(2 * lower - sample)
    if np.isfinite(upper):
        weights += kernels(2 * upper - sample)
    return weights.mean(axis=1) / (bandwidth * np.sqrt(2 * np.pi))


def add_density_panels(fig, slot, records):
    area = slot.get_position(fig)
    layout = fig.add_gridspec(
        3, 1, left=area.x0, right=area.x1, top=area.y1 - .055,
        bottom=area.y0, hspace=.60,
    )
    fig.text(area.x0, area.y1 + .019, "c  Per-run feature densities",
             fontsize=8.2, fontweight="bold")
    axes = layout.subplots()
    for ax, (feature, title, lower, upper) in zip(axes, DENSITY_FEATURES):
        samples = run_feature_samples(records, feature)
        pooled = np.concatenate(samples)
        # Scott bandwidth from the pooled run means, shared by both curves.
        bandwidth = pooled.std(ddof=1) * pooled.size**(-1 / 5)
        grid = np.linspace(max(lower, pooled.min() - 3 * bandwidth),
                           min(upper, pooled.max() + 3 * bandwidth), 256)
        for sample, label, color, linestyle in zip(
            samples, ("Human", "Agent"), (BLUE, TEAL), ("-", (0, (3.2, 1.4))),
        ):
            density = reflected_density(grid, sample, bandwidth, lower, upper)
            ax.fill_between(grid, density, color=color, alpha=.14, linewidth=0)
            ax.plot(grid, density, color=color, linewidth=1.4, linestyle=linestyle,
                    label=label)

        ax.set_title(f"{feature}  {title}", loc="left", fontsize=7.1, pad=3)
        ax.set_xlim(grid[0], grid[-1])
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.tick_params(length=2, pad=2, labelsize=6.3)

    axes[1].set_ylabel("Density", fontsize=7, labelpad=2)
    fig.legend(*axes[0].get_legend_handles_labels(), ncols=2, frameon=False,
               loc="upper center", bbox_to_anchor=(area.x0 + area.width / 2, area.y0 - .075),
               fontsize=7.0, handlelength=2.3, columnspacing=1.4, borderaxespad=0)


def figure(summaries, density_records=None):
    apply()
    cmap = LinearSegmentedColormap.from_list(
        "cobalt_neutral_amber", [BLUE, "#f7fafd", "#c66b38"]
    )
    cmap.set_bad(MISSING)
    if density_records is None:
        fig, axes = plt.subplots(1, 2, figsize=(PAGE_WIDTH, 4.9), sharey=True)
    else:
        fig = plt.figure(figsize=(PAGE_WIDTH, 4.55))
        layout = fig.add_gridspec(
            1, 2, width_ratios=(2.3, 1), left=.065, right=.986,
            top=.93, bottom=.22, wspace=.16,
        )
        heatmaps = layout[0].subgridspec(1, 2, wspace=.09)
        human_ax = fig.add_subplot(heatmaps[0])
        agent_ax = fig.add_subplot(heatmaps[1], sharey=human_ax)
        agent_ax.tick_params(labelleft=False)
        axes = (human_ax, agent_ax)
        add_density_panels(fig, layout[1], density_records)

    last = None
    for ax, name, panel in zip(
        axes, ("Human", "Agent"), ("a", "b")
    ):
        means = summaries[name]["mean_z"]
        counts = summaries[name]["window_counts"]
        image = np.ma.masked_invalid(means.T)
        last = ax.imshow(
            image,
            aspect="auto",
            interpolation="nearest",
            cmap=cmap,
            vmin=-2.5,
            vmax=2.5,
        )
        for row, col in zip(*np.where(~np.isfinite(means.T))):
            ax.add_patch(Rectangle(
                (col - .5, row - .5), 1, 1,
                facecolor=MISSING, edgecolor="#afbac7",
                linewidth=0, hatch="///",
            ))
        for i, (current, following) in enumerate(zip(FEATURES, FEATURES[1:])):
            if current[0] != following[0]:
                ax.axhline(i + .5, color="white", linewidth=1.5)
        ax.set_title(
            f"{panel}  {name} (n={counts[0]} runs)",
            loc="left",
            fontsize=8.2,
            fontweight="bold",
            pad=6,
        )
        ax.set_yticks(np.arange(len(FEATURES)), FEATURES)
        for feature_index, tick in enumerate(ax.get_yticklabels()):
            tick.set_color({"B": BLUE, "S": TEAL, "T": AMBER}[FEATURES[feature_index][0]])
            tick.set_fontsize(6.1)
        ax.set_xticks(np.arange(WINDOWS))
        ax.set_xticklabels(
            [f"{window + 1}\n{count}" for window, count in enumerate(counts)],
            fontsize=5.1 if density_records is None else 6.0,
            linespacing=.9,
        )
        ax.set_xlim(-.5, WINDOWS - .5)
        ax.set_ylim(len(FEATURES) - .5, -.5)
        if density_records is None:
            ax.set_xlabel("Window index\n(second line: traces with a row)", fontsize=6.3, labelpad=2)
        ax.tick_params(length=0, pad=2)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel("Feature dimension", fontsize=6.8, labelpad=5)
    if density_records is None:
        fig.subplots_adjust(left=.105, right=.99, top=.93, bottom=.22, wspace=.25)
        colorbar_box = [.28, .085, .44, .022]
        colorbar_label = "Cohort-standardized feature mean (z; per-trace values clipped at ±2.5)"
        missing_anchor = (.99, .035)
    else:
        left, right = axes[0].get_position().x0, axes[1].get_position().x1
        fig.text((left + right) / 2, .149, "Window index (run count below)",
                 ha="center", fontsize=7.0)
        colorbar_box = [left + .055, .075, (right - left) * .52, .021]
        colorbar_label = "Mean clipped feature z score"
        missing_anchor = (right, .059)
    colorbar = fig.colorbar(
        last,
        cax=fig.add_axes(colorbar_box),
        orientation="horizontal",
        ticks=[-2.5, 0, 2.5],
    )
    colorbar.set_label(colorbar_label, fontsize=6.4, labelpad=2)
    colorbar.ax.tick_params(labelsize=5.8, length=2)
    colorbar.outline.set_linewidth(.4)
    fig.legend(
        handles=[Patch(facecolor=MISSING, edgecolor="#afbac7", hatch="///", label="No observed value")],
        loc="lower right",
        bbox_to_anchor=missing_anchor,
        fontsize=6.1,
        frameon=False,
    )
    return fig


def json_ready(summaries, center, scale, feature_counts, pilot):
    def rounded(array):
        values = np.asarray(array, dtype=float)
        return [[None if not np.isfinite(value) else round(float(value), 6)
                 for value in row] for row in values]

    archive = pathlib.Path(pilot.RAW) / "data.zip"
    return {
        "schema_version": "ait-bst-window-cohort-mean-v1",
        "input_archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "trace_count": 109,
        "label_counts": {"Human": 61, "Agent": 48},
        "window_events": 8,
        "minimum_events_in_final_window": 4,
        "maximum_events_per_trace": 128,
        "features": list(FEATURES),
        "global_feature_means": [
            round(float(x), 6) if feature_counts[i] and np.isfinite(x) else None
            for i, x in enumerate(center)
        ],
        "global_feature_sds": [
            round(float(x), 6) if feature_counts[i] and np.isfinite(x) else None
            for i, x in enumerate(scale)
        ],
        "global_feature_observation_counts": [int(x) for x in feature_counts],
        "standardization": "feature-wise pooled population z score over all eligible cohort windows; each trace-window value is clipped to [-2.5, 2.5] before averaging",
        "aggregation": "separate arithmetic mean for each released label, window position, and feature; NaNs excluded",
        "groups": {
            name: {
                "window_counts": values["window_counts"],
                "cell_counts": values["cell_counts"].tolist(),
                "mean_z": rounded(values["mean_z"]),
            }
            for name, values in summaries.items()
        },
        "scope": "descriptive cohort means; labels are released AIT source-mode labels, not actor identity or intrinsic behavior",
    }


def main():
    records, summaries, center, scale, feature_counts, pilot = build_cohort()
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    (RESULTS / "means.json").write_text(
        json.dumps(json_ready(summaries, center, scale, feature_counts, pilot),
                   ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    fig = figure(summaries, records if PAPER_OUT else None)
    save(fig, FIGURE_NAME, (FIGURES,))
    print(json.dumps({
        "figure": str(FIGURES / f"{FIGURE_NAME}.pdf"),
        "summary": str(RESULTS / "means.json"),
        "eligible_runs": len(records),
        "human_window_counts": summaries["Human"]["window_counts"],
        "agent_window_counts": summaries["Agent"]["window_counts"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
