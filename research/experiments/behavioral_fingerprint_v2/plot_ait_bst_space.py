#!/usr/bin/env python3
"""Exploratory AIT map of the per-trace B/S/T fingerprint space.

This is a descriptive visualization, not an evaluation arm. The 2D and 3D
metric-MDS coordinates are fitted without labels; Human/Agent and task labels
are added only for display. Each behavioral block receives equal weight in
the dissimilarity matrix, with fixed tool-presence Jaccard included in B.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.spatial.distance import pdist, squareform
from sklearn.impute import SimpleImputer
from sklearn.manifold import MDS
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from attackagent.fingerprint_v2 import (  # noqa: E402
    category_features,
    command_composition_profile,
    fingerprint_matrix,
    summarize,
)
from research.experiments.matched_fingerprint_v1 import run as base  # noqa: E402

OUT = ROOT / "research/results/behavioral_fingerprint_v2/ait_bst_space"
SEED = 20261112
MODE_COLORS = {"human": "#2676bd", "agent": "#e38b45"}
NAVY = "#17324f"
MUTED = "#64758a"
GRID = "#d9e2ec"


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cohort_distance(rows: list[dict]) -> tuple[np.ndarray, dict]:
    features = {name: [] for name in "BST"}
    repertoires = []
    raw_hashes = []
    for row in rows:
        commands = row["commands"][:128]
        blocks, _ = fingerprint_matrix(
            commands,
            actions=row["actions"][:128],
            timestamps=row["timestamps"],
            window=8,
            min_window_events=4,
            max_events=128,
        )
        categories = category_features(commands, row["timestamps"])
        repertoires.append(command_composition_profile(commands).astype(bool))
        raw_hashes.append(row["raw_hash"])
        for name in "BST":
            scalar = summarize(blocks[name]) if blocks is not None else np.full(24, np.nan)
            features[name].append(np.r_[scalar, categories[name + "_cat"]])

    block_distances: dict[str, np.ndarray] = {}
    block_coverage: dict[str, float] = {}
    for name, values in features.items():
        matrix = np.asarray(values, dtype=float)
        block_coverage[name] = float(np.isfinite(matrix).mean())
        imputed = SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(matrix)
        standardized = StandardScaler().fit_transform(imputed)
        distance = squareform(pdist(standardized, metric="euclidean")) / np.sqrt(standardized.shape[1])
        positive = distance[distance > 0]
        scale = float(np.median(positive)) if positive.size else 1.0
        block_distances[name] = distance / scale

    repertoire = np.asarray(repertoires, dtype=bool)
    jaccard = squareform(pdist(repertoire.astype(float), metric="jaccard"))
    positive = jaccard[jaccard > 0]
    jaccard_scale = float(np.median(positive)) if positive.size else 1.0
    block_distances["B"] = 0.5 * block_distances["B"] + 0.5 * jaccard / jaccard_scale

    # All three blocks have a median nonzero distance of approximately one.
    # This gives B, S, and observed launch-gap T equal influence in the map.
    distance = sum(block_distances[name] for name in "BST") / 3.0
    np.fill_diagonal(distance, 0.0)
    audit = {
        "feature_dimensions": {name: int(values[0].shape[0]) for name, values in features.items()},
        "finite_feature_fraction": block_coverage,
        "block_distance_median_before_equal_weighting": {
            name: float(np.median(values[values > 0])) for name, values in block_distances.items()
        },
        "cohort_hash_sha256": hashlib.sha256("\n".join(sorted(raw_hashes)).encode()).hexdigest(),
    }
    return distance, audit


def draw(rows: list[dict], tasks: list[str], distance: np.ndarray) -> tuple[dict, dict]:
    mode = np.asarray([row["mode"] for row in rows])
    task = np.asarray([row["task"] for row in rows])
    coordinates: dict[int, np.ndarray] = {}
    fit_stats: dict[str, float] = {}
    for dimensions in (2, 3):
        model = MDS(
            n_components=dimensions,
            dissimilarity="precomputed",
            metric=True,
            normalized_stress="auto",
            random_state=SEED,
            n_init=8,
            max_iter=800,
            eps=1e-6,
        )
        coordinates[dimensions] = model.fit_transform(distance)
        fit_stats[f"{dimensions}d_stress"] = float(model.stress_)

    fit_stats["mode_silhouette_in_bst_distance"] = float(
        silhouette_score(distance, mode, metric="precomputed")
    )
    fit_stats["task_silhouette_in_bst_distance"] = float(
        silhouette_score(distance, task, metric="precomputed")
    )

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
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

    fig = plt.figure(figsize=(10.4, 3.55))
    ax_mode = fig.add_subplot(131)
    ax_task = fig.add_subplot(132)
    ax_3d = fig.add_subplot(133, projection="3d")
    xy = coordinates[2]
    xyz = coordinates[3]

    for label in ("human", "agent"):
        selected = mode == label
        ax_mode.scatter(
            xy[selected, 0], xy[selected, 1], s=28, c=MODE_COLORS[label],
            alpha=0.84, edgecolors="white", linewidths=0.45,
        )
        ax_3d.scatter(
            xyz[selected, 0], xyz[selected, 1], xyz[selected, 2], s=27,
            c=MODE_COLORS[label], alpha=0.84, edgecolors="white",
            linewidths=0.45, depthshade=False,
        )

    for axis in (ax_mode, ax_task):
        axis.grid(color="#e7edf2", linewidth=0.55)
        axis.spines[["top", "right", "left", "bottom"]].set_visible(False)
        axis.tick_params(length=0, pad=2)
        axis.set_xlabel("MDS 1")
        axis.set_ylabel("MDS 2")

    ax_mode.set_title("Recorded mode", loc="left", weight="bold")
    ax_task.set_title("Task groups", loc="left", weight="bold")

    palette = plt.get_cmap("tab20")(np.linspace(0, 1, len(tasks)))
    task_colors = {name: palette[i] for i, name in enumerate(tasks)}
    for task_name in tasks:
        task_mask = task == task_name
        for label, marker in (("human", "o"), ("agent", "^")):
            selected = task_mask & (mode == label)
            if not selected.any():
                continue
            ax_task.scatter(
                xy[selected, 0], xy[selected, 1], s=25, c=[task_colors[task_name]],
                marker=marker, alpha=0.88, edgecolors="white", linewidths=0.4,
            )

    mode_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=MODE_COLORS["human"],
               markersize=5.7, label="Human"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=MODE_COLORS["agent"],
               markersize=5.7, label="Agent"),
    ]
    ax_mode.legend(handles=mode_handles, frameon=False, loc="best", fontsize=7,
                   handletextpad=0.4, borderaxespad=0.2)
    shape_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=MUTED,
               markersize=5.4, label="Human"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=MUTED,
               markersize=5.4, label="Agent"),
    ]
    ax_task.legend(handles=shape_handles, frameon=False, loc="best", fontsize=7,
                   handletextpad=0.4, borderaxespad=0.2)

    ax_3d.set_title("3D projection", loc="left", weight="bold", pad=5)
    # MDS axes have no direct behavioral meaning; keep the perspective cube
    # while removing redundant numeric labels that crowd a compact paper panel.
    for setter in (ax_3d.set_xticks, ax_3d.set_yticks, ax_3d.set_zticks):
        setter([-1.0, 0.0, 1.0])
    ax_3d.set_xticklabels([])
    ax_3d.set_yticklabels([])
    ax_3d.set_zticklabels([])
    ax_3d.set_xlabel("")
    ax_3d.set_ylabel("")
    ax_3d.set_zlabel("")
    ax_3d.tick_params(length=0, pad=0)
    ax_3d.view_init(elev=22, azim=-58)
    ax_3d.set_box_aspect((1, 1, 0.8))
    for axis in (ax_3d.xaxis, ax_3d.yaxis, ax_3d.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor(GRID)
        axis._axinfo["grid"]["color"] = (0.83, 0.87, 0.91, 0.55)
    ax_3d.legend(handles=mode_handles, frameon=False, loc="upper left", fontsize=6.7,
                 handletextpad=0.3, borderaxespad=0.1)

    fig.suptitle(
        "AIT full B/S/T profiles · 109 traces · exploratory metric-MDS",
        x=0.015, y=1.01, ha="left", fontsize=10, weight="bold",
    )
    fig.subplots_adjust(left=0.055, right=0.99, top=0.84, bottom=0.10, wspace=0.36)
    OUT.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(OUT / f"ait-bst-space.{extension}", dpi=260 if extension == "png" else None)
    plt.close(fig)
    return fit_stats, {str(dim): coordinates[dim].round(8).tolist() for dim in (2, 3)}


def main() -> None:
    rows, tasks, _ = base.build_ait()
    distance, audit = cohort_distance(rows)
    stats, coordinates = draw(rows, tasks, distance)
    audit.update({
        "dataset": "AIT",
        "runs": len(rows),
        "tasks": len(tasks),
        "modes": {name: sum(row["mode"] == name for row in rows) for name in ("human", "agent")},
        "window_events": 8,
        "min_window_events": 4,
        "max_trace_events": 128,
        "block_distance": "median-normalized within-block distances; equal-weight mean of B, S, T; B averages continuous B features with fixed-tool Jaccard",
        "coordinates": "metric MDS; fitted without labels; axes have no direct B/S/T interpretation",
        "fit_stats": stats,
        "seed": SEED,
        "feature_code_sha256": sha256(ROOT / "attackagent/fingerprint_v2.py"),
        "runner_code_sha256": sha256(pathlib.Path(__file__)),
        "coordinate_sha256": hashlib.sha256(json.dumps(coordinates, sort_keys=True).encode()).hexdigest(),
        "status": "exploratory visualization only; not a predictive evaluation",
    })
    (OUT / "provenance.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"output": str(OUT), "runs": len(rows), **stats}, indent=2))


if __name__ == "__main__":
    main()
