#!/usr/bin/env python3
"""Build Figure 9: nested ablations, few-shot adaptation, and transfer limits."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
RESULTS = ROOT / "research/results/human_agent_bst_v3/pooled/results.json"
FEWSHOT = ROOT / "research/results/human_agent_bst_v3/few_shot_transfer/metrics.json"
UNIVERSAL = ROOT / "research/results/human_agent_bst_v3/universal_fingerprint/metrics.json"
TRACEML = ROOT / "research/results/human_agent_bst_v3/traceml_external/metrics.json"
ARC3 = ROOT / "research/results/human_agent_bst_v3/arc3_external/metrics.json"
COLLABSKILL = ROOT / "research/results/human_agent_bst_v3/collabskill_external/metrics.json"
FIG_DIR = ROOT / "research/paper/figures"
OUT = ROOT / "research/results/human_agent_bst_v3/pooled/fig9_method_evidence_v10_provenance.json"

NAVY = "#203743"
TEAL = "#268c8b"
ORANGE = "#d17b35"
BLUE = "#5276a7"
GRAY = "#89979c"
MUTED = "#617684"
GRID = "#dce5e8"
GREEN = "#5b8f68"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7,
    "axes.titlesize": 7.5,
    "axes.labelsize": 6.6,
    "xtick.labelsize": 6,
    "ytick.labelsize": 5.7,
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


def style(ax, *, ygrid=False):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="y" if ygrid else "x", color=GRID, linewidth=0.5, zorder=0)
    ax.tick_params(axis="both", length=0, pad=2.5)


def ci(metric):
    bounds = metric.get("task_ci95", metric.get("task_bootstrap_95CI"))
    if bounds is None:
        raise KeyError("Missing task-level bootstrap interval")
    return [100 * float(x) for x in bounds]


def add_ci(ax, metric, y, color, marker, label=True, label_offset=0.7):
    value = 100 * metric["task_macro_BA"]
    low, high = ci(metric)
    ax.errorbar(value, y, xerr=[[value - low], [high - value]], fmt=marker,
                color=color, mfc=color, mec="white", mew=0.35, ms=3.5,
                capsize=1.25, lw=0.75, zorder=3)
    if label:
        ax.text(value + label_offset, y, f"{value:.1f}", ha="left", va="center",
                fontsize=4.8, color=color)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    results = json.loads(RESULTS.read_text())
    fewshot = json.loads(FEWSHOT.read_text())
    universal = json.loads(UNIVERSAL.read_text())
    traceml = json.loads(TRACEML.read_text())
    arc3 = json.loads(ARC3.read_text())
    collabskill = json.loads(COLLABSKILL.read_text())

    fig = plt.figure(figsize=(7.12, 6.95))
    grid = fig.add_gridspec(
        3, 2, width_ratios=[1.08, 1.0], height_ratios=[1.08, 1.22, 0.95],
        left=0.115, right=0.985, top=0.865, bottom=0.11,
        hspace=0.62, wspace=0.40,
    )
    fig.text(0.115, 0.973,
             "Integrated B/S helps after calibration; zero-shot transfer remains limited",
             ha="left", va="top", fontsize=8.2, fontweight="bold", color=NAVY)
    fig.text(0.115, 0.935,
             "Task-held-out evidence separates within-release accuracy from target-task adaptation.",
             ha="left", va="top", fontsize=6.5, color=MUTED)

    # A: nested held-out tasks, benchmark families, and AIT source groups.
    ax = fig.add_subplot(grid[0, 0])
    rows = [
        ("CTH · task (54)", results["nested_ablation_summary"]["compact_BS"]["CTH"],
         results["nested_task_summary"]["CTH"]),
        ("CTH · family (5)", results["cth_benchmark_holdout"]["compact_BS_summary"]["CTH"],
         results["cth_benchmark_holdout"]["summary"]["CTH"]),
        ("AIT · task (12)", results["nested_ablation_summary"]["compact_BS"]["AIT"],
         results["nested_task_summary"]["AIT"]),
        ("AIT · participant/model", results["ait_source_pure_BS_summary"]["AIT"],
         results["ait_source_summary"]["AIT"]),
    ]
    for y, (label, compact, integrated) in zip(np.arange(4)[::-1], rows):
        x0, x1 = 100 * compact["task_macro_BA"], 100 * integrated["task_macro_BA"]
        ax.plot([x0, x1], [y, y], color=GRID, lw=0.85, zorder=1)
        for metric, offset, color, marker in [
            (compact, -0.105, GRAY, "s"), (integrated, 0.105, TEAL, "o")]:
            add_ci(ax, metric, y + offset, color, marker, label=False)
            value = 100 * metric["task_macro_BA"]
            ax.text(value + 0.8, y + offset, f"{value:.1f}", ha="left", va="center",
                    fontsize=4.7, color=color)
    ax.axvline(50, color=MUTED, lw=0.65, ls=(0, (3, 2)), zorder=0)
    ax.axhline(1.5, color=GRID, lw=0.65)
    ax.set_xlim(38, 102)
    ax.set_xticks([40, 50, 60, 70, 80, 90, 100])
    ax.set_ylim(-0.5, 3.5)
    ax.set_yticks(np.arange(4), [row[0] for row in rows][::-1])
    ax.set_xlabel("Task-macro BA (%)")
    ax.set_title("A · Nested host-log ablation", loc="left", fontweight="bold", pad=5)
    style(ax)

    # C: strict, zero-shot source transfer.
    axc = fig.add_subplot(grid[0, 1])
    transfer = [
        ("AIT→CTH · event-free", "AIT_to_CTH", "universal", "BS", GREEN, "o"),
        ("AIT→CTH · compact", "AIT_to_CTH", "compact_BS_summary", "compact_BS", ORANGE, "s"),
        ("AIT→CTH · integrated", "AIT_to_CTH", "selected_summary", "expanded_BS", TEAL, "D"),
        ("CTH→AIT · event-free", "CTH_to_AIT", "universal", "BS", GREEN, "o"),
        ("CTH→AIT · compact", "CTH_to_AIT", "compact_BS_summary", "compact_BS", ORANGE, "s"),
        ("CTH→AIT · integrated", "CTH_to_AIT", "selected_summary", "expanded_BS", TEAL, "D"),
    ]
    transfer_values = {}
    for y, (label, direction, section, arm, color, marker) in zip(np.arange(6)[::-1], transfer):
        target = "CTH" if direction.endswith("CTH") else "AIT"
        metric = (universal["strict_transfer"][direction][arm]["target"] if section == "universal"
                  else results["cross_dataset_transfer"][direction][section][target])
        add_ci(axc, metric, float(y), color, marker, label=False)
        value = 100 * metric["task_macro_BA"]
        axc.text(value + 0.65, y, f"{value:.1f}", ha="left", va="center",
                 fontsize=4.45, color=color)
        transfer_values[label] = metric["task_macro_BA"]
    axc.axvline(50, color=MUTED, lw=0.65, ls=(0, (3, 2)), zorder=0)
    axc.axhline(2.5, color=GRID, lw=0.65)
    axc.set_xlim(36, 78)
    axc.set_xticks([40, 50, 60, 70])
    axc.set_ylim(-0.55, 5.55)
    axc.set_yticks(np.arange(6), [row[0] for row in transfer][::-1])
    axc.set_xlabel("Target-task BA (%)")
    axc.set_title("C · Zero-shot source transfer", loc="left", fontweight="bold", pad=5)
    style(axc)

    # B: supervised target-task support; support and test task sets are disjoint.
    subgrid = grid[1, :].subgridspec(1, 2, wspace=0.26)
    adaptation_axes = [fig.add_subplot(subgrid[0, 0]), fig.add_subplot(subgrid[0, 1])]
    adaptation_specs = [
        ("AIT→CTH · 54 target tasks", "AIT_to_CTH", [0, 1, 2, 4, 8]),
        ("CTH→AIT · 12 target tasks", "CTH_to_AIT", [0, 1, 2, 3]),
    ]
    adaptation_values = {}
    styles = [
        ("integrated_BS_refit", "Integrated B/S refit", TEAL, "D", "-"),
        ("compact_BS_refit", "Compact B/S refit", GRAY, "s", "-"),
        ("integrated_BS_threshold_only", "Integrated B/S; threshold only", ORANGE, "^", "--"),
    ]
    for axis, (title, direction, ks) in zip(adaptation_axes, adaptation_specs):
        direction_results = fewshot["directions"][direction]
        adaptation_values[direction] = {}
        for arm, label, color, marker, linestyle in styles:
            vals = direction_results[arm]
            means = np.asarray([100 * vals[str(k)]["mean_task_macro_BA"] for k in ks])
            lows = np.asarray([100 * vals[str(k)]["split_P10_task_macro_BA"] for k in ks])
            highs = np.asarray([100 * vals[str(k)]["split_P90_task_macro_BA"] for k in ks])
            axis.plot(ks, means, color=color, marker=marker, linestyle=linestyle,
                      ms=3.3, lw=0.9, mec="white", mew=0.35, zorder=3)
            axis.errorbar(ks, means, yerr=[means - lows, highs - means], fmt="none",
                          ecolor=color, capsize=1.25, lw=0.65, zorder=2)
            adaptation_values[direction][arm] = means.tolist()
        axis.axhline(50, color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=0)
        axis.set_ylim(45, 96)
        axis.set_xlim(min(ks) - 0.3, max(ks) + 0.6)
        axis.set_xticks(ks)
        axis.set_xlabel("Labeled target support tasks")
        axis.set_title(title, loc="left", fontsize=6.5, fontweight="bold", pad=4)
        style(axis, ygrid=True)
        if axis is adaptation_axes[0]:
            axis.set_ylabel("Task-macro BA (%)")
            axis.set_yticks([50, 60, 70, 80, 90])
        else:
            axis.set_yticklabels([])
    adaptation_axes[0].set_title("B · Few-shot target-task adaptation — AIT→CTH",
                                 loc="left", fontsize=6.5, fontweight="bold", pad=4)
    adaptation_axes[1].set_title("Few-shot target-task adaptation — CTH→AIT",
                                 loc="left", fontsize=6.5, fontweight="bold", pad=4)
    # D: cross-modal behavior summaries, explicitly separate from host telemetry.
    axd = fig.add_subplot(grid[2, :])
    tm_macro = {(r["protocol"], r["arm"]): r["balanced_accuracy"]
                for r in traceml["summaries"] if r["competition"] == "macro"}
    arc = arc3["metrics"]["all_outcomes"]
    collab = collabskill["splits"]["task_participant_joint"]["arms"]
    cross_rows = [
        ("TraceML · complete", tm_macro[("full trajectory", "B")],
         tm_macro[("full trajectory", "B/S")]),
        ("TraceML · 4-step prefix", tm_macro[("fixed 4-version prefix", "B")],
         tm_macro[("fixed 4-version prefix", "B/S")]),
        ("ARC3 · unseen game", arc["leave_one_game_out"]["B"]["task_macro_BA"],
         arc["leave_one_game_out"]["B/S"]["task_macro_BA"]),
        ("ARC3 · joint game/source", arc["joint_game_source_holdout"]["B"]["task_macro_BA"],
         arc["joint_game_source_holdout"]["B/S"]["task_macro_BA"]),
        ("CollabSkill · task/participant", collab["B"]["task_macro_BA"],
         collab["B_S"]["task_macro_BA"]),
    ]
    for y, (label, b, bs) in zip(np.arange(len(cross_rows))[::-1], cross_rows):
        b, bs = 100 * b, 100 * bs
        axd.plot([b, bs], [y, y], color=GRID, lw=0.85, zorder=1)
        axd.scatter([b], [y - 0.07], color=BLUE, marker="s", s=17, edgecolor="white",
                    linewidth=0.35, zorder=3)
        axd.scatter([bs], [y + 0.07], color=TEAL, marker="D", s=17, edgecolor="white",
                    linewidth=0.35, zorder=3)
        axd.text(b - 0.7, y - 0.07, f"{b:.1f}", ha="right", va="center",
                 fontsize=4.8, color=BLUE)
        axd.text(bs + 0.7, y + 0.07, f"{bs:.1f}", ha="left", va="center",
                 fontsize=4.8, color=TEAL)
    axd.axvline(50, color=MUTED, lw=0.65, ls=(0, (3, 2)), zorder=0)
    axd.set_xlim(47, 101)
    axd.set_xticks([50, 60, 70, 80, 90, 100])
    axd.set_ylim(-0.55, len(cross_rows) - 0.45)
    axd.set_yticks(np.arange(len(cross_rows)), [row[0] for row in cross_rows][::-1])
    axd.set_xlabel("Task- or competition-macro BA (%)")
    axd.set_title("D · Cross-modal B versus B/S stress tests", loc="left",
                  fontweight="bold", pad=5)
    style(axd)

    fig.text(0.115, 0.034,
             "B: teal diamonds = integrated refit; gray squares = compact refit; dashed orange triangles = threshold only. Action/message tests use different sensors and tasks.",
             ha="left", va="bottom", fontsize=5.5, color=MUTED)

    out_files = {
        "png": FIG_DIR / "ha-recognition-method-evidence-v10.png",
        "pdf": FIG_DIR / "ha-recognition-method-evidence-v10.pdf",
        "svg": FIG_DIR / "ha-recognition-method-evidence-v10.svg",
    }
    for ext, path in out_files.items():
        fig.savefig(path, dpi=360 if ext == "png" else None)
    plt.close(fig)
    inputs = [RESULTS, FEWSHOT, UNIVERSAL, TRACEML, ARC3, COLLABSKILL,
              Path(__file__).resolve()]
    provenance = {
        "figure": {key: str(path.relative_to(ROOT)) for key, path in out_files.items()},
        "input_sha256": {str(path.relative_to(ROOT)): digest(path) for path in inputs},
        "panels": {
            "A": "Nested held-out host-log B/S versus no-command-vector ablations; task-bootstrap 95% intervals.",
            "B": "Few-shot support-task adaptation; teal diamonds are integrated refit, gray squares compact refit, dashed orange triangles threshold only. One hundred repeated target-task-disjoint splits; whiskers are P10-P90 split sensitivity, not confidence intervals.",
            "C": "Strict zero-shot CTH/AIT transfer; task-bootstrap 95% intervals.",
            "D": "Point estimates for B and B/S across action/message modalities; not host-log results.",
        },
        "adaptation_values": adaptation_values,
        "zero_shot_transfer_values": transfer_values,
        "cross_modal_values": {row[0]: {"B": row[1], "B/S": row[2]} for row in cross_rows},
    }
    OUT.write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({"figure": {k: str(v) for k, v in out_files.items()},
                      "adaptation": adaptation_values,
                      "transfer": transfer_values}, indent=2))


if __name__ == "__main__":
    main()
