#!/usr/bin/env python3
"""Build Figure 9: integrated host-fingerprint evidence and transfer limits."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[4]
RESULTS = ROOT / "research/results/human_agent_bst_v3/pooled/results.json"
TRACEML = ROOT / "research/results/human_agent_bst_v3/traceml_external/metrics.json"
ARC3 = ROOT / "research/results/human_agent_bst_v3/arc3_external/metrics.json"
COLLABSKILL = ROOT / "research/results/human_agent_bst_v3/collabskill_external/metrics.json"
UNIVERSAL = ROOT / "research/results/human_agent_bst_v3/universal_fingerprint/metrics.json"
FIG_DIR = ROOT / "research/paper/figures"
OUT = ROOT / "research/results/human_agent_bst_v3/pooled/fig9_method_evidence_v9_provenance.json"

NAVY = "#203743"
TEAL = "#268c8b"
ORANGE = "#d17b35"
BLUE = "#5276a7"
GRAY = "#89979c"
MUTED = "#617684"
GRID = "#dce5e8"

COLORS = {
    "compact_BS": ORANGE,
    "B_command_repertoire": BLUE,
    "expanded_BS": TEAL,
    "length": GRAY,
    "B": BLUE,
    "B+S": TEAL,
    "B_composition": "#8db6cf",
    "B_composition+S": "#7669ad",
    "B/S": TEAL,
    "S": ORANGE,
    "T": "#7669ad",
    "B+T": "#8db6cf",
    "B+S+T": "#5b8f68",
}
MARKERS = {
    "compact_BS": "s",
    "B_command_repertoire": "D",
    "expanded_BS": "o",
    "length": "x",
    "B": "s",
    "B+S": "o",
    "B_composition": "s",
    "B_composition+S": "o",
    "B/S": "D",
    "S": "^",
    "T": "v",
    "B+T": "P",
    "B+S+T": "o",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7,
    "axes.titlesize": 8,
    "axes.labelsize": 7,
    "xtick.labelsize": 6.2,
    "ytick.labelsize": 6.0,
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


def style_axis(ax, *, ygrid: bool = False) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y" if ygrid else "x", color=GRID, linewidth=0.55, zorder=0)
    ax.tick_params(axis="both", length=0, pad=3)


def add_labeled_point(ax, metric: dict, y: float, color: str, marker: str,
                      *, label: bool = True, fontsize: float = 5.4) -> None:
    value = 100 * metric["task_macro_BA"]
    ci = metric.get("task_ci95", metric.get("task_bootstrap_95CI"))
    low, high = [100 * v for v in ci]
    ax.errorbar(
        value, y, xerr=[[value - low], [high - value]], fmt=marker,
        color=color, mfc=color, mec="white", mew=0.35,
        ms=4.0, capsize=1.8, lw=0.9, zorder=3,
    )
    if label:
        ax.text(high + 0.75, y, f"{value:.1f}", ha="left", va="center",
                fontsize=fontsize, color=color)
    return None


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    results = json.loads(RESULTS.read_text())
    traceml = json.loads(TRACEML.read_text())
    arc3 = json.loads(ARC3.read_text())
    collabskill = json.loads(COLLABSKILL.read_text())
    universal = json.loads(UNIVERSAL.read_text())

    figure = plt.figure(figsize=(7.12, 7.45))
    grid = figure.add_gridspec(
        3, 2, width_ratios=[1.16, 1.0], height_ratios=[1.24, 1.0, 1.35],
        left=0.095, right=0.985, top=0.865, bottom=0.19,
        hspace=0.57, wspace=0.43,
    )
    figure.text(
        0.095, 0.973,
        "Integrated fingerprints help within releases; collection shift limits transfer",
        ha="left", va="top", fontsize=8.0, fontweight="bold", color=NAVY,
    )
    figure.text(
        0.095, 0.934,
        "Host-log ablations, strict transfer, and cross-modal tests measure different settings.",
        ha="left", va="top", fontsize=6.5, color=MUTED,
    )

    # A: paired nested host-log comparison. The full B/S fingerprint places
    # command-presence evidence inside B; the ablation hides named actions.
    ax = figure.add_subplot(grid[0, 0])
    rows = [
        (
            "CTH · task (54)",
            results["nested_ablation_summary"]["compact_BS"]["CTH"],
            results["nested_task_summary"]["CTH"],
        ),
        (
            "CTH · family (5)",
            results["cth_benchmark_holdout"]["compact_BS_summary"]["CTH"],
            results["cth_benchmark_holdout"]["summary"]["CTH"],
        ),
        (
            "AIT · task (12)",
            results["nested_ablation_summary"]["compact_BS"]["AIT"],
            results["nested_task_summary"]["AIT"],
        ),
        (
            "AIT · participant/model",
            results["ait_source_pure_BS_summary"]["AIT"],
            results["ait_source_summary"]["AIT"],
        ),
    ]
    pair_arms = [
        ("B/S; no command-name vector", "compact", GRAY, "s"),
        ("Integrated B/S fingerprint", "integrated", TEAL, "o"),
    ]
    y_positions = np.arange(len(rows))[::-1]
    host_ablation_values: dict[str, dict[str, dict[str, object]]] = {}
    for y, (row_label, compact_metric, full_metric) in zip(y_positions, rows):
        host_ablation_values[row_label] = {}
        metrics = {"compact": compact_metric, "integrated": full_metric}
        y_offsets = {"compact": -0.10, "integrated": 0.10}
        x_values = {arm: 100 * metric["task_macro_BA"] for arm, metric in metrics.items()}
        ax.plot([x_values["compact"], x_values["integrated"]], [y, y],
                color=GRID, lw=1.0, zorder=1)
        for label, arm, color, marker in pair_arms:
            metric = metrics[arm]
            value = 100 * metric["task_macro_BA"]
            ci = metric.get("task_ci95", metric.get("task_bootstrap_95CI"))
            low, high = [100 * v for v in ci]
            offset = y_offsets[arm]
            ax.errorbar(
                value, y + offset, xerr=[[value - low], [high - value]], fmt=marker,
                color=color, mfc=color, mec="white", mew=0.35,
                ms=3.7, capsize=1.35, lw=0.8, zorder=3,
            )
            ax.text(value + 1.0, y + offset, f"{value:.1f}", ha="left", va="center",
                    fontsize=4.9, color=color)
            host_ablation_values[row_label][arm] = {
                "task_macro_BA": metric["task_macro_BA"],
                "task_ci95": ci,
            }
    ax.axvline(50, color=MUTED, lw=0.7, ls=(0, (3, 2)), zorder=0)
    ax.axhline(1.5, color=GRID, lw=0.75)
    ax.set_xlim(35, 102)
    ax.set_xticks([40, 50, 60, 70, 80, 90, 100])
    ax.set_ylim(-0.5, 3.5)
    ax.set_yticks(y_positions, [row[0] for row in rows])
    ax.set_xlabel("Task-macro BA (%)")
    ax.set_title("A · Nested host-log fingerprint ablation", loc="left", fontweight="bold", pad=6)
    style_axis(ax)
    ax.spines["left"].set_visible(False)

    # B: external role-blind message-stream diagnostic. Role labels are targets;
    # all feature arms use only numeric surface and ordering summaries.
    axb = figure.add_subplot(grid[0, 1])
    cs_arms = [
        ("Length", "length_only", GRAY, "x"),
        ("B", "B", BLUE, "s"),
        ("S", "S", ORANGE, "^"),
        ("B+S", "B_S", TEAL, "D"),
    ]
    cs_splits = [
        ("Task + participant held out", "task_participant_joint"),
        ("Agent configuration held out", "agent_config_holdout"),
    ]
    offsets = np.linspace(-0.24, 0.24, len(cs_arms))
    collabskill_values: dict[str, dict[str, dict[str, object]]] = {}
    for y, (split_label, split_key) in zip([1, 0], cs_splits):
        collabskill_values[split_key] = {}
        for offset, (arm_label, arm, color, marker) in zip(offsets, cs_arms):
            metric = collabskill["splits"][split_key]["arms"][arm]
            value = 100 * metric["task_macro_BA"]
            low, high = [100 * v for v in metric["task_bootstrap_95"]]
            axb.errorbar(
                value, y + offset, xerr=[[value - low], [high - value]], fmt=marker,
                color=color, mfc=color, mec="white", mew=0.35,
                ms=3.4, capsize=1.5, lw=0.8, zorder=3,
            )
            axb.text(high + 0.5, y + offset, f"{value:.1f}", ha="left", va="center",
                     fontsize=4.6, color=color)
            collabskill_values[split_key][arm] = {
                "task_macro_BA": metric["task_macro_BA"],
                "task_ci95": metric["task_bootstrap_95"],
            }
    axb.axvline(50, color=MUTED, lw=0.7, ls=(0, (3, 2)), zorder=0)
    axb.set_xlim(48, 101)
    axb.set_xticks([50, 60, 70, 80, 90, 100])
    axb.set_ylim(-0.55, 1.55)
    axb.set_yticks([0, 1], [cs_splits[1][0], cs_splits[0][0]])
    axb.set_xlabel("Task-macro BA (%)")
    axb.set_title("B · CollabSkill message-stream test", loc="left", fontweight="bold", pad=6)
    cs_handles = [
        Line2D([0], [0], marker=marker, color="white", markerfacecolor=color,
               markeredgecolor=color, markersize=3.6, label=label)
        for label, _, color, marker in cs_arms
    ]
    axb.legend(handles=cs_handles, loc="upper center", bbox_to_anchor=(0.5, 1.02),
               ncol=4, frameon=False, fontsize=4.8, handletextpad=0.2,
               columnspacing=0.65, borderaxespad=0.0)
    style_axis(axb)
    axb.spines["left"].set_visible(False)

    # C: strict transfer; compare event-name-free, no-command-vector, and integrated features.
    axc = figure.add_subplot(grid[1, 0])
    transfer_specs = [
        ("AIT→CTH · event-free", "AIT_to_CTH", "CTH", "universal", "BS"),
        ("AIT→CTH · no command vector", "AIT_to_CTH", "CTH", "compact_BS_summary", "compact_BS"),
        ("AIT→CTH · integrated", "AIT_to_CTH", "CTH", "selected_summary", "expanded_BS"),
        ("CTH→AIT · event-free", "CTH_to_AIT", "AIT", "universal", "BS"),
        ("CTH→AIT · no command vector", "CTH_to_AIT", "AIT", "compact_BS_summary", "compact_BS"),
        ("CTH→AIT · integrated", "CTH_to_AIT", "AIT", "selected_summary", "expanded_BS"),
    ]
    transfer_values: dict[str, float] = {}
    for y, (label, direction, target, summary_key, arm) in zip(range(5, -1, -1), transfer_specs):
        if summary_key == "universal":
            metric = universal["strict_transfer"][direction][arm]["target"]
            color, marker = "#5b8f68", "o"
        else:
            metric = results["cross_dataset_transfer"][direction][summary_key][target]
            color, marker = (ORANGE, "s") if arm == "compact_BS" else (TEAL, "D")
        add_labeled_point(axc, metric, float(y), color, marker, fontsize=4.6)
        transfer_values[label] = metric["task_macro_BA"]
    axc.axvline(50, color=MUTED, lw=0.7, ls=(0, (3, 2)), zorder=0)
    axc.axhline(2.5, color=GRID, lw=0.75)
    axc.set_xlim(35, 82)
    axc.set_xticks([40, 50, 60, 70, 80])
    axc.set_ylim(-0.55, 5.55)
    axc.set_yticks(range(6), [row[0] for row in transfer_specs[::-1]])
    axc.set_xlabel("Target-task BA (%)")
    axc.set_title("C · Strict host-log transfer", loc="left", fontweight="bold", pad=6)
    style_axis(axc)
    axc.spines["left"].set_visible(False)

    # D: external annotated action sequences, plotted separately from host logs.
    axd = figure.add_subplot(grid[1, 1])
    macro_rows = {
        (row["protocol"], row["arm"]): row
        for row in traceml["summaries"] if row["competition"] == "macro"
    }
    competition_rows: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in traceml["summaries"]:
        if row["competition"] != "macro":
            competition_rows[(row["protocol"], row["arm"])].append(row)
    trace_specs = [
        ("Full · length", "full trajectory", "length"),
        ("Full · B comp.", "full trajectory", "B_composition"),
        ("Full · B", "full trajectory", "B"),
        ("Full · B comp.+S", "full trajectory", "B_composition+S"),
        ("Full · B/S", "full trajectory", "B/S"),
        ("4-step · length", "fixed 4-version prefix", "length"),
        ("4-step · B comp.", "fixed 4-version prefix", "B_composition"),
        ("4-step · B", "fixed 4-version prefix", "B"),
        ("4-step · B comp.+S", "fixed 4-version prefix", "B_composition+S"),
        ("4-step · B/S", "fixed 4-version prefix", "B/S"),
    ]
    jitter = np.linspace(-0.095, 0.095, 7)
    trace_macro: dict[str, dict[str, float]] = defaultdict(dict)
    for y, (label, protocol, arm) in zip(range(len(trace_specs) - 1, -1, -1), trace_specs):
        rows_for_arm = competition_rows[(protocol, arm)]
        if len(rows_for_arm) != 7:
            raise ValueError(f"Expected seven competition rows for {protocol}/{arm}")
        color, marker = COLORS[arm], MARKERS[arm]
        values = np.asarray([100 * row["balanced_accuracy"] for row in rows_for_arm])
        mean = 100 * macro_rows[(protocol, arm)]["balanced_accuracy"]
        axd.hlines(y, float(values.min()), float(values.max()), color=color, lw=0.75, alpha=0.6, zorder=1)
        axd.scatter(values, y + jitter, s=7, marker="o", color=color, alpha=0.48,
                    linewidth=0, zorder=2)
        if marker == "x":
            axd.scatter([mean], [y], s=25, marker=marker, color=color,
                        linewidth=0.8, zorder=4)
        else:
            axd.scatter([mean], [y], s=25, marker=marker, color=color, edgecolor="white",
                        linewidth=0.4, zorder=4)
        axd.text(max(float(values.max()), mean) + 0.65, y, f"{mean:.1f}",
                 ha="left", va="center", fontsize=5.0, color=color)
        trace_macro[protocol][arm] = mean
    axd.axhline(4.5, color=GRID, lw=0.75)
    axd.set_xlim(40, 105)
    axd.set_xticks([40, 60, 80, 100])
    axd.set_ylim(-0.55, len(trace_specs) - 0.45)
    axd.set_yticks(range(len(trace_specs)), [row[0] for row in trace_specs[::-1]])
    axd.set_xlabel("Competition-macro BA (%)")
    axd.set_title("D · TraceML annotated action traces", loc="left", fontweight="bold", pad=6)
    style_axis(axd)
    axd.spines["left"].set_visible(False)

    # E: paired ARC3 action sequences, separate from host telemetry. This
    # displays the full B definition (composition + activity volume) and the
    # order block as a clean ablation under two held-out-group protocols.
    subgrid = grid[2, :].subgridspec(1, 2, wspace=0.38)
    arc_specs = [
        ("B/S", "B/S"),
        ("B", "B"),
        ("B composition + S", "B_composition+S"),
        ("B composition", "B_composition"),
        ("S", "S"),
        ("Length only", "length"),
    ]
    arc_rows = [
        ("Game-held-out", "leave_one_game_out"),
        ("Joint game + source-group holdout", "joint_game_source_holdout"),
    ]
    arc_axes = [figure.add_subplot(subgrid[0, 0]), figure.add_subplot(subgrid[0, 1])]
    arc3_values: dict[str, dict[str, dict[str, float]]] = {}
    for ax_e, (split_label, split_key) in zip(arc_axes, arc_rows):
        arms = arc3["metrics"]["all_outcomes"][split_key]
        ys = np.arange(len(arc_specs))[::-1]
        for y, (arm_label, arm) in zip(ys, arc_specs):
            metric = arms[arm]
            value = 100 * metric["task_macro_BA"]
            low, high = [100 * v for v in metric["task_macro_BA_95pct_task_bootstrap"]]
            color = {
                "B/S": TEAL,
                "B": BLUE,
                "B_composition+S": "#7669ad",
                "B_composition": "#8db6cf",
                "S": ORANGE,
                "length": GRAY,
            }[arm]
            marker = {"length": "x", "S": "^", "B/S": "D", "B_composition+S": "o", "B_composition": "s", "B": "s"}[arm]
            ax_e.errorbar(
                value, y, xerr=[[value - low], [high - value]], fmt=marker,
                color=color, mfc=color, mec="white", mew=0.35,
                ms=3.7, capsize=1.4, lw=0.8, zorder=3,
            )
            ax_e.text(high + 0.55, y, f"{value:.1f}", ha="left", va="center",
                      fontsize=4.7, color=color)
            arc3_values.setdefault(split_key, {})[arm] = {
                "task_macro_BA": metric["task_macro_BA"],
                "task_ci95": metric["task_macro_BA_95pct_task_bootstrap"],
            }
        ax_e.axvline(50, color=MUTED, lw=0.65, ls=(0, (3, 2)), zorder=0)
        ax_e.set_xlim(46, 91)
        ax_e.set_xticks([50, 60, 70, 80, 90])
        ax_e.set_ylim(-0.55, len(arc_specs) - 0.45)
        ax_e.set_yticks(ys, [row[0] for row in arc_specs])
        ax_e.set_xlabel("Task-macro BA (%)")
        ax_e.set_title(split_label, loc="left", fontweight="bold", pad=4, fontsize=6.8)
        style_axis(ax_e)
        ax_e.spines["left"].set_visible(False)
        ax_e.tick_params(axis="y", labelsize=5.1, pad=2)
    arc_axes[0].set_title("E · Leave-one-game-out", loc="left", fontweight="bold", pad=4, fontsize=6.8)
    arc_axes[1].set_title("F · Joint game + source-group holdout", loc="left", fontweight="bold", pad=4, fontsize=6.8)

    host_legend = [
        Line2D([0], [0], marker=marker, color="white", markerfacecolor=color,
               markeredgecolor=color, markersize=3.8, label=label)
        for label, _, color, marker in pair_arms
    ]
    figure.legend(handles=host_legend, loc="lower center", bbox_to_anchor=(0.50, 0.084),
                  ncol=2, frameon=False, fontsize=5.6, handletextpad=0.3,
                  columnspacing=1.0)
    figure.text(
        0.985, 0.018,
        "TraceML/ARC3 use action annotations; CollabSkill uses message roles. None measures host-process telemetry.",
        ha="right", va="bottom", fontsize=5.0, color=MUTED,
    )

    base = FIG_DIR / "ha-recognition-method-evidence-v9"
    for ext in ("pdf", "svg", "png"):
        figure.savefig(base.with_suffix(f".{ext}"), dpi=300 if ext == "png" else None)
    plt.close(figure)

    provenance = {
        "inputs_sha256": {
            "pooled_results": digest(RESULTS),
            "traceml_metrics": digest(TRACEML),
            "arc3_metrics": digest(ARC3),
            "collabskill_metrics": digest(COLLABSKILL),
            "universal_fingerprint_metrics": digest(UNIVERSAL),
        },
        "panels": {
            "A_nested_host_fingerprint_ablation": host_ablation_values,
            "B_collabskill_message_streams": {
                "split_arms": collabskill_values,
                "paired_task_differences": {
                    split: {
                        contrast: {
                            "tasks": metric["tasks"],
                            "mean_task_macro_BA_difference": metric["mean_task_macro_BA_difference"],
                            "task_bootstrap_95": metric["task_bootstrap_95"],
                        }
                        for contrast, metric in values["paired_task_differences"].items()
                    }
                    for split, values in collabskill["splits"].items()
                },
                "eligible_sessions": collabskill["cohort"]["eligible_paired_sessions"],
                "tasks": collabskill["cohort"]["eligible_tasks"],
                "participants": collabskill["cohort"]["eligible_participants"],
                "agent_configurations": collabskill["cohort"]["eligible_agent_configurations"],
            },
            "C_strict_transfer": {
                "task_macro_BA": transfer_values,
            },
            "D_traceml": {
                protocol: {
                    arm: macro_rows[(protocol, arm)]["balanced_accuracy"]
                    for arm in ("length", "B_composition", "B", "B_composition+S", "B/S")
                }
                for protocol in ("full trajectory", "fixed 4-version prefix")
            },
            "E_arc3": {
                split: values for split, values in arc3_values.items()
            },
        },
        "interpretation": (
            "The integrated B/S fingerprint outperforms its action-name-hidden ablation on held-out tasks and CTH benchmark families; "
            "AIT participant/model-family holdout also improves, although tasks overlap. Strict host-log transfer remains limited. "
            "The CollabSkill result is an "
            "exploratory role-blind message-stream test, not host-telemetry transfer. TraceML supports order-aware action-sequence transfer on full trajectories, "
            "but the gain is not retained on the fixed four-transition prefix. ARC3 provides a separate paired-game "
            "action-sequence test: full B/S adds 2.7 points over B in leave-one-game-out and 2.6 points in "
            "joint game/source-group holdout; the paired interval for the latter includes zero. The joint split "
            "prevents task and source-group overlap but retains the Human UI versus Agent replay difference."
        ),
    }
    OUT.write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n")
    print(base)
    print(json.dumps(provenance["panels"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
