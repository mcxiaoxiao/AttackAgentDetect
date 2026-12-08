#!/usr/bin/env python3
"""Competition-held-out external check on TraceML action trajectories.

This is a cross-modal diagnostic, not a host-process B/S/T replication. See
protocol.md for the estimand and limitations.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[4]
DATA = ROOT / "research/data/external/traceml-2026/action-paired.parquet"
OUT = ROOT / "research/results/human_agent_bst_v3/traceml_external"
PAPER_FIGURES = ROOT / "research/paper/figures"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20261123
PREFIX = 4
THRESHOLD = 0.5

# Fixed coarse action vocabulary released with TraceML. It is not learned from
# the held-out competition folds and contains no source/model identifiers.
TAGS = (
    "augmentation",
    "data",
    "ensemble",
    "features",
    "housekeeping",
    "inference",
    "infra",
    "model",
    "training",
    "validation",
)
TAG_INDEX = {tag: i for i, tag in enumerate(TAGS)}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_records() -> tuple[list[dict], dict]:
    frame = pd.read_parquet(DATA)
    frame = frame.loc[frame["edge_kind"].eq("version")].copy()
    records: list[dict] = []
    discarded_missing = []
    for key, group in frame.groupby("key_id", sort=True):
        group = group.sort_values(["v_new", "v_old"], kind="stable")
        role = group["is_agent"].drop_duplicates().tolist()
        comp = group["comp"].drop_duplicates().tolist()
        source_group = group["group"].drop_duplicates().tolist()
        if len(role) != 1 or len(comp) != 1:
            raise ValueError(f"trajectory has inconsistent labels/competition: {key}")
        if group["coarse_actions"].isna().any():
            discarded_missing.append({"key_id": str(key), "comp": str(comp[0]), "role": int(role[0])})
            continue
        version_tags = []
        for raw in group["coarse_actions"]:
            tags = json.loads(raw)
            if not isinstance(tags, list) or any(not isinstance(x, str) for x in tags):
                raise ValueError(f"invalid coarse_actions in trajectory {key}")
            unknown = set(tags) - set(TAGS)
            if unknown:
                raise ValueError(f"unmapped coarse action tags: {sorted(unknown)}")
            version_tags.append(tuple(sorted(set(tags))))
        records.append(
            {
                "key_id": str(key),
                "comp": str(comp[0]),
                "y": int(role[0]),
                # Used only to define the scaffold holdout; never a predictor.
                "agent_scaffold": str(source_group[0]) if int(role[0]) == 1 else None,
                "version_tags": version_tags,
                "n_versions": len(group),
            }
        )
    if not records:
        raise ValueError("no usable trajectories")
    support = Counter((r["comp"], r["y"]) for r in records)
    for comp in sorted({r["comp"] for r in records}):
        if any(support[(comp, role)] == 0 for role in (0, 1)):
            raise ValueError(f"competition is not two-class after annotation audit: {comp}")
    audit = {
        "raw_version_rows": int(len(frame)),
        "raw_trajectories": int(frame["key_id"].nunique()),
        "excluded_trajectories_with_any_missing_coarse_annotation": len(discarded_missing),
        "excluded_missing_annotation_by_role": dict(Counter(str(x["role"]) for x in discarded_missing)),
        "eligible_trajectories": len(records),
        "eligible_by_role": {str(y): sum(r["y"] == y for r in records) for y in (0, 1)},
        "agent_scaffold_counts": dict(Counter(r["agent_scaffold"] for r in records if r["y"] == 1)),
        "competitions": sorted({r["comp"] for r in records}),
        "support_by_competition_and_role": {
            comp: {"human": support[(comp, 0)], "agent": support[(comp, 1)]}
            for comp in sorted({r["comp"] for r in records})
        },
        "eligible_prefix4_by_competition_and_role": {
            comp: {
                "human": sum(r["comp"] == comp and r["y"] == 0 and r["n_versions"] >= PREFIX for r in records),
                "agent": sum(r["comp"] == comp and r["y"] == 1 and r["n_versions"] >= PREFIX for r in records),
            }
            for comp in sorted({r["comp"] for r in records})
        },
        "fixed_coarse_action_vocabulary": list(TAGS),
    }
    return records, audit


def feature_vector(record: dict, arm: str, prefix: int | None = None) -> np.ndarray:
    rows = record["version_tags"][:prefix] if prefix is not None else record["version_tags"]
    n_tags = len(TAGS)
    if arm == "length":
        return np.asarray([math.log1p(len(rows))], dtype=float)

    counts = np.zeros(n_tags, dtype=float)
    present = np.zeros(n_tags, dtype=float)
    nonempty_rows = []
    for tags in rows:
        if not tags:
            continue
        ids = [TAG_INDEX[x] for x in tags]
        counts[ids] += 1.0 / len(ids)
        present[ids] = 1.0
        nonempty_rows.append((len(nonempty_rows), set(ids)))
    if counts.sum() > 0:
        counts /= counts.sum()
    b_composition = np.r_[present, counts]
    if arm == "B_composition":
        return b_composition
    b = np.r_[b_composition, math.log1p(len(rows))]
    if arm == "B":
        return b

    transition = np.zeros((n_tags, n_tags), dtype=float)
    overlaps = []
    half = len(rows) // 2
    early = np.zeros(n_tags, dtype=float)
    late = np.zeros(n_tags, dtype=float)
    for i, tags in enumerate(rows):
        if not tags:
            continue
        ids = [TAG_INDEX[x] for x in tags]
        target = early if i < max(1, half) else late
        target[ids] += 1.0 / len(ids)
    if early.sum() > 0:
        early /= early.sum()
    if late.sum() > 0:
        late /= late.sum()
    # Only use action labels from adjacent, consecutively indexed versions.
    # Missing annotations are not converted into a feature or a transition.
    for i in range(1, len(rows)):
        prev, curr = rows[i - 1], rows[i]
        if not prev or not curr:
            continue
        p = [TAG_INDEX[x] for x in prev]
        c = [TAG_INDEX[x] for x in curr]
        transition[np.ix_(p, c)] += 1.0 / (len(p) * len(c))
        overlaps.append(len(set(p) & set(c)) / max(1, len(set(p) | set(c))))
    if transition.sum() > 0:
        transition /= transition.sum()
    dynamics = np.r_[transition.ravel(), late - early]
    dynamics = np.r_[dynamics, np.mean(overlaps) if overlaps else 0.0,
                     np.std(overlaps) if overlaps else 0.0]
    if arm == "S":
        return dynamics
    if arm == "B_composition+S":
        return np.r_[b_composition, dynamics]
    if arm == "B/S":
        return np.r_[b, dynamics]
    raise ValueError(f"unknown arm {arm}")


ARMS = ("length", "B_composition", "B", "S", "B_composition+S", "B/S")


def evaluate(records: list[dict], prefix: int | None, protocol: str) -> tuple[list[dict], list[dict]]:
    eligible = [r for r in records if prefix is None or r["n_versions"] >= prefix]
    competitions = sorted({r["comp"] for r in eligible})
    predictions = []
    summaries = []
    for arm in ARMS:
        x = np.asarray([feature_vector(r, arm, prefix) for r in eligible], dtype=float)
        y = np.asarray([r["y"] for r in eligible], dtype=int)
        groups = np.asarray([r["comp"] for r in eligible], dtype=object)
        pred = np.full(len(eligible), -1, dtype=int)
        score = np.full(len(eligible), np.nan, dtype=float)
        for comp in competitions:
            test = groups == comp
            train = ~test
            if len(set(y[train])) != 2 or len(set(y[test])) != 2:
                raise ValueError(f"LOCO fold missing a class for {comp}/{protocol}")
            model = make_pipeline(
                SimpleImputer(strategy="median", keep_empty_features=True),
                StandardScaler(),
                LogisticRegression(C=1.0, solver="liblinear", class_weight="balanced", max_iter=2000, random_state=SEED),
            )
            model.fit(x[train], y[train])
            score[test] = model.predict_proba(x[test])[:, 1]
            pred[test] = (score[test] >= THRESHOLD).astype(int)
            yt = y[test]
            yp = pred[test]
            comp_row = {
                "protocol": protocol,
                "arm": arm,
                "competition": comp,
                "n": int(test.sum()),
                "human": int((yt == 0).sum()),
                "agent": int((yt == 1).sum()),
                "balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
                "auroc": float(roc_auc_score(yt, score[test])),
                "human_fpr": float(np.mean(yp[yt == 0] == 1)),
                "agent_fnr": float(np.mean(yp[yt == 1] == 0)),
            }
            summaries.append(comp_row)
        for i, r in enumerate(eligible):
            predictions.append(
                {
                    "protocol": protocol,
                    "arm": arm,
                    "key_id": r["key_id"],
                    "competition": r["comp"],
                    "label_agent": r["y"],
                    "score_agent": float(score[i]),
                    "prediction_agent": int(pred[i]),
                    "n_versions_used": min(r["n_versions"], prefix) if prefix is not None else r["n_versions"],
                    "threshold": THRESHOLD,
                }
            )
        arm_rows = [r for r in summaries if r["protocol"] == protocol and r["arm"] == arm]
        summaries.append(
            {
                "protocol": protocol,
                "arm": arm,
                "competition": "macro",
                "n": int(len(eligible)),
                "human": int(sum(r["y"] == 0 for r in eligible)),
                "agent": int(sum(r["y"] == 1 for r in eligible)),
                "balanced_accuracy": float(np.mean([r["balanced_accuracy"] for r in arm_rows])),
                "balanced_accuracy_min_comp": float(np.min([r["balanced_accuracy"] for r in arm_rows])),
                "balanced_accuracy_max_comp": float(np.max([r["balanced_accuracy"] for r in arm_rows])),
                "auroc": float(np.mean([r["auroc"] for r in arm_rows])),
                "human_fpr": float(np.mean([r["human_fpr"] for r in arm_rows])),
                "agent_fnr": float(np.mean([r["agent_fnr"] for r in arm_rows])),
                "threshold": THRESHOLD,
                "n_competitions": len(competitions),
            }
        )
    return predictions, summaries


def evaluate_scaffold_holdout(records: list[dict]) -> list[dict]:
    """Hold out each Agent scaffold; hold out a deterministic Human subset.

    This is conditional on the known competitions: Human trajectories from
    every competition are split by a stable key hash, not by participant ID
    (participant IDs are unavailable in this release).
    """
    results = []
    families = sorted({r["agent_scaffold"] for r in records if r["y"] == 1})
    for heldout in families:
        heldout_agents = [r for r in records if r["y"] == 1 and r["agent_scaffold"] == heldout]
        active_comps = sorted({r["comp"] for r in heldout_agents})
        def human_test(r: dict) -> bool:
            if r["y"] != 0 or r["comp"] not in active_comps:
                return False
            digest = hashlib.sha256(r["key_id"].encode("utf-8")).hexdigest()
            return int(digest[:8], 16) % 5 == 0
        test_records = heldout_agents + [r for r in records if human_test(r)]
        test_keys = {r["key_id"] for r in test_records}
        train_records = [r for r in records if r["key_id"] not in test_keys]
        if not test_records or not train_records or len({r["y"] for r in train_records}) != 2:
            raise ValueError(f"invalid scaffold holdout for {heldout}")
        y_test = np.asarray([r["y"] for r in test_records], dtype=int)
        for arm in ARMS:
            x_train = np.asarray([feature_vector(r, arm) for r in train_records], dtype=float)
            y_train = np.asarray([r["y"] for r in train_records], dtype=int)
            x_test = np.asarray([feature_vector(r, arm) for r in test_records], dtype=float)
            model = make_pipeline(
                SimpleImputer(strategy="median", keep_empty_features=True),
                StandardScaler(),
                LogisticRegression(C=1.0, solver="liblinear", class_weight="balanced", max_iter=2000, random_state=SEED),
            )
            model.fit(x_train, y_train)
            y_pred = (model.predict_proba(x_test)[:, 1] >= THRESHOLD).astype(int)
            h_fpr = []
            a_fnr = []
            by_comp = {}
            for comp in active_comps:
                h_idx = np.asarray([r["y"] == 0 and r["comp"] == comp for r in test_records])
                a_idx = np.asarray([r["y"] == 1 and r["comp"] == comp for r in test_records])
                if h_idx.sum() == 0 or a_idx.sum() == 0:
                    continue
                fpr = float(np.mean(y_pred[h_idx] == 1))
                fnr = float(np.mean(y_pred[a_idx] == 0))
                h_fpr.append(fpr)
                a_fnr.append(fnr)
                by_comp[comp] = {"human_test": int(h_idx.sum()), "agent_test": int(a_idx.sum()), "human_fpr": fpr, "agent_fnr": fnr}
            if not h_fpr or not a_fnr:
                raise ValueError(f"scaffold test lacks paired class support for {heldout}/{arm}")
            macro_fpr = float(np.mean(h_fpr))
            macro_fnr = float(np.mean(a_fnr))
            results.append({
                "heldout_agent_scaffold": heldout,
                "arm": arm,
                "condition": "known competitions; Human test records split by stable key hash",
                "n_train_human": int(sum(r["y"] == 0 for r in train_records)),
                "n_train_agent": int(sum(r["y"] == 1 for r in train_records)),
                "n_test_human": int(sum(r["y"] == 0 for r in test_records)),
                "n_test_agent": int(sum(r["y"] == 1 for r in test_records)),
                "active_competitions": active_comps,
                "human_fpr_comp_macro": macro_fpr,
                "agent_fnr_comp_macro": macro_fnr,
                "balanced_accuracy_comp_macro": 1.0 - 0.5 * (macro_fpr + macro_fnr),
                "per_competition": by_comp,
                "threshold": THRESHOLD,
            })
    return results


def main() -> None:
    records, audit = load_records()
    pred_full, sum_full = evaluate(records, None, "full trajectory")
    pred_prefix, sum_prefix = evaluate(records, PREFIX, f"fixed {PREFIX}-version prefix")
    scaffold_holdout = evaluate_scaffold_holdout(records)
    all_summaries = sum_full + sum_prefix
    all_predictions = pred_full + pred_prefix
    pd.DataFrame(all_summaries).to_csv(OUT / "competition_metrics.csv", index=False)
    pd.DataFrame(all_predictions).to_csv(OUT / "oof_predictions.csv", index=False)
    result = {
        "experiment": "TraceML cross-modal action-sequence external diagnostic",
        "status": "exploratory; TraceML metadata and task composition were inspected before model evaluation",
        "unit": "key_id trajectory; competition-held-out outer folds",
        "label": "released is_agent record-source label",
        "decision_threshold": THRESHOLD,
        "classifier": "standardized logistic regression, C=1, class_weight=balanced; fixed without tuning",
        "protocols": ["full trajectory", f"fixed {PREFIX}-version prefix"],
        "feature_arms": list(ARMS),
        "timing": "omitted; ctime is unavailable for Agent trajectories in this release",
        "b_s_semantics": "B is fixed-vocabulary coarse action presence/frequency; S is adjacent-version action transitions and early/late shift; these are dataset annotations, not host process events",
        "data": {
            "path": str(DATA.relative_to(ROOT)),
            "sha256": sha256(DATA),
            "source": "https://huggingface.co/datasets/jerryyan/TraceML",
            "revision": "76f52023eb3778c7ee393eadd154a6f4de4b0fce",
            "license": "CC-BY-4.0 (dataset card)",
        },
        "code_sha256": sha256(Path(__file__).resolve()),
        "protocol_sha256": sha256(Path(__file__).with_name("protocol.md")),
        "paper_sha256": sha256(ROOT / "research/paper/human-agent-fingerprint-main.tex"),
        "audit": audit,
        "summaries": all_summaries,
        "scaffold_holdout_sensitivity": scaffold_holdout,
        "output_hashes": {},
    }
    (OUT / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    write_report(result)
    build_figure(result)
    result["output_hashes"] = {
        name: sha256(OUT / name)
        for name in ("competition_metrics.csv", "oof_predictions.csv", "figure.pdf", "figure.svg")
    }
    result["output_hashes"]["paper/traceml-cross-competition-ha-v1.pdf"] = sha256(PAPER_FIGURES / "traceml-cross-competition-ha-v1.pdf")
    (OUT / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    write_report(result)
    print(OUT)
    for protocol in result["protocols"]:
        print("\n" + protocol)
        for arm in ARMS:
            r = next(x for x in all_summaries if x["protocol"] == protocol and x["arm"] == arm and x["competition"] == "macro")
            print(f"{arm:14s} BA={r['balanced_accuracy']:.3f} [{r['balanced_accuracy_min_comp']:.3f},{r['balanced_accuracy_max_comp']:.3f}] AUROC={r['auroc']:.3f} FPR={r['human_fpr']:.3f} FNR={r['agent_fnr']:.3f} n={r['n']} H/A={r['human']}/{r['agent']}")


def write_report(result: dict) -> None:
    audit = result["audit"]
    lines = [
        "# TraceML external H/A check",
        "",
        "**Status:** exploratory, post hoc, and cross-modal. This is not a host-process B/S/T replication or independent confirmation: the public dataset and its seven paired competitions were inspected before evaluation.",
        "",
        "## Data and protocol",
        "",
        f"The paired action release contains {audit['raw_trajectories']} trajectories before annotation filtering. We excluded {audit['excluded_trajectories_with_any_missing_coarse_annotation']} trajectories with at least one missing coarse action annotation ({audit['excluded_missing_annotation_by_role']}); the eligible set has {audit['eligible_trajectories']} trajectories ({audit['eligible_by_role'].get('0', 0)} Human, {audit['eligible_by_role'].get('1', 0)} Agent) across {len(audit['competitions'])} competitions.",
        "",
        "The prediction unit is a trajectory (`key_id`). The outer split leaves one entire competition out at a time. Every competition contains both labels after the annotation audit. A fixed logistic regression (C=1, class-balanced, 0.5 cutoff) is fit on the other competitions; no target labels tune the model or threshold. We report the mean of the seven competition-level balanced accuracies and the full per-competition range. The split count is only seven, so this is a descriptive transfer check.",
        "",
        "B combines presence and normalized frequency of the ten released coarse action tags with log version count (activity volume); B_composition ablates volume. S uses adjacent-version tag transitions and first/second-half action-profile shift. B/S is the full integrated fingerprint; B_composition+S is its volume-ablated control. A length-only arm is the shortcut control. Source, scaffold, competition, track, group, model, IDs, prose summaries, goals, and outcome/score fields are not predictors. TraceML has no Agent-side timestamps, so T is unavailable and excluded.",
        "",
        f"The fixed-prefix sensitivity uses the first {PREFIX} version transitions and includes only trajectories with at least that many versions. It asks whether performance remains when trajectories contribute equal numbers of version steps. Prefix coverage by competition and role: `{json.dumps(audit['eligible_prefix4_by_competition_and_role'], ensure_ascii=False)}`.",
        "",
        "The coarse action tags are released annotations of code changes, not raw host-process events. Human traces have timestamps while Agent traces do not, and full-trajectory lengths differ substantially. The external result therefore tests whether a B/S-like action representation transfers across competitions in this different modality; it cannot establish host-level actor attribution.",
        "",
        "## Results",
        "",
        "| Range | Arm | Competition-macro BA (min–max) | Competition-macro AUROC | Macro Human FPR | Macro Agent FNR | Trajectories H/A |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for protocol in result["protocols"]:
        for arm in ARMS:
            row = next(x for x in result["summaries"] if x["protocol"] == protocol and x["arm"] == arm and x["competition"] == "macro")
            lines.append(
                f"| {protocol} | {arm} | {100*row['balanced_accuracy']:.1f}% ({100*row['balanced_accuracy_min_comp']:.1f}–{100*row['balanced_accuracy_max_comp']:.1f}) | {row['auroc']:.3f} | {100*row['human_fpr']:.1f}% | {100*row['agent_fnr']:.1f}% | {row['human']}/{row['agent']} |"
            )
    lines += [
        "",
        "On full trajectories, integrated B/S reaches 96.5% competition-macro BA, compared with 91.9% for B and 95.8% for volume-ablated B_composition+S. Under the fixed four-transition prefix, B/S reaches 77.3%, below B at 81.1%; the sequence gain is therefore not invariant to the available trace length.",
        "",
        "## Agent-scaffold holdout sensitivity",
        "",
        "To separate task transfer from transfer to an unseen Agent implementation, each scaffold is held out in turn. The classifier is trained on Human records (with a deterministic 20% per-competition key-hash holdout) and the other Agent scaffold; test Agent records all come from the held-out scaffold. Human test records are drawn from the same competitions as the held-out Agent records. This condition reuses competitions and is not a participant holdout; no Human participant IDs are supplied.",
        "",
        "| Held-out Agent scaffold | Arm | Test H/A | Competition-macro BA | Human FPR | Agent FNR |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in result["scaffold_holdout_sensitivity"]:
        lines.append(
            f"| {row['heldout_agent_scaffold']} | {row['arm']} | {row['n_test_human']}/{row['n_test_agent']} | {100*row['balanced_accuracy_comp_macro']:.1f}% | {100*row['human_fpr_comp_macro']:.1f}% | {100*row['agent_fnr_comp_macro']:.1f}% |"
        )
    lines += [
        "",
        "The Codex holdout has only 11 Agent trajectories; the MLEvolve holdout has 189. These results are highly asymmetric in support and conditional on the benchmark tasks. They are a stress test of scaffold transfer, not a general model-family estimate.",
    ]
    lines += [
        "",
        "Per-competition results are in `competition_metrics.csv`; the out-of-fold scores are in `oof_predictions.csv`. The figure shows individual competition scores so that low-support folds remain visible.",
        "",
        "## Reproduction",
        "",
        "From the repository root:",
        "",
        "```sh",
        "HTTPS_PROXY=http://127.0.0.1:7890 HTTP_PROXY=http://127.0.0.1:7890 \\",
        "  uv run --python 3.13 --with numpy==2.2.6 --with pandas==2.2.3 \\",
        "  --with pyarrow==22.0.0 --with scikit-learn==1.7.2 \\",
        "  --with matplotlib==3.10.8 --no-project python \\",
        "  research/experiments/human_agent_bst_v3/traceml_external/run.py",
        "```",
        "",
        "Dataset provenance, revision, hashes, and intended interpretation are documented in `research/experiments/human_agent_bst_v3/traceml_external/protocol.md`.",
    ]
    (OUT / "report.md").write_text("\n".join(lines) + "\n")


def build_figure(result: dict) -> None:
    import matplotlib.pyplot as plt

    protocols = result["protocols"]
    arms = list(ARMS)
    colors = {"length": "#7c8792", "B_composition": "#8db6cf", "B": "#3e8c87", "S": "#6a8fb5", "B_composition+S": "#c27848", "B/S": "#283d4a"}
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.25), sharey=True)
    for ax, protocol in zip(axes, protocols):
        subset = [r for r in result["summaries"] if r["protocol"] == protocol and r["competition"] != "macro"]
        macro = {r["arm"]: r for r in result["summaries"] if r["protocol"] == protocol and r["competition"] == "macro"}
        for i, arm in enumerate(arms):
            vals = [r["balanced_accuracy"] for r in subset if r["arm"] == arm]
            ax.scatter([i] * len(vals), vals, s=20, color=colors[arm], alpha=.72, edgecolors="white", linewidths=.4, zorder=3)
            ax.plot([i-.15, i+.15], [macro[arm]["balanced_accuracy"]]*2, color=colors[arm], lw=2.2, zorder=4)
        ax.axhline(.5, color="#8b9298", lw=.8, ls=(0, (3, 3)), zorder=0)
        ax.set_title(protocol, fontsize=10, pad=8)
        arm_labels = {
            "length": "Length",
            "B_composition": "B mix",
            "B": "B",
            "S": "S",
            "B_composition+S": "B mix/S",
            "B/S": "B/S",
        }
        ax.set_xticks(range(len(arms)), [arm_labels[a] for a in arms], rotation=20, ha="right")
        ax.set_ylim(.25, 1.02)
        ax.grid(axis="y", color="#dfe4e7", linewidth=.65)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Balanced accuracy per held-out competition")
    fig.suptitle("TraceML cross-competition H/A classification", x=.5, y=1.02, fontsize=11, weight="bold")
    fig.text(.5, -.02, "Dots = held-out competition; short bars = 7-competition macro mean. Fixed logistic regression; threshold 0.5.", ha="center", fontsize=8, color="#4f5b63")
    fig.tight_layout(rect=(0, .06, 1, .96), w_pad=1.1)
    for directory in (OUT, PAPER_FIGURES):
        directory.mkdir(parents=True, exist_ok=True)
        prefix = "figure" if directory == OUT else "traceml-cross-competition-ha-v1"
        fig.savefig(directory / f"{prefix}.pdf", bbox_inches="tight")
        fig.savefig(directory / f"{prefix}.svg", bbox_inches="tight")
        fig.savefig(directory / f"{prefix}.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
