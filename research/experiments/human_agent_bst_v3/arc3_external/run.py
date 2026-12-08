#!/usr/bin/env python3
"""Run the frozen, post-hoc ARC3 Human/Agent action-sequence evaluation."""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import hashlib
import json
import os
import random
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


REPO = Path(__file__).resolve().parents[4]
PROTOCOL = Path(__file__).with_name("PROTOCOL.md")
RESULTS = REPO / "research/results/human_agent_bst_v3/arc3_external"
DATASET = "hellohawaii/ARC3-human-think-aloud"
REVISION = "39166af"
BASE_URL = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/"
SLOTS = 8
ARMS = ("length", "B_composition", "B", "S", "B_composition+S", "B/S")
LABELS = {"human": 0, "agent": 1}


def sha256_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch_bytes(url: str, timeout: int = 60, attempts: int = 4) -> bytes:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "human-agent-bst-v3/arc3-external"},
    )
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
            time.sleep(min(2**attempt, 8))
    raise RuntimeError(f"Failed to fetch {url}: {last_error}")


def fetch_to_path(url: str, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size:
        return sha256_file(path)
    blob = fetch_bytes(url)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_bytes(blob)
    tmp.replace(path)
    return sha256_bytes(blob)


def load_index(cache_dir: Path) -> tuple[list[dict[str, Any]], str]:
    path = cache_dir / "index.json"
    digest = fetch_to_path(BASE_URL + "index.json", path)
    index = json.loads(path.read_text(encoding="utf-8"))
    rows = index.get("records")
    if not isinstance(rows, list):
        raise ValueError("Pinned dataset index has no `records` list")
    return rows, digest


def download_action_files(
    records: list[dict[str, Any]], cache_dir: Path, workers: int
) -> dict[str, str]:
    action_paths = sorted({f"{r['path']}/actions.json" for r in records})
    hashes: dict[str, str] = {}
    with futures.ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {
            pool.submit(
                fetch_to_path,
                BASE_URL + rel,
                cache_dir / rel,
            ): rel
            for rel in action_paths
        }
        for completed in futures.as_completed(jobs):
            rel = jobs[completed]
            hashes[rel] = completed.result()
    return hashes


def get_actions(record: dict[str, Any], cache_dir: Path) -> tuple[list[int], int]:
    raw = json.loads(
        (cache_dir / record["path"] / "actions.json").read_text(encoding="utf-8")
    )
    if record["kind"] == "human":
        events = raw.get("actions")
    else:
        events = raw.get("trajectory", {}).get("actions")
    if not isinstance(events, list):
        raise ValueError("actions.json has no expected action list")
    tokens: list[int] = []
    malformed = 0
    for event in events:
        if (
            not isinstance(event, list)
            or not event
            or isinstance(event[0], bool)
            or not isinstance(event[0], int)
            or event[0] < 0
            or event[0] >= SLOTS
        ):
            malformed += 1
            continue
        tokens.append(event[0])
    return tokens, malformed


def feature_vectors(tokens: list[int]) -> dict[str, np.ndarray]:
    counts = np.bincount(tokens, minlength=SLOTS).astype(float)
    total = max(int(counts.sum()), 1)
    freq = counts / total
    presence = (counts > 0).astype(float)
    transitions = np.zeros(SLOTS * SLOTS, dtype=float)
    if len(tokens) > 1:
        edges = np.asarray(tokens[:-1], dtype=int) * SLOTS + np.asarray(tokens[1:], dtype=int)
        transitions = np.bincount(edges, minlength=SLOTS * SLOTS).astype(float)
        transitions /= transitions.sum()
    b_composition = np.concatenate([presence, freq])
    s = transitions
    length = np.asarray([np.log1p(len(tokens))], dtype=float)
    b = np.concatenate([b_composition, length])
    return {
        "length": length,
        "B_composition": b_composition,
        "B": b,
        "S": s,
        "B_composition+S": np.concatenate([b_composition, s]),
        "B/S": np.concatenate([b, s]),
    }


def make_group_folds(records: list[dict[str, Any]], seed: int) -> dict[tuple[str, str], int]:
    folds: dict[tuple[str, str], int] = {}
    # Accepted records carry their source group under the normalized `group`
    # field; retain fallbacks for callers that pass raw index records.
    humans = sorted(
        {
            str(r.get("group", r.get("name")))
            for r in records
            if r["kind"] == "human"
        }
    )
    agents = sorted(
        {
            str(r.get("group", r.get("configuration")))
            for r in records
            if r["kind"] == "agent"
        }
    )
    rng = random.Random(seed)
    rng.shuffle(humans)
    rng.shuffle(agents)
    for i, group in enumerate(humans):
        folds[("human", group)] = i % 5
    for i, group in enumerate(agents):
        folds[("agent", group)] = i % 5
    return folds


def source_group(row: dict[str, Any]) -> tuple[str, str]:
    if "group" in row:
        return (str(row["kind"]), str(row["group"]))
    if row["kind"] == "human":
        return ("human", str(row["name"]))
    return ("agent", str(row["configuration"]))


def weights_equal_by_game_role(frame: pd.DataFrame) -> np.ndarray:
    weights = np.zeros(len(frame), dtype=float)
    games = sorted(frame["game"].unique())
    eligible: list[str] = []
    for game in games:
        y = frame.loc[frame.game == game, "y"]
        if y.nunique() == 2:
            eligible.append(game)
    if not eligible:
        raise ValueError("No training games contain both labels")
    game_weight = 1.0 / len(eligible)
    positions = {idx: pos for pos, idx in enumerate(frame.index)}
    for game in eligible:
        for label in (0, 1):
            idxs = frame.index[(frame.game == game) & (frame.y == label)]
            if len(idxs):
                value = game_weight / 2.0 / len(idxs)
                for idx in idxs:
                    weights[positions[idx]] = value
    return weights


def game_metrics(frame: pd.DataFrame) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for game, part in frame.groupby("game", sort=True):
        if part.y.nunique() != 2:
            continue
        y = part.y.to_numpy(dtype=int)
        pred = part.pred.to_numpy(dtype=int)
        score = part.score.to_numpy(dtype=float)
        rows.append(
            {
                "game": game,
                "n": int(len(part)),
                "human_n": int((y == 0).sum()),
                "agent_n": int((y == 1).sum()),
                "BA": float(balanced_accuracy_score(y, pred)),
                "AUROC": float(roc_auc_score(y, score)),
                "H_FPR": float(((pred == 1) & (y == 0)).sum() / (y == 0).sum()),
                "A_FNR": float(((pred == 0) & (y == 1)).sum() / (y == 1).sum()),
            }
        )
    return {
        "task_macro_BA": float(np.mean([r["BA"] for r in rows])) if rows else None,
        "task_macro_AUROC": float(np.mean([r["AUROC"] for r in rows])) if rows else None,
        "task_macro_H_FPR": float(np.mean([r["H_FPR"] for r in rows])) if rows else None,
        "task_macro_A_FNR": float(np.mean([r["A_FNR"] for r in rows])) if rows else None,
        "evaluable_games": len(rows),
        "per_game": rows,
    }


def bootstrap_ci(values: list[float], seed: int, n_boot: int = 10000) -> list[float] | None:
    if not values:
        return None
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    draws = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    return [float(x) for x in np.quantile(draws, [0.025, 0.975])]


def fit_predict(
    train: pd.DataFrame, test: pd.DataFrame, x_all: dict[str, np.ndarray], arm: str
) -> tuple[np.ndarray, np.ndarray]:
    x_train = x_all[arm][train.row_idx.to_numpy(dtype=int)]
    x_test = x_all[arm][test.row_idx.to_numpy(dtype=int)]
    weights = weights_equal_by_game_role(train)
    scaler = StandardScaler()
    scaler.fit(x_train, sample_weight=weights)
    model = LogisticRegression(
        C=1.0,
        penalty="l2",
        solver="lbfgs",
        max_iter=2000,
        random_state=0,
    )
    model.fit(scaler.transform(x_train), train.y.to_numpy(dtype=int), sample_weight=weights)
    scores = model.predict_proba(scaler.transform(x_test))[:, 1]
    return (scores >= 0.5).astype(int), scores


def run_split(
    data: pd.DataFrame,
    x_all: dict[str, np.ndarray],
    split_name: str,
    seed: int,
    group_folds: dict[tuple[str, str], int],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    fold_predictions: dict[str, list[pd.DataFrame]] = {arm: [] for arm in ARMS}
    fold_summaries: dict[str, list[dict[str, Any]]] = {arm: [] for arm in ARMS}

    if split_name == "leave_one_game_out":
        splits = [(game, data[data.game != game], data[data.game == game]) for game in sorted(data.game.unique())]
    elif split_name == "joint_game_source_holdout":
        # Crossed holdout: each row is tested once in the intersection of its
        # held-out game and its held-out Human participant / Agent configuration
        # fold. Training excludes both the entire game and all groups in that
        # source fold, so neither task nor actor/configuration recurs.
        splits = []
        row_group_folds = np.asarray(
            [group_folds[source_group(row)] for row in data.to_dict(orient="records")],
            dtype=int,
        )
        for game in sorted(data.game.unique()):
            for fold in range(5):
                test_mask = (data.game.to_numpy() == game) & (row_group_folds == fold)
                train_mask = (data.game.to_numpy() != game) & (row_group_folds != fold)
                train, test = data.loc[train_mask], data.loc[test_mask]
                if not test.empty:
                    splits.append((f"{game}/group-{fold}", train, test))
    else:
        splits = []
        for fold in range(5):
            test_mask = data.apply(lambda r: group_folds[source_group(r)] == fold, axis=1)
            train = data.loc[~test_mask]
            test = data.loc[test_mask]
            splits.append((str(fold), train, test))

    for fold_label, train, test in splits:
        if train.y.nunique() != 2 or test.empty:
            continue
        if split_name == "joint_game_source_holdout":
            held_game, held_fold_text = fold_label.rsplit("/group-", 1)
            held_fold = int(held_fold_text)
            train_groups = {source_group(row) for row in train.to_dict(orient="records")}
            test_groups = {source_group(row) for row in test.to_dict(orient="records")}
            if train.game.eq(held_game).any() or test.game.ne(held_game).any():
                raise ValueError(f"Joint split {fold_label} leaked its game across train/test")
            if train_groups & test_groups:
                raise ValueError(f"Joint split {fold_label} leaked a source group across train/test")
            if any(group_folds[group] == held_fold for group in train_groups):
                raise ValueError(f"Joint split {fold_label} trained on its held-out source fold")
            if any(group_folds[group] != held_fold for group in test_groups):
                raise ValueError(f"Joint split {fold_label} tested a group outside the held-out fold")
        for arm in ARMS:
            pred, score = fit_predict(train, test, x_all, arm)
            out = test[["trajectory_id", "game", "kind", "state", "y", "row_idx"]].copy()
            out["fold"] = fold_label
            out["split"] = split_name
            out["arm"] = arm
            out["pred"] = pred
            out["score"] = score
            fold_predictions[arm].append(out)
            metrics = game_metrics(out)
            if split_name == "leave_one_game_out":
                fold_summaries[arm].extend(metrics["per_game"])
            else:
                fold_summaries[arm].append(
                    {
                        "fold": fold_label,
                        "test_records": int(len(test)),
                        "test_human_n": int((test.y == 0).sum()),
                        "test_agent_n": int((test.y == 1).sum()),
                        "train_human_n": int((train.y == 0).sum()),
                        "train_agent_n": int((train.y == 1).sum()),
                        **{k: v for k, v in metrics.items() if k != "per_game"},
                    }
                )

    summaries: dict[str, Any] = {}
    output_rows: list[dict[str, Any]] = []
    for arm in ARMS:
        predictions = pd.concat(fold_predictions[arm], ignore_index=True)
        if predictions.trajectory_id.nunique() != data.trajectory_id.nunique() or len(predictions) != len(data):
            raise ValueError(
                f"{split_name}/{arm} did not produce exactly one OOF prediction per input trajectory"
            )
        task_summary = game_metrics(predictions)
        task_ba = [row["BA"] for row in task_summary["per_game"]]
        task_summary["task_macro_BA_95pct_task_bootstrap"] = bootstrap_ci(
            task_ba, seed + sum(map(ord, arm))
        )
        if split_name == "leave_one_game_out":
            task_summary["fold_summaries"] = fold_summaries[arm]
        else:
            task_summary["fold_summaries"] = fold_summaries[arm]
        summaries[arm] = task_summary
        output_rows.extend(predictions.to_dict(orient="records"))

    # Paired task-bootstrap contrasts use the same outer-fold predictions and
    # expose the incremental value of sequence composition/order beyond the
    # prespecified length-only and B-only controls.
    per_arm = {
        arm: {row["game"]: row["BA"] for row in summaries[arm]["per_game"]}
        for arm in ARMS
    }
    contrast_pairs = {
        "B/S_minus_B": ("B/S", "B"),
        "B/S_minus_B_composition+S": ("B/S", "B_composition+S"),
        "B_minus_length": ("B", "length"),
        "B/S_minus_length": ("B/S", "length"),
    }
    contrasts: dict[str, dict[str, Any]] = {}
    for index, (name, (left, right)) in enumerate(contrast_pairs.items()):
        common_games = sorted(set(per_arm[left]) & set(per_arm[right]))
        differences = [per_arm[left][game] - per_arm[right][game] for game in common_games]
        contrasts[name] = {
            "left_arm": left,
            "right_arm": right,
            "task_macro_difference": float(np.mean(differences)) if differences else None,
            "paired_task_bootstrap_95pct_ci": bootstrap_ci(
                differences, seed + 1000 + index
            ),
            "evaluable_games": len(common_games),
        }
    summaries["paired_task_contrasts"] = contrasts
    return summaries, output_rows


def format_pct(value: float | None) -> str:
    return "NA" if value is None else f"{100*value:.1f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path.home() / ".cache/attackagentdetect/arc3-human-think-aloud-39166af",
    )
    parser.add_argument("--output-dir", type=Path, default=RESULTS)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261124)
    args = parser.parse_args()
    args.cache_dir = args.cache_dir.expanduser().resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    records, index_hash = load_index(args.cache_dir)
    if {r.get("kind") for r in records} != {"human", "agent"}:
        raise ValueError("Unexpected released Human/Agent labels")
    action_hashes = download_action_files(records, args.cache_dir, args.workers)

    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    malformed_total = 0
    action_id_counts: dict[str, Counter[int]] = {"human": Counter(), "agent": Counter()}
    for rec in records:
        if rec.get("kind") not in LABELS:
            continue
        try:
            tokens, malformed = get_actions(rec, args.cache_dir)
        except Exception as exc:
            rejected.append({"trajectory_id": rec.get("id"), "reason": f"parse_error: {exc}"})
            continue
        malformed_total += malformed
        if malformed or len(tokens) < 1:
            rejected.append(
                {
                    "trajectory_id": rec.get("id"),
                    "reason": "malformed_action_or_empty_sequence",
                    "malformed_actions": malformed,
                    "valid_actions": len(tokens),
                }
            )
            continue
        expected = int(rec.get("actions", len(tokens)))
        if expected != len(tokens):
            rejected.append(
                {
                    "trajectory_id": rec.get("id"),
                    "reason": "index_action_count_mismatch",
                    "expected": expected,
                    "parsed": len(tokens),
                }
            )
            continue
        group = rec.get("name") if rec["kind"] == "human" else rec.get("configuration")
        if not group:
            rejected.append({"trajectory_id": rec.get("id"), "reason": "missing_source_group"})
            continue
        feat = feature_vectors(tokens)
        row = {
            "trajectory_id": rec["id"],
            "game": rec["game"],
            "kind": rec["kind"],
            "group": group,
            "state": rec.get("state", "UNKNOWN"),
            "y": LABELS[rec["kind"]],
            "n_actions": len(tokens),
            "tokens": tokens,
            "features": feat,
        }
        accepted.append(row)
        action_id_counts[rec["kind"]].update(tokens)

    if rejected:
        (args.output_dir / "exclusions.json").write_text(
            json.dumps(rejected, indent=2), encoding="utf-8"
        )

    group_folds = make_group_folds(accepted, args.seed)
    fold_rows = [
        {"kind": kind, "group_id": group, "fold": fold}
        for (kind, group), fold in sorted(group_folds.items())
    ]
    pd.DataFrame(fold_rows).to_csv(args.output_dir / "group_folds.csv", index=False)

    x_all: dict[str, np.ndarray] = {
        arm: np.vstack([row["features"][arm] for row in accepted]) for arm in ARMS
    }
    rows = pd.DataFrame(
        [
            {
                "trajectory_id": r["trajectory_id"],
                "game": r["game"],
                "kind": r["kind"],
                "group": r["group"],
                "state": r["state"],
                "y": r["y"],
                "n_actions": r["n_actions"],
                "row_idx": i,
            }
            for i, r in enumerate(accepted)
        ]
    )

    output_summaries: dict[str, Any] = {}
    all_predictions: list[dict[str, Any]] = []
    scenario_settings = {
        "all_outcomes": rows,
        "WIN_only": rows[rows.state == "WIN"].reset_index(drop=True),
    }
    for scenario, subset in scenario_settings.items():
        # Feature row indices refer to `accepted`, so retain a stable pointer after filtering.
        if scenario == "WIN_only":
            subset = subset.copy()
        for split in (
            "leave_one_game_out",
            "source_group_holdout",
            "joint_game_source_holdout",
        ):
            result, predictions = run_split(
                subset,
                x_all,
                split,
                args.seed,
                group_folds,
            )
            output_summaries.setdefault(scenario, {})[split] = result
            for pred in predictions:
                pred["scenario"] = scenario
                all_predictions.append(pred)

    prediction_frame = pd.DataFrame(all_predictions)
    prediction_frame.to_csv(args.output_dir / "oof_predictions.csv.gz", index=False)

    source_counts = {
        kind: {
            "records": int((rows.kind == kind).sum()),
            "groups": int(rows.loc[rows.kind == kind, "group"].nunique()),
            "actions": int(sum(action_id_counts[kind].values())),
            "action_id_counts": {str(k): int(v) for k, v in sorted(action_id_counts[kind].items())},
        }
        for kind in LABELS
    }
    game_support = {}
    for game, part in rows.groupby("game", sort=True):
        won = part[part.state == "WIN"]
        game_support[game] = {
            "all": {k: int((part.kind == k).sum()) for k in LABELS},
            "WIN": {k: int((won.kind == k).sum()) for k in LABELS},
        }

    provenance = {
        "status": "exploratory post-hoc external domain evaluation",
        "dataset": DATASET,
        "revision": REVISION,
        "license": "CC BY 4.0",
        "index_sha256": index_hash,
        "action_file_sha256": dict(sorted(action_hashes.items())),
        "action_file_count": len(action_hashes),
        "accepted_records": len(accepted),
        "rejected_records": rejected,
        "malformed_action_count": malformed_total,
        "action_ids_by_role": source_counts,
        "game_support": game_support,
        "feature_arms": list(ARMS),
        "model": "L2 LogisticRegression C=1, threshold=0.5; training weights equalize game and role",
        "splits": {
            "leave_one_game_out": "one entire game held out per fold",
            "source_group_holdout": "five folds; hold out Human participant IDs and Agent configurations; games overlap",
            "joint_game_source_holdout": "crossed folds; each trajectory is tested with its entire game and its Human participant / Agent configuration fold held out from training",
            "group_fold_seed": args.seed,
        },
        "metrics": output_summaries,
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__},
        "script_sha256": sha256_file(Path(__file__)),
        "protocol_sha256": sha256_file(PROTOCOL),
        "index_sha256_local": sha256_file(args.cache_dir / "index.json"),
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8"
    )

    lines = [
        "# ARC3 paired Human/Agent action-sequence evaluation",
        "",
        "**Status:** exploratory post-hoc external-domain evaluation. It is not independent confirmation and is not a direct transfer of the host-log classifier.",
        "",
        f"Pinned dataset revision: `{REVISION}` (CC BY 4.0). Parsed {len(accepted)} trajectories from {len(action_hashes)} action files; excluded {len(rejected)} records and observed {malformed_total} malformed action entries.",
        "",
        "The classifier uses only numeric action IDs. It excludes game, participant, model/configuration, outcome, duration, action coordinates, text, reasoning, and environment frames. B combines fixed action presence/frequency with log action count (activity volume); B_composition ablates volume; S is the fixed 8×8 transition profile; T is unavailable because comparable agent timestamps are absent.",
        "",
    ]
    for scenario, splits in output_summaries.items():
        lines += [f"## {scenario.replace('_', ' ')}", ""]
        for split_name, arms in splits.items():
            lines += [f"### {split_name.replace('_', ' ')}", "", "| Arm | Task-macro BA | Task-bootstrap 95% CI | Task-macro AUROC | H FPR | A FNR | Games |", "|---|---:|---:|---:|---:|---:|---:|"]
            for arm in ARMS:
                m = arms[arm]
                ci = m["task_macro_BA_95pct_task_bootstrap"]
                ci_text = "NA" if ci is None else f"[{100*ci[0]:.1f}, {100*ci[1]:.1f}]"
                lines.append(
                    f"| {arm} | {format_pct(m['task_macro_BA'])} | {ci_text} | {format_pct(m['task_macro_AUROC'])} | {format_pct(m['task_macro_H_FPR'])} | {format_pct(m['task_macro_A_FNR'])} | {m['evaluable_games']} |"
                )
            lines += ["", "Paired task-bootstrap differences (percentage points):"]
            for name, contrast in arms["paired_task_contrasts"].items():
                ci = contrast["paired_task_bootstrap_95pct_ci"]
                ci_text = "NA" if ci is None else f"[{100*ci[0]:.1f}, {100*ci[1]:.1f}]"
                lines.append(
                    f"- {name}: {100*contrast['task_macro_difference']:.1f} (95% paired task-bootstrap interval {ci_text}; {contrast['evaluable_games']} games)."
                )
            lines.append("")
    joint = output_summaries["all_outcomes"]["joint_game_source_holdout"]
    joint_cells = joint["B/S"]["fold_summaries"]
    mixed_cells = sum(
        row["test_human_n"] > 0 and row["test_agent_n"] > 0 for row in joint_cells
    )
    joint_delta = joint["paired_task_contrasts"]["B/S_minus_B"]
    joint_delta_interval = joint_delta["paired_task_bootstrap_95pct_ci"]
    joint_vs_volume_ablated = joint["paired_task_contrasts"]["B/S_minus_B_composition+S"]
    joint_vs_volume_interval = joint_vs_volume_ablated["paired_task_bootstrap_95pct_ci"]
    lines += [
        "## Interpretation",
        "",
        f"The strict joint split creates {len(joint_cells)} game-by-source-fold test cells ({min(row['test_records'] for row in joint_cells)}–{max(row['test_records'] for row in joint_cells)} trajectories each; {mixed_cells} cells contain both labels). Predictions are aggregated by game before task-macro scoring. Joint-holdout B/S is {format_pct(joint['B/S']['task_macro_BA'])}% versus {format_pct(joint['B']['task_macro_BA'])}% for B; the paired task-bootstrap gain is {100*joint_delta['task_macro_difference']:.1f} points with interval [{100*joint_delta_interval[0]:.1f}, {100*joint_delta_interval[1]:.1f}]. B/S exceeds the volume-ablated B-composition+S arm by {100*joint_vs_volume_ablated['task_macro_difference']:.1f} points (paired interval [{100*joint_vs_volume_interval[0]:.1f}, {100*joint_vs_volume_interval[1]:.1f}]).",
        "Leave-one-game-out withholds tasks while participant and Agent configuration identities may recur; source-group holdout withholds participants/configurations while games overlap. The joint split removes both overlaps. None removes the different Human UI and Agent replay collection pipelines. The WIN-only sensitivity reduces outcome asymmetry because all released Human trajectories are successful, but it covers a selected subset of Agent runs. These results support an exploratory cross-game action-sequence result; they cannot establish source-independent recognition in host telemetry.",
        "",
        "See `metrics.json` for per-game metrics, supports, hashes, and all fold results; `oof_predictions.csv.gz` contains all out-of-fold predictions.",
    ]
    (args.output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {args.output_dir}/report.md")
    for scenario, splits in output_summaries.items():
        for split, arms in splits.items():
            print(scenario, split, {arm: round(100 * arms[arm]["task_macro_BA"], 2) for arm in ARMS})


if __name__ == "__main__":
    main()
