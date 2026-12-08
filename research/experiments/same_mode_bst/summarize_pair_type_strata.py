#!/usr/bin/env python3
"""Reaggregate frozen same-mode S-gallery predictions by trace-role pair type.

This is a descriptive follow-up, not a model rerun. All pair labels, scores,
thresholds, and gallery fallbacks come from the frozen outer predictions.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


SEED = 20261113
BOOTSTRAPS = 10_000
PAIR_ARMS = ("E", "base_pairwise", "base", "fullS_pairwise", "fullS")
DECISION_TABLE_ARMS = ("E", "base", "fullS")
RANK_TABLE_ARMS = ("E", "base", "fullS")
PAIR_TYPES = ("HH", "HA", "AA")
PAIR_KEY = ("fold", "replicate", "query_id", "candidate_id", "position")
GALLERY_KEY = ("fold", "replicate", "query_id")


def role_pair(query_mode: str, candidate_mode: str) -> str:
    if query_mode == candidate_mode == "human":
        return "HH"
    if query_mode == candidate_mode == "agent":
        return "AA"
    if {query_mode, candidate_mode} == {"human", "agent"}:
        return "HA"
    raise ValueError(f"unexpected mode pair: {query_mode!r}, {candidate_mode!r}")


def read_predictions(path: Path) -> dict[str, list[dict]]:
    rows: dict[str, list[dict]] = {arm: [] for arm in PAIR_ARMS}
    with gzip.open(path, "rt", newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["target"] != "mode" or row["arm"] not in rows:
                continue
            row["fold"] = int(row["fold"])
            row["replicate"] = int(row["replicate"])
            row["position"] = int(row["position"])
            row["label"] = int(row["label"])
            row["predicted_link"] = int(row["predicted_link"])
            row["fallback"] = int(row["fallback"])
            row["score"] = float(row["score"])
            row["baseline_score"] = float(row["baseline_score"])
            row["query_mode"] = row["query_mode"].lower()
            row["candidate_mode"] = row["candidate_mode"].lower()
            row["pair_type"] = role_pair(row["query_mode"], row["candidate_mode"])
            expected = int(
                row["query_task"] == row["candidate_task"]
                and row["query_mode"] == row["candidate_mode"]
            )
            if row["label"] != expected:
                raise ValueError(
                    f"mode-label mismatch for {row['query_id']}/{row['candidate_id']}"
                )
            rows[row["arm"]].append(row)

    if not rows["E"]:
        raise ValueError(f"no mode-target E predictions in {path}")
    baseline = {
        tuple(row[name] for name in PAIR_KEY): row["label"]
        for row in rows["E"]
    }
    for arm in PAIR_ARMS[1:]:
        current = {
            tuple(row[name] for name in PAIR_KEY): row["label"]
            for row in rows[arm]
        }
        if current.keys() != baseline.keys():
            raise ValueError(f"{arm} does not use the same candidate identities as E")
        if current != baseline:
            raise ValueError(f"{arm} labels differ from E")
    return rows


def task_pair_metrics(rows: list[dict], pair_type: str) -> dict[str, dict[str, float]]:
    counts: dict[str, np.ndarray] = {}
    for row in rows:
        if row["position"] >= 4 or row["pair_type"] != pair_type:
            continue
        task = row["query_task"]
        # tp, fp, fn, tn; HA has no positive examples under the mode target.
        cell = counts.setdefault(task, np.zeros(4, dtype=float))
        positive = row["label"] == 1
        predicted = row["predicted_link"] == 1
        if positive and predicted:
            cell[0] += 1
        elif not positive and predicted:
            cell[1] += 1
        elif positive:
            cell[2] += 1
        else:
            cell[3] += 1

    output: dict[str, dict[str, float]] = {}
    for task, (tp, fp, fn, tn) in counts.items():
        positive = tp + fn
        negative = fp + tn
        false_accept = float(fp / negative) if negative else float("nan")
        fsr = float(fn / positive) if positive else float("nan")
        ba = 1.0 - (false_accept + fsr) / 2.0 if np.isfinite(fsr) else float("nan")
        output[task] = {
            "false_accept": false_accept,
            "fsr": fsr,
            "ba": ba,
            "positive_decisions": float(positive),
            "negative_decisions": float(negative),
        }
    return output


def gallery_task_hit(rows: list[dict]) -> dict[str, dict[str, float]]:
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        if row["position"] < 4:
            key = tuple(row[name] for name in GALLERY_KEY)
            groups.setdefault(key, []).append(row)

    by_task_mode: dict[tuple[str, str], list[float]] = {}
    for group in groups.values():
        if len(group) != 4:
            raise ValueError("matched gallery does not contain exactly four candidates")
        query_task = group[0]["query_task"]
        query_mode = group[0]["query_mode"]
        if any(row["query_task"] != query_task or row["query_mode"] != query_mode
               for row in group):
            raise ValueError("query metadata changed within a gallery")
        use_baseline = any(row["fallback"] for row in group)
        scores = [row["baseline_score"] if use_baseline else row["score"]
                  for row in group]
        maximum = max(scores)
        tied = [index for index, score in enumerate(scores) if score == maximum]
        hit = sum(group[index]["label"] for index in tied) / len(tied)
        by_task_mode.setdefault((query_task, query_mode), []).append(float(hit))

    result: dict[str, dict[str, float]] = {}
    for (task, mode), values in by_task_mode.items():
        key = f"{task}\t{mode}"
        result[key] = {"hit1": float(np.mean(values))}
    return result


def paired_delta(
    arm_values: dict[str, float], baseline_values: dict[str, float], seed: int
) -> dict[str, float | list[float] | int]:
    tasks = sorted(set(arm_values) & set(baseline_values))
    if not tasks:
        return {"n_tasks": 0, "delta": float("nan"), "ci95": [float("nan"), float("nan")]}
    delta = np.asarray([arm_values[task] - baseline_values[task] for task in tasks], dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(tasks), size=(BOOTSTRAPS, len(tasks)))
    ci = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
    return {"n_tasks": len(tasks), "delta": float(delta.mean()),
            "ci95": [float(ci[0]), float(ci[1])]}


def summarize(dataset: str, rows_by_arm: dict[str, list[dict]]) -> dict:
    pair_metrics = {
        arm: {kind: task_pair_metrics(rows_by_arm[arm], kind)
              for kind in PAIR_TYPES}
        for arm in PAIR_ARMS
    }
    ranking = {
        arm: gallery_task_hit(rows_by_arm[arm])
        for arm in RANK_TABLE_ARMS
    }
    output: dict = {"pair_types": {}, "ranking_by_query_mode": {}}

    for type_index, kind in enumerate(PAIR_TYPES):
        baseline = pair_metrics["E"][kind]
        task_ids = sorted(baseline)
        entry = {"n_tasks": len(task_ids), "arms": {}}
        for arm_index, arm in enumerate(PAIR_ARMS):
            task_values = pair_metrics[arm][kind]
            metrics = {}
            for metric in ("false_accept", "fsr", "ba"):
                valid = [row[metric] for row in task_values.values()
                         if np.isfinite(row[metric])]
                metrics[metric] = float(np.mean(valid)) if valid else None
            contrasts = {}
            for metric in ("false_accept", "fsr", "ba"):
                base_values = {task: item[metric] for task, item in baseline.items()
                               if np.isfinite(item[metric])}
                arm_values = {task: item[metric] for task, item in task_values.items()
                              if np.isfinite(item[metric])}
                if metric not in ("false_accept", "fsr", "ba"):
                    continue
                if not arm_values or not base_values:
                    contrasts[metric] = None
                else:
                    contrasts[metric] = paired_delta(
                        arm_values, base_values,
                        SEED + 1000 * type_index + 100 * arm_index +
                        (0 if metric == "false_accept" else 1 if metric == "fsr" else 2),
                    )
            entry["arms"][arm] = {"metrics": metrics, "contrasts_vs_E": contrasts}
        output["pair_types"][kind] = entry

    for mode_index, mode in enumerate(("human", "agent")):
        baseline = {
            key.rsplit("\t", 1)[0]: value["hit1"]
            for key, value in ranking["E"].items()
            if key.endswith("\t" + mode)
        }
        entry = {"positive_pair_type": "HH" if mode == "human" else "AA",
                 "mode": mode, "n_tasks": len(baseline), "arms": {}}
        for arm_index, arm in enumerate(RANK_TABLE_ARMS):
            values = {
                key.rsplit("\t", 1)[0]: item["hit1"]
                for key, item in ranking[arm].items()
                if key.endswith("\t" + mode)
            }
            shared = sorted(set(values) & set(baseline))
            entry["arms"][arm] = {
                "hit1": float(np.mean([values[task] for task in shared])) if shared else None,
                "n_tasks": len(shared),
                "delta_vs_E": None if arm == "E" else paired_delta(
                    values, baseline, SEED + 10_000 + 100 * mode_index + arm_index
                ),
            }
        output["ranking_by_query_mode"][mode] = entry
    return output


def pct(value: float | None) -> str:
    return "--" if value is None or not np.isfinite(value) else f"{100 * value:.2f}"


def delta_ci(item: dict | None) -> str:
    if item is None:
        return "--"
    lo, hi = item["ci95"]
    return f"{100 * item['delta']:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}]"


def render_tables(summary: dict) -> tuple[str, str]:
    error_rows = []
    rank_rows = []
    for dataset in ("CTH", "AIT"):
        data = summary[dataset]
        for kind in PAIR_TYPES:
            item = data["pair_types"][kind]
            type_name = {"HH": "Human--Human", "HA": "Human--Agent", "AA": "Agent--Agent"}[kind]
            tasks = item["n_tasks"]
            baseline = item["arms"]["E"]["metrics"]
            cells = []
            for arm in DECISION_TABLE_ARMS:
                metrics = item["arms"][arm]["metrics"]
                cells.append(f"{pct(metrics['false_accept'])} / {pct(metrics['fsr'])}")
            d_base = delta_ci(item["arms"]["base"]["contrasts_vs_E"]["ba"])
            d_full = delta_ci(item["arms"]["fullS"]["contrasts_vs_E"]["ba"])
            prefix = dataset if kind == "HH" else ""
            e_cell = f"{pct(baseline['false_accept'])} / {pct(baseline['fsr'])}"
            error_rows.append(
                " & ".join([prefix, type_name, str(tasks), e_cell,
                            cells[1], cells[2], d_base, d_full])
                + r" \\"
            )
        if dataset == "CTH":
            error_rows.append(r"\midrule")

        for mode in ("human", "agent"):
            item = data["ranking_by_query_mode"][mode]
            arms = item["arms"]
            rank_rows.append(
                " & ".join([
                    dataset if mode == "human" else "",
                    "HH positive (H query)" if mode == "human" else "AA positive (A query)",
                    str(item["n_tasks"]), pct(arms["E"]["hit1"]),
                    delta_ci(arms["base"]["delta_vs_E"]),
                    delta_ci(arms["fullS"]["delta_vs_E"]),
                ]) + r" \\"
            )
        if dataset == "CTH":
            rank_rows.append(r"\midrule")

    errors = r"""\begin{table}[!htbp]
\centering
\scriptsize
\setlength{\tabcolsep}{3pt}
\renewcommand{\arraystretch}{1.08}
\caption{Role-pair decision errors for the frozen same-task, same-mode S-gallery follow-up. E is the command/action baseline. Base is E+B on CTH and E+B+T on AIT; Full S appends S. Both profile rows use the gallery-guarded threshold.}
\label{tab:pairtype-guarded-errors}
\begin{tabularx}{\linewidth}{@{}p{.34in}p{.82in}r*{5}{>{\centering\arraybackslash}X}@{}}
\toprule
Data & Pair type & Tasks & E: FA / FSR & Base: FA / FSR & Full S: FA / FSR & Base $\Delta$BA [95\% CI] & Full S $\Delta$BA [95\% CI] \\
\midrule
""" + "\n".join(error_rows) + r"""
\bottomrule
\end{tabularx}
\par\vspace{.12em}
\begin{minipage}{\linewidth}\footnotesize
Cells are task-macro percentages. For HH and AA, FA is the within-mode false-merge rate and FSR is the missed-link rate. Under the same-mode label, every HA pair is negative, so its FA cell is the cross-mode false-link rate; FSR and BA are undefined and shown as --. $\Delta$BA is paired against E over task clusters, with 10,000 percentile bootstrap draws. Repeated gallery allocations are averaged within task and are not independent samples. These are retrospective diagnostics on previously inspected cohorts.
\end{minipage}
\end{table}
"""

    ranking = r"""\begin{table}[!htbp]
\centering
\small
\setlength{\tabcolsep}{4pt}
\renewcommand{\arraystretch}{1.08}
\caption{Matched-gallery Hit@1 by query mode under the same-task, same-mode label. H queries have HH positives; A queries have AA positives.}
\label{tab:pairtype-gallery-ranking}
\begin{tabularx}{\linewidth}{@{}p{.4in}Y r >{\centering\arraybackslash}X >{\centering\arraybackslash}X >{\centering\arraybackslash}X@{}}
\toprule
Data & Positive type / query & Tasks & E Hit@1 & Base $\Delta$ vs E [95\% CI] & Full S $\Delta$ vs E [95\% CI] \\
\midrule
""" + "\n".join(rank_rows) + r"""
\bottomrule
\end{tabularx}
\par\vspace{.12em}
\begin{minipage}{\linewidth}\footnotesize
Values are task-macro Hit@1 percentages. Base and Full S use the gallery-guarded profiles defined in Table~\ref{tab:pairtype-guarded-errors}; ranking scores are threshold-free, with uniform fractional credit for score ties. Changes are paired task-cluster percentage points from E with 10,000 percentile bootstrap draws. All four matched candidates are retained, including cross-mode negatives.
\end{minipage}
\end{table}
"""
    return errors, ranking


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--paper-dir", type=Path, required=True)
    args = parser.parse_args()

    all_data = {}
    input_hashes = {}
    for dataset in ("cth", "ait"):
        path = args.input_dir / f"{dataset}_predictions.csv.gz"
        input_hashes[dataset] = hashlib.sha256(path.read_bytes()).hexdigest()
        all_data[dataset.upper()] = summarize(dataset, read_predictions(path))

    output = {
        "status": "retrospective exploratory reaggregation of frozen outer predictions",
        "target": "positive iff query and candidate share both task and recorded mode",
        "pair_type_note": "HH and AA can contain positives; all HA pairs are negative",
        "ranking_note": "Hit@1 is stratified by query mode; all four candidates remain in each gallery",
        "independent_unit": "task cluster; repeated gallery draws are averaged within task",
        "bootstrap": {"method": "paired task-cluster percentile", "draws": BOOTSTRAPS,
                      "seed": SEED},
        "inputs_sha256": input_hashes,
        "datasets": all_data,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "pair_type_metrics.json").write_text(
        json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    errors, ranking = render_tables(all_data)
    args.paper_dir.mkdir(parents=True, exist_ok=True)
    (args.paper_dir / "same-mode-pair-type-errors.tex").write_text(errors, encoding="utf-8")
    (args.paper_dir / "same-mode-pair-type-ranking.tex").write_text(ranking, encoding="utf-8")
    print(args.output_dir / "pair_type_metrics.json")
    print(args.paper_dir / "same-mode-pair-type-errors.tex")
    print(args.paper_dir / "same-mode-pair-type-ranking.tex")


if __name__ == "__main__":
    main()
