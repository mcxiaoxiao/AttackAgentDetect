#!/usr/bin/env python3
"""Evaluate the BiGRU and small Transformer on source-only cross-release transfer."""
from __future__ import annotations

import collections
import csv
import gzip
import json
from pathlib import Path

import numpy as np

import run_recognition as exp


def task_balanced_accuracies(rows):
    grouped = collections.defaultdict(list)
    for row in rows:
        grouped[row["task"]].append((int(row["y"]), int(row["prediction"])))
    scores = {}
    for task, values in grouped.items():
        recalls = []
        for label in (0, 1):
            selected = [prediction for y, prediction in values if y == label]
            if not selected:
                break
            recalls.append(float(np.mean([int(prediction == label)
                                          for prediction in selected])))
        if len(recalls) == 2:
            scores[task] = float(np.mean(recalls))
    return scores


def paired_task_delta(reference_rows, candidate_rows, *, seed=exp.SEED,
                      n_bootstrap=20000):
    reference = task_balanced_accuracies(reference_rows)
    candidate = task_balanced_accuracies(candidate_rows)
    tasks = sorted(set(reference) & set(candidate))
    if not tasks:
        raise RuntimeError("No shared target tasks for paired comparison")
    delta = np.asarray([candidate[task] - reference[task] for task in tasks],
                       dtype=float)
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, len(delta), size=(n_bootstrap, len(delta)))
    interval = np.quantile(delta[draw].mean(axis=1), [.025, .975])
    return {"n_target_tasks": len(tasks),
            "reference_task_macro_ba": float(np.mean([reference[t] for t in tasks])),
            "candidate_task_macro_ba": float(np.mean([candidate[t] for t in tasks])),
            "delta_task_macro_ba": float(delta.mean()),
            "paired_task_cluster_bootstrap_95ci": [float(x) for x in interval],
            "bootstrap_replicates": n_bootstrap, "seed": seed}


def read_csv_gz(path):
    with gzip.open(path, "rt", newline="") as fh:
        return list(csv.DictReader(fh))


def add_saved_paired_comparisons(output):
    root = exp.OUT
    paper_predictions = read_csv_gz(root / "oof_predictions.csv.gz")
    neural_predictions = read_csv_gz(root / "neural_transfer_predictions.csv.gz")
    reference = {"AIT_to_CTH": [], "CTH_to_AIT": []}
    candidates = {"AIT_to_CTH": collections.defaultdict(list),
                  "CTH_to_AIT": collections.defaultdict(list)}
    for row in paper_predictions:
        if row["panel"] != "cross_dataset_transfer":
            continue
        direction = "AIT_to_CTH" if row["dataset"] == "CTH" else "CTH_to_AIT"
        normalized = {**row, "y": int(row["y"]),
                      "prediction": int(row["prediction"])}
        if row["method"] == "common_bs_profile":
            reference[direction].append(normalized)
        else:
            candidates[direction][row["method"]].append(normalized)
    for row in neural_predictions:
        direction = row["panel"].removesuffix("_transfer")
        candidates[direction][row["method"]].append(
            {**row, "y": int(row["y"]), "prediction": int(row["prediction"])})

    comparisons = {}
    for direction in ("AIT_to_CTH", "CTH_to_AIT"):
        comparisons[direction] = {
            method: paired_task_delta(reference[direction], rows)
            for method, rows in sorted(candidates[direction].items())
        }
    output["paired_vs_common_bs_profile"] = comparisons
    exp.write_json(root / "neural_transfer_results.json", output)
    combined_path = root / "recognition_results.json"
    if combined_path.exists():
        combined = json.loads(combined_path.read_text())
        for direction, methods in comparisons.items():
            for method, summary in methods.items():
                combined.setdefault("transfer", {}).setdefault(direction, {}).setdefault(
                    method, {})["paired_vs_common_bs_profile"] = summary
        exp.write_json(combined_path, combined)
    return comparisons


def train_transfer(rows, source, target, kind, *, seeds=exp.NN_SEEDS,
                   max_epochs=40, patience=6):
    torch, nn = exp.load_torch()
    source_rows = [r for r in rows if r["dataset"] == source]
    target_rows = [r for r in rows if r["dataset"] == target]
    combined = source_rows + target_rows
    source_n = len(source_rows)
    source_idx = np.arange(source_n)
    target_idx = np.arange(source_n, len(combined))
    y_np = np.asarray([r["y"] for r in combined], dtype=np.float32)
    selection_panel = "source_holdout" if source == "AIT" else "task_holdout"
    groups = exp.group_keys(source_rows, selection_panel)
    splits = list(exp.inner_splits(source_idx, groups, y_np))
    if not splits:
        raise RuntimeError(f"No valid training-only early-stopping split for {source}")
    fit_idx, val_idx = splits[0]

    tokens_cpu, vocab = exp.action_tensor(combined, torch)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    x = tokens_cpu.to(device)
    y = torch.as_tensor(y_np, dtype=torch.float32, device=device)
    val_t = torch.as_tensor(val_idx, dtype=torch.long, device=device)
    test_t = torch.as_tensor(target_idx, dtype=torch.long, device=device)

    cell_counts = collections.Counter((source_rows[int(i)]["dataset"],
                                       int(y_np[int(i)])) for i in fit_idx)
    raw_weight = {cell: len(fit_idx) / (len(cell_counts) * count)
                  for cell, count in cell_counts.items()}
    fit_sample_weight = torch.zeros(len(combined), dtype=torch.float32, device=device)
    for i in fit_idx:
        row = source_rows[int(i)]
        fit_sample_weight[int(i)] = raw_weight[(row["dataset"], int(row["y"]))]

    predictions, chosen_epochs, validation_scores = [], [], []
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = exp.make_sequence_model(nn, kind, len(vocab), torch).to(device)
        criterion = nn.BCEWithLogitsLoss(reduction="none")
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.001)
        rng = np.random.default_rng(seed)
        best_ba, best_epoch, stale = -1.0, 0, 0
        for epoch in range(1, max_epochs + 1):
            model.train()
            order = rng.permutation(fit_idx)
            for start in range(0, len(order), 16):
                batch = torch.as_tensor(order[start:start + 16], dtype=torch.long,
                                        device=device)
                optimizer.zero_grad(set_to_none=True)
                loss = (criterion(model(x[batch]), y[batch]) *
                        fit_sample_weight[batch]).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            model.eval()
            with torch.no_grad():
                val_scores = torch.sigmoid(model(x[val_t])).detach().cpu().numpy()
            _, val_ba = exp.pooled_task_macro_ba(combined, val_idx, val_scores)
            if val_ba > best_ba + 1e-9:
                best_ba, best_epoch, stale = float(val_ba), epoch, 0
            else:
                stale += 1
                if stale >= patience:
                    break
        if best_epoch == 0:
            raise RuntimeError(f"No valid {kind} checkpoint for {source}->{target}")

        # Refit with the selected epoch count using every source-release row.
        source_counts = collections.Counter((source_rows[int(i)]["dataset"],
                                             int(y_np[int(i)])) for i in source_idx)
        source_weights = {cell: len(source_idx) / (len(source_counts) * count)
                          for cell, count in source_counts.items()}
        source_sample_weight = torch.zeros(len(combined), dtype=torch.float32,
                                           device=device)
        for i in source_idx:
            row = source_rows[int(i)]
            source_sample_weight[int(i)] = source_weights[
                (row["dataset"], int(row["y"]))]
        torch.manual_seed(seed)
        model = exp.make_sequence_model(nn, kind, len(vocab), torch).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.002,
                                      weight_decay=0.001)
        refit_rng = np.random.default_rng(seed + 10000)
        for _ in range(best_epoch):
            model.train()
            order = refit_rng.permutation(source_idx)
            for start in range(0, len(order), 16):
                batch = torch.as_tensor(order[start:start + 16], dtype=torch.long,
                                        device=device)
                optimizer.zero_grad(set_to_none=True)
                loss = (criterion(model(x[batch]), y[batch]) *
                        source_sample_weight[batch]).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
        model.eval()
        with torch.no_grad():
            score = torch.sigmoid(model(x[test_t])).detach().cpu().numpy()
        predictions.append(score)
        chosen_epochs.append(best_epoch)
        validation_scores.append(best_ba)
    mean_score = np.mean(np.stack(predictions), axis=0)
    pred_rows = [{"method": kind, "dataset": target,
                  "panel": f"{source}_to_{target}_transfer", "fold": -1,
                  "trace_id": row["id"], "task": row["task"], "y": int(row["y"]),
                  "score": float(score)}
                 for row, score in zip(target_rows, mean_score)]
    return {"metrics": exp.summarize_predictions(pred_rows),
            "predictions": pred_rows,
            "training": {"source_samples": len(source_rows),
                         "source_validation_groups": len(set(groups[i] for i in val_idx)),
                         "selection_fit_samples": len(fit_idx),
                         "selection_validation_samples": len(val_idx),
                         "refit_samples_per_seed": len(source_idx),
                         "refit_all_source_samples_for_selected_epoch": True,
                         "seeds": list(seeds), "best_epochs": chosen_epochs,
                         "validation_task_macro_ba": validation_scores,
                         "selection_panel": selection_panel,
                         "target_labels_used_for_training_or_selection": False},
            "device": str(device), "action_vocab": vocab}


def main():
    rows, audit = exp.load_source_rows()
    output = {"provenance": {"seed": exp.SEED, "neural_seeds": exp.NN_SEEDS,
                             "max_epochs": 40, "patience": 6,
                             "input_audit": audit,
                             "protocol": "select epochs on a grouped source-only validation fold; refit on all source-release rows for the selected epoch count; evaluate once on the target release"},
              "transfer": {}}
    all_predictions = []
    for source, target in (("AIT", "CTH"), ("CTH", "AIT")):
        direction = f"{source}_to_{target}"
        output["transfer"][direction] = {}
        for kind in ("bigru", "transformer"):
            result = train_transfer(rows, source, target, kind)
            output["transfer"][direction][kind] = {
                "metrics": result["metrics"], "training": result["training"],
                "device": result["device"], "action_vocab": result["action_vocab"]}
            all_predictions.extend(result["predictions"])
            print(f"{direction} {kind}: task-macro BA="
                  f"{result['metrics']['task_macro_balanced_accuracy']*100:.2f}%",
                  flush=True)

    exp.write_json(exp.OUT / "neural_transfer_results.json", output)
    exp.save_predictions(exp.OUT / "neural_transfer_predictions.csv.gz",
                         [{"predictions": all_predictions}])
    output["provenance"]["paired_comparison"] = {
        "reference": "common B/S profile",
        "resampling_unit": "target task",
        "bootstrap_replicates": 20000,
        "seed": exp.SEED}
    add_saved_paired_comparisons(output)

    combined_path = exp.OUT / "recognition_results.json"
    if combined_path.exists():
        combined = json.loads(combined_path.read_text())
        for direction, methods in output["transfer"].items():
            combined.setdefault("transfer", {}).setdefault(direction, {}).update(methods)
        for direction, methods in output["paired_vs_common_bs_profile"].items():
            for method, summary in methods.items():
                combined["transfer"][direction][method][
                    "paired_vs_common_bs_profile"] = summary
        combined["provenance"]["neural_transfer"] = output["provenance"]
        exp.write_json(combined_path, combined)


def scores_only():
    path = exp.OUT / "neural_transfer_results.json"
    output = json.loads(path.read_text())
    comparisons = add_saved_paired_comparisons(output)
    for direction, methods in comparisons.items():
        for method, result in methods.items():
            print(direction, method,
                  f"delta={result['delta_task_macro_ba']*100:.2f} pp",
                  "CI=["
                  f"{result['paired_task_cluster_bootstrap_95ci'][0]*100:.2f}, "
                  f"{result['paired_task_cluster_bootstrap_95ci'][1]*100:.2f}]",
                  flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores-only", action="store_true",
                        help="recompute paired task-bootstrap comparisons from saved predictions")
    args = parser.parse_args()
    if args.scores_only:
        scores_only()
    else:
        main()
