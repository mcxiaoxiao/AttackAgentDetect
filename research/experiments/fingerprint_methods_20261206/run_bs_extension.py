#!/usr/bin/env python3
"""Test whether sequence learning adds value to, and benefits from, the B/S fingerprint."""
from __future__ import annotations

import collections
import csv
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
import sklearn
from sklearn.metrics import balanced_accuracy_score

import run_recognition as exp

OUT = exp.OUT
METHODS = ("bs_mlp", "transformer", "bs_plus_transformer")
CONTINUOUS_BS_DIMS = 27  # nine selected B/S scalars, each pooled by mean/std/trend


def normalized_bs(rows, fit_indices):
    """Median-impute and scale continuous B/S dimensions using fit rows only."""
    raw = np.vstack([np.asarray(row["bs_profile"], dtype=np.float32) for row in rows])
    if raw.shape[1] < CONTINUOUS_BS_DIMS:
        raise ValueError(f"B/S profile has only {raw.shape[1]} features")
    continuous = raw[:, :CONTINUOUS_BS_DIMS].copy()
    fit = continuous[np.asarray(fit_indices, dtype=int)]
    medians = np.nanmedian(fit, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    continuous = np.where(np.isfinite(continuous), continuous, medians[None, :])
    mean = continuous[np.asarray(fit_indices, dtype=int)].mean(axis=0)
    scale = continuous[np.asarray(fit_indices, dtype=int)].std(axis=0)
    scale = np.where(scale > 1e-6, scale, 1.0)
    continuous = (continuous - mean) / scale
    remainder = raw[:, CONTINUOUS_BS_DIMS:]
    remainder = np.where(np.isfinite(remainder), remainder, 0.0)
    result = np.concatenate([continuous, remainder], axis=1)
    return np.asarray(np.nan_to_num(result), dtype=np.float32), {
        "input_dimensions": int(raw.shape[1]),
        "continuous_dimensions": CONTINUOUS_BS_DIMS,
        "presence_dimensions": int(raw.shape[1] - CONTINUOUS_BS_DIMS),
        "fit_sample_count": len(fit_indices),
        "imputation_and_scaling_fit_on_training_only": True,
    }


def make_model(nn, torch, kind, vocabulary_size, bs_dimensions):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.kind = kind
            if kind in ("transformer", "bs_plus_transformer"):
                self.embedding = nn.Embedding(vocabulary_size, 32, padding_idx=0)
                self.position = nn.Embedding(exp.MAX_EVENTS, 32)
                layer = nn.TransformerEncoderLayer(
                    d_model=32, nhead=4, dim_feedforward=64, dropout=.2,
                    batch_first=True, norm_first=True)
                self.encoder = nn.TransformerEncoder(layer, num_layers=1,
                                                     enable_nested_tensor=False)
            if kind in ("bs_mlp", "bs_plus_transformer"):
                self.bs_projection = nn.Sequential(
                    nn.Linear(bs_dimensions, 32), nn.ReLU(), nn.Dropout(.2))
            if kind == "bs_mlp":
                self.head = nn.Sequential(nn.Linear(32, 24), nn.ReLU(),
                                          nn.Dropout(.2), nn.Linear(24, 1))
            elif kind == "transformer":
                self.head = nn.Sequential(nn.Linear(32, 24), nn.ReLU(),
                                          nn.Dropout(.2), nn.Linear(24, 1))
            elif kind == "bs_plus_transformer":
                self.head = nn.Sequential(nn.Linear(64, 24), nn.ReLU(),
                                          nn.Dropout(.2), nn.Linear(24, 1))
            else:
                raise ValueError(kind)

        def forward(self, tokens, bs):
            if self.kind == "bs_mlp":
                representation = self.bs_projection(bs)
            elif self.kind == "transformer":
                mask = tokens.ne(0)
                position = torch.arange(tokens.shape[1], device=tokens.device).unsqueeze(0)
                hidden = self.encoder(self.embedding(tokens) + self.position(position),
                                      src_key_padding_mask=~mask)
                representation = ((hidden * mask.unsqueeze(-1)).sum(1) /
                                  mask.sum(1, keepdim=True).clamp_min(1))
            else:
                mask = tokens.ne(0)
                position = torch.arange(tokens.shape[1], device=tokens.device).unsqueeze(0)
                hidden = self.encoder(self.embedding(tokens) + self.position(position),
                                      src_key_padding_mask=~mask)
                sequence = ((hidden * mask.unsqueeze(-1)).sum(1) /
                            mask.sum(1, keepdim=True).clamp_min(1))
                fingerprint = self.bs_projection(bs)
                representation = torch.cat([fingerprint, sequence], dim=-1)
            return self.head(representation).squeeze(-1)

    return Model()


def task_balanced_accuracy(rows, indices, scores):
    by_task = collections.defaultdict(list)
    for i, score in zip(indices, scores):
        row = rows[int(i)]
        by_task[(row["dataset"], row["task"])].append(
            (int(row["y"]), int(float(score) >= .5)))
    per_task = [balanced_accuracy_score([x[0] for x in values], [x[1] for x in values])
                for values in by_task.values() if len({x[0] for x in values}) == 2]
    return float(np.mean(per_task)) if per_task else float("nan")


def loss_weights(rows, indices, y_np):
    cells = [(rows[int(i)]["dataset"], int(y_np[int(i)])) for i in indices]
    counts = collections.Counter(cells)
    return {cell: len(indices) / (len(counts) * count)
            for cell, count in counts.items()}


def train_fold(rows, tokens_cpu, y_np, train_idx, val_idx, test_idx, kind,
               *, seeds=exp.NN_SEEDS, max_epochs=40, patience=6, device):
    torch, nn = exp.load_torch()
    bs_np, bs_audit = normalized_bs(rows, train_idx)
    tokens = tokens_cpu.to(device)
    bs = torch.as_tensor(bs_np, dtype=torch.float32, device=device)
    y = torch.as_tensor(y_np, dtype=torch.float32, device=device)
    fit_idx = np.asarray(train_idx, dtype=int)
    val_idx = np.asarray(val_idx, dtype=int)
    test_idx = np.asarray(test_idx, dtype=int)
    fit_weights = loss_weights(rows, fit_idx, y_np)
    weights = torch.zeros(len(rows), dtype=torch.float32, device=device)
    for i in fit_idx:
        weights[int(i)] = fit_weights[(rows[int(i)]["dataset"], int(y_np[int(i)]))]
    criterion = nn.BCEWithLogitsLoss(reduction="none")
    seed_scores, seed_epochs, validation_ba = [], [], []

    for seed in seeds:
        seed_tag = seed + int(np.sum(fit_idx) % 997)
        torch.manual_seed(seed_tag)
        np.random.seed(seed_tag)
        model = make_model(nn, torch, kind, int(tokens_cpu.max().item()) + 1,
                           bs.shape[1]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.001)
        rng = np.random.default_rng(seed_tag)
        best_ba, best_epoch, stale = -1., 0, 0
        for epoch in range(1, max_epochs + 1):
            model.train()
            order = rng.permutation(fit_idx)
            for start in range(0, len(order), 16):
                batch = torch.as_tensor(order[start:start + 16], dtype=torch.long,
                                         device=device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(tokens[batch], bs[batch])
                loss = (criterion(logits, y[batch]) * weights[batch]).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            model.eval()
            with torch.no_grad():
                val_scores = torch.sigmoid(model(
                    tokens[torch.as_tensor(val_idx, dtype=torch.long, device=device)],
                    bs[torch.as_tensor(val_idx, dtype=torch.long, device=device)]
                )).detach().cpu().numpy()
            score = task_balanced_accuracy(rows, val_idx, val_scores)
            if score > best_ba + 1e-9:
                best_ba, best_epoch, stale = score, epoch, 0
            else:
                stale += 1
                if stale >= patience:
                    break
        if best_epoch < 1:
            raise RuntimeError(f"No valid checkpoint for {kind}")

        # Refit using the chosen epoch count and all outer-training records.
        refit_bs_np, _ = normalized_bs(rows, np.r_[fit_idx, val_idx])
        refit_bs = torch.as_tensor(refit_bs_np, dtype=torch.float32, device=device)
        full_train_idx = np.r_[fit_idx, val_idx]
        refit_weights = loss_weights(rows, full_train_idx, y_np)
        weights.zero_()
        for i in full_train_idx:
            weights[int(i)] = refit_weights[
                (rows[int(i)]["dataset"], int(y_np[int(i)]))]
        torch.manual_seed(seed_tag)
        model = make_model(nn, torch, kind, int(tokens_cpu.max().item()) + 1,
                           refit_bs.shape[1]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.001)
        refit_rng = np.random.default_rng(seed_tag + 10000)
        for _ in range(best_epoch):
            model.train()
            order = refit_rng.permutation(full_train_idx)
            for start in range(0, len(order), 16):
                batch = torch.as_tensor(order[start:start + 16], dtype=torch.long,
                                         device=device)
                optimizer.zero_grad(set_to_none=True)
                loss = (criterion(model(tokens[batch], refit_bs[batch]), y[batch]) *
                        weights[batch]).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
        model.eval()
        with torch.no_grad():
            idx_t = torch.as_tensor(test_idx, dtype=torch.long, device=device)
            scores = torch.sigmoid(model(tokens[idx_t], refit_bs[idx_t]))
        seed_scores.append(scores.detach().cpu().numpy())
        seed_epochs.append(int(best_epoch))
        validation_ba.append(float(best_ba))

    return np.mean(np.stack(seed_scores), axis=0), {
        "selected_epochs": seed_epochs,
        "validation_task_macro_ba": validation_ba,
        "seeds": list(seeds),
        "outer_train_preprocessing": bs_audit,
        "refit_uses_all_outer_training_rows": True,
    }


def append_predictions(rows, indices, scores, method, panel, fold, output):
    for i, score in zip(indices, scores):
        row = rows[int(i)]
        output.append({"method": method, "dataset": row["dataset"],
                       "panel": panel, "fold": int(fold),
                       "trace_id": row["id"], "task": row["task"],
                       "y": int(row["y"]), "score": float(score),
                       "prediction": int(float(score) >= .5)})


def outer_task_holdout(rows, tokens_cpu, y_np, device):
    folds = exp.task_fold_assignment(rows, exp.N_OUTER)
    output, training = [], {method: [] for method in METHODS}
    for fold in range(exp.N_OUTER):
        train_idx = np.flatnonzero(folds != fold)
        test_idx = np.flatnonzero(folds == fold)
        train_keys = exp.group_keys(rows, "task_holdout")
        splits = list(exp.inner_splits(train_idx, train_keys, y_np))
        if not splits:
            raise RuntimeError(f"No inner split for task fold {fold}")
        fit_idx, val_idx = splits[0]
        for method in METHODS:
            score, info = train_fold(rows, tokens_cpu, y_np, fit_idx, val_idx,
                                     test_idx, method, device=device)
            append_predictions(rows, test_idx, score, method, "task_holdout", fold, output)
            training[method].append({"fold": fold, **info})
        print(f"task_holdout fold {fold} complete", flush=True)
    return output, training


def outer_source_holdout(rows, tokens_cpu, y_np, device):
    combined = [row for row in rows if row["dataset"] in ("CTH", "AIT")]
    # Input rows are already only the two target releases; preserve this order.
    if len(combined) != len(rows):
        raise ValueError("Unexpected non-study rows")
    ait = [row for row in rows if row["dataset"] == "AIT"]
    humans = sorted({row["source"] for row in ait if row["y"] == 0})
    agents = sorted({row["source"] for row in ait if row["y"] == 1})
    source_fold = {(0, source): i % 3 for i, source in enumerate(humans)}
    source_fold.update({(1, source): i % 3 for i, source in enumerate(agents)})
    outer = np.full(len(rows), -1, dtype=int)
    for i, row in enumerate(rows):
        if row["dataset"] == "AIT":
            outer[i] = source_fold[(int(row["y"]), row["source"])]
    keys = exp.group_keys(rows, "source_holdout")
    output, training = [], {method: [] for method in METHODS}
    for fold in range(3):
        test_idx = np.flatnonzero((outer == fold) &
                                  np.asarray([row["dataset"] == "AIT" for row in rows]))
        train_idx = np.flatnonzero(outer != fold)
        splits = list(exp.inner_splits(train_idx, keys, y_np))
        if not splits:
            raise RuntimeError(f"No inner split for source fold {fold}")
        fit_idx, val_idx = splits[0]
        for method in METHODS:
            score, info = train_fold(rows, tokens_cpu, y_np, fit_idx, val_idx,
                                     test_idx, method, device=device)
            append_predictions(rows, test_idx, score, method, "source_holdout", fold, output)
            training[method].append({"fold": fold, **info})
        print(f"source_holdout fold {fold} complete", flush=True)
    return output, training


def transfer_panel(rows, tokens_cpu, y_np, source, target, device):
    source_idx = np.asarray([i for i, row in enumerate(rows)
                             if row["dataset"] == source], dtype=int)
    target_idx = np.asarray([i for i, row in enumerate(rows)
                             if row["dataset"] == target], dtype=int)
    source_rows = [rows[int(i)] for i in source_idx]
    panel = "source_holdout" if source == "AIT" else "task_holdout"
    keys = exp.group_keys(source_rows, panel)
    local_y = np.asarray([row["y"] for row in source_rows], dtype=int)
    splits = list(exp.inner_splits(np.arange(len(source_rows)), keys, local_y))
    if not splits:
        raise RuntimeError(f"No source-only inner split for {source}->{target}")
    local_fit, local_val = splits[0]
    fit_idx, val_idx = source_idx[local_fit], source_idx[local_val]
    output, training = [], {}
    for method in METHODS:
        score, info = train_fold(rows, tokens_cpu, y_np, fit_idx, val_idx,
                                 target_idx, method, device=device)
        append_predictions(rows, target_idx, score, method,
                           f"{source}_to_{target}_transfer", -1, output)
        training[method] = {**info, "source": source, "target": target,
                            "source_samples": len(source_idx),
                            "target_labels_used_for_training_or_selection": False}
        print(f"transfer {source}->{target} {method} complete", flush=True)
    return output, training


def per_task_scores(records):
    grouped = collections.defaultdict(list)
    for row in records:
        grouped[(row["dataset"], row["task"])].append(
            (int(row["y"]), int(float(row["score"]) >= .5)))
    return {key: float(balanced_accuracy_score([x[0] for x in values],
                                               [x[1] for x in values]))
            for key, values in grouped.items() if len({x[0] for x in values}) == 2}


def paired_delta(reference, candidate, *, seed=exp.SEED, n_bootstrap=20000):
    left, right = per_task_scores(reference), per_task_scores(candidate)
    tasks = sorted(set(left) & set(right))
    if not tasks:
        raise ValueError("No paired tasks")
    delta = np.asarray([right[task] - left[task] for task in tasks])
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, len(delta), size=(n_bootstrap, len(delta)))
    interval = np.quantile(delta[draw].mean(axis=1), [.025, .975])
    return {"n_tasks": len(tasks), "delta_task_macro_ba": float(delta.mean()),
            "paired_task_cluster_bootstrap_95ci": [float(x) for x in interval],
            "bootstrap_replicates": n_bootstrap, "seed": seed}


def compare_panel(records, *, panel, dataset=None, external_baseline=None):
    relevant = [r for r in records if r["panel"] == panel and
                (dataset is None or r["dataset"] == dataset)]
    by_method = {method: [r for r in relevant if r["method"] == method]
                 for method in METHODS}
    metrics = {method: exp.summarize_predictions(rows)
               for method, rows in by_method.items()}
    paired = {}
    for candidate, reference in (("bs_plus_transformer", "bs_mlp"),
                                 ("bs_plus_transformer", "transformer"),
                                 ("transformer", "bs_mlp")):
        paired[f"{candidate}_vs_{reference}"] = paired_delta(
            by_method[reference], by_method[candidate])
    if external_baseline:
        paired["bs_plus_transformer_vs_common_bs_profile"] = paired_delta(
            external_baseline, by_method["bs_plus_transformer"])
    return {"metrics": metrics, "paired_deltas": paired}


def read_saved_predictions(path):
    with gzip.open(path, "rt", newline="") as fh:
        return list(csv.DictReader(fh))


def saved_bs_baselines():
    oof = read_saved_predictions(OUT / "oof_predictions.csv.gz")
    transfer = read_saved_predictions(OUT / "neural_transfer_predictions.csv.gz")
    rows = oof + transfer
    result = {}
    for key, pred_panel, dataset in (
        ("task_cth", "task_holdout", "CTH"),
        ("task_ait", "task_holdout", "AIT"),
        ("source_ait", "source_holdout", "AIT"),
        ("transfer_ait_cth", "cross_dataset_transfer", "CTH"),
        ("transfer_cth_ait", "cross_dataset_transfer", "AIT"),
    ):
        result[key] = [{**row, "y": int(row["y"]), "score": float(row["score"]),
                        "prediction": int(float(row["score"]) >= .5)}
                       for row in rows if row["panel"] == pred_panel and
                       row["dataset"] == dataset and
                       row["method"] == "common_bs_profile"]
    return result


def main():
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    rows, audit = exp.load_source_rows()
    torch, _ = exp.load_torch()
    tokens_cpu, vocab = exp.action_tensor(rows, torch)
    y_np = np.asarray([row["y"] for row in rows], dtype=np.float32)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    predictions = []
    details = {}

    values, training = outer_task_holdout(rows, tokens_cpu, y_np, device)
    predictions.extend(values)
    details["task_holdout"] = {dataset: compare_panel(
        values, panel="task_holdout", dataset=dataset,
        external_baseline=saved_bs_baselines()["task_" + dataset.lower()])
        for dataset in ("CTH", "AIT")}
    details["training_task_holdout"] = training

    values, training = outer_source_holdout(rows, tokens_cpu, y_np, device)
    predictions.extend(values)
    details["source_holdout"] = {"AIT": compare_panel(
        values, panel="source_holdout", dataset="AIT",
        external_baseline=saved_bs_baselines()["source_ait"])}
    details["training_source_holdout"] = training

    details["transfer"] = {}
    transfer_baselines = saved_bs_baselines()
    for source, target, key in (("AIT", "CTH", "transfer_ait_cth"),
                                ("CTH", "AIT", "transfer_cth_ait")):
        values, training = transfer_panel(rows, tokens_cpu, y_np, source, target, device)
        predictions.extend(values)
        details["transfer"][f"{source}_to_{target}"] = {
            **compare_panel(values, panel=f"{source}_to_{target}_transfer",
                            external_baseline=transfer_baselines[key]),
            "training": training,
        }

    result = {
        "provenance": {
            "seed": exp.SEED, "neural_seeds": list(exp.NN_SEEDS),
            "max_epochs": 40, "patience": 6, "device": str(device),
            "environment": {"python": sys.version, "numpy": np.__version__,
                            "scikit_learn": sklearn.__version__,
                            "torch": torch.__version__},
            "input_audit": audit, "action_vocabulary": vocab,
            "model_comparisons": {
                "bs_mlp": "B/S continuous summaries plus fixed command-presence profile, trained with the shared neural recipe",
                "transformer": "one-layer Transformer over generic action-family event sequences",
                "bs_plus_transformer": "concatenate a learned B/S-profile projection and the pooled action-family Transformer representation before the classifier",
            },
            "split_and_refit": "same outer task/source folds as the existing recognition study; grouped inner validation selects epochs; all outer-training records are used for refit",
            "preprocessing": "B/S continuous dimensions are median-imputed and standardized on fit rows only; fixed presence indicators are not standardized",
            "paired_resampling_unit": "task; same out-of-fold tasks are paired",
            "target_labels_used_for_transfer_training_or_selection": False,
            "elapsed_seconds": time.time() - started,
        },
        "panels": details,
    }
    exp.write_json(OUT / "bs_extension_results.json", result)
    fields = ("method", "dataset", "panel", "fold", "trace_id", "task", "y", "score", "prediction")
    with gzip.open(OUT / "bs_extension_predictions.csv.gz", "wt", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(predictions)
    print(f"B/S extension study completed in {time.time() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
