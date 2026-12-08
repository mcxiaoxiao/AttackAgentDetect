#!/usr/bin/env python3
"""Select feature blocks using task-held-out inner galleries only."""
import argparse
import collections
import csv
import gzip
import hashlib
import json
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from research.experiments.same_mode_bst import run as core


def assemble(evidence, blocks, arm):
    if arm.startswith('G'):
        cols = [evidence]
        for name in ('B', 'S', 'T'):
            if name not in blocks or (name == 'T' and not np.isfinite(blocks[name]).any()):
                continue
            matrix = blocks[name]
            if name == 'B':
                cols.append(np.column_stack([matrix[:, :24].mean(axis=1), matrix[:, 24:32].mean(axis=1), matrix[:, -1]]))
            elif name == 'S':
                cols.append(np.column_stack([matrix[:, :24].mean(axis=1), matrix[:, 24:].mean(axis=1)]))
            else:
                cols.append(np.column_stack([matrix[:, :18].mean(axis=1), matrix[:, 24:].mean(axis=1)]))
        return np.column_stack(cols)
    return np.column_stack([evidence] + [
        np.column_stack([blocks[k][:, :18], blocks[k][:, 24:]]) if k == 'T' else blocks[k]
        for k in arm
    ])


def fit_score(arm, train, labels, test, weights):
    if not arm.startswith('G'):
        return core.model_scores('xgb', train, labels, test, weights)
    model = make_pipeline(StandardScaler(), LogisticRegression(C=float(arm[1:]), solver='liblinear', max_iter=2000))
    model.fit(train, labels, logisticregression__sample_weight=weights)
    return model.predict_proba(test)[:, 1]


def missing_for(missing, arm, n):
    keys = 'BST' if arm.startswith('G') and not missing['T'].all() else 'BS' if arm.startswith('G') else arm
    return np.logical_or.reduce([missing[k] for k in keys]) if keys else np.zeros(n, bool)


def credit(rows, gallery, scores, baseline, missing, target):
    groups = collections.defaultdict(list)
    for i, (q, _, rep, pos) in enumerate(gallery):
        if pos < 4:
            groups[(q, rep)].append(i)
    by_task = collections.defaultdict(list)
    for (q, _), indices in groups.items():
        ranked = baseline[indices] if missing[indices].any() else scores[indices]
        maximum = ranked.max()
        tied = np.flatnonzero(ranked == maximum)
        labels = []
        for k in tied:
            c = gallery[indices[k]][1]
            labels.append(rows[q]['task'] == rows[c]['task'] and
                          (target == 'task' or rows[q]['mode'] == rows[c]['mode']))
        by_task[rows[q]['task']].append(float(np.mean(labels)))
    return float(np.mean([np.mean(x) for x in by_task.values()]))


def evaluate(dataset, out, repetitions):
    rows, tasks, folds = core.base.build_cth() if dataset == 'cth' else core.base.build_ait()
    minimum = 2 if dataset == 'cth' else 4
    candidates = ['', 'G0.01', 'G0.1', 'G1', 'G10']
    full_arm = 'BS' if dataset == 'cth' else 'BST'
    calibration_arms = candidates + [full_arm]
    records, selections = [], []
    for fold in range(3):
        train = [i for i, r in enumerate(rows) if folds[r['task']] != fold]
        test = [i for i, r in enumerate(rows) if folds[r['task']] == fold]
        outer_gallery = core.galleries(rows, test, fold, repetitions)
        outer_pairs = [(a, b, 0) for a, b, _, _ in outer_gallery]
        for target in ('task', 'mode'):
            inner_scores = {arm: [] for arm in candidates}
            calibration = []
            for inner_fold in sorted({folds[rows[i]['task']] for i in train}):
                fit = [i for i in train if folds[rows[i]['task']] != inner_fold]
                val = [i for i in train if folds[rows[i]['task']] == inner_fold]
                fit_pairs = core.pairs(rows, fit, target)
                val_pairs = core.pairs(rows, val, target)
                gallery = core.galleries(rows, val, inner_fold, 20)
                gpairs = [(a, b, 0) for a, b, _, _ in gallery]
                fmap = core.make_features(rows, fit, minimum)
                e, b, _, _ = fmap(fit_pairs)
                if dataset == 'cth': b.pop('T', None)
                ve, vb, vm, _ = fmap(val_pairs)
                if dataset == 'cth': vb.pop('T', None)
                ge, gb, gm, _ = fmap(gpairs)
                if dataset == 'cth': gb.pop('T', None)
                y = np.asarray([p[2] for p in fit_pairs])
                vy = np.asarray([p[2] for p in val_pairs])
                w = core.weights_for(rows, fit_pairs)
                base_gallery = core.model_scores('xgb', e, y, ge, w)
                base_val = core.model_scores('xgb', e, y, ve, w)
                for arm in calibration_arms:
                    x, gx, vx = assemble(e, b, arm), assemble(ge, gb, arm), assemble(ve, vb, arm)
                    gs = base_gallery if not arm else fit_score(arm, x, y, gx, w)
                    vs = base_val if not arm else fit_score(arm, x, y, vx, w)
                    gmissing = missing_for(gm, arm, len(ge))
                    vmissing = missing_for(vm, arm, len(ve))
                    if arm in inner_scores:
                        inner_scores[arm].append(credit(rows, gallery, gs, base_gallery, gmissing, target))
                    calibration.append((inner_fold, arm, vy, vs, vmissing, base_val))
            averaged = {arm: float(np.mean(values)) for arm, values in inner_scores.items()}
            selected = max(candidates, key=lambda arm: (round(averaged[arm], 12), -len(arm), arm == ''))
            selections.append({'fold': fold, 'target': target, 'inner_hit1': averaged, 'selected': selected or 'E'})
            pairs = core.pairs(rows, train, target)
            y = np.asarray([p[2] for p in pairs])
            weights = core.weights_for(rows, pairs)
            fmap = core.make_features(rows, train, minimum)
            e, blocks, _, _ = fmap(pairs)
            if dataset == 'cth': blocks.pop('T', None)
            te, tb, tm, _ = fmap(outer_pairs)
            if dataset == 'cth': tb.pop('T', None)
            baseline = core.model_scores('xgb', e, y, te, weights)
            base_parts = [v for _, arm, _, v, _, _ in calibration if arm == '']
            label_parts = [y for _, arm, y, _, _, _ in calibration if arm == '']
            labels = np.concatenate(label_parts)
            base_oof = np.concatenate(base_parts)
            base_threshold = core.base.threshold(labels, base_oof)
            full = 'BS' if dataset == 'cth' else 'BST'
            for name, arm in [('E', ''), ('full', full), ('selected', selected)]:
                score = baseline if not arm else fit_score(arm, assemble(e, blocks, arm), y, assemble(te, tb, arm), weights)
                missing = missing_for(tm, arm, len(te))
                score = np.where(missing, baseline, score)
                if arm:
                    selected_parts = [v for _, a, _, v, _, _ in calibration if a == arm]
                    selected_missing = [v for _, a, _, _, v, _ in calibration if a == arm]
                    try:
                        threshold = core.base.threshold(labels, np.concatenate(selected_parts),
                                                        np.concatenate(selected_missing), base_oof >= base_threshold)
                    except ValueError:
                        threshold = float('inf')
                else:
                    threshold = base_threshold
                for j, (a, b, rep, pos) in enumerate(outer_gallery):
                    cutoff = base_threshold if missing[j] else threshold
                    same = rows[a]['task'] == rows[b]['task']
                    label = int(same and (target == 'task' or rows[a]['mode'] == rows[b]['mode']))
                    records.append({'dataset': dataset, 'fold': fold, 'target': target, 'learner': 'xgb',
                                    'arm': name, 'query_id': rows[a]['id'], 'candidate_id': rows[b]['id'],
                                    'query_task': rows[a]['task'], 'candidate_task': rows[b]['task'],
                                    'query_mode': rows[a]['mode'], 'candidate_mode': rows[b]['mode'],
                                    'replicate': rep, 'position': pos, 'same_task': int(same), 'label': label,
                                    'score': float(score[j]), 'baseline_score': float(baseline[j]),
                                    'threshold': float(cutoff), 'predicted_link': int(score[j] >= cutoff),
                                    'fallback': int(missing[j])})
            print(dataset, target, fold, selections[-1], flush=True)
    out.mkdir(parents=True, exist_ok=True)
    with gzip.open(out / f'{dataset}_predictions.csv.gz', 'wt', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (out / f'{dataset}_selection.json').write_text(json.dumps({
        'status': 'retrospective exploratory; outer tasks previously examined',
        'dataset': dataset, 'target': 'task and mode', 'inner_repetitions': 20,
        'outer_repetitions': repetitions, 'selection': selections,
        'method': 'grouped mean absolute distances with regularized logistic regression; C selected by inner task-held-out Hit@1',
        'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'base_runner_sha256': hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest(),
        'fingerprint_sha256': hashlib.sha256((ROOT / 'attackagent/fingerprint_v2.py').read_bytes()).hexdigest()
    }, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['cth', 'ait'], required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--repetitions', type=int, default=100)
    args = parser.parse_args()
    evaluate(args.dataset, args.out, args.repetitions)
