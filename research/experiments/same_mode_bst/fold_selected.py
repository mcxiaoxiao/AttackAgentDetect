#!/usr/bin/env python3
"""Select feature blocks using task-held-out inner galleries only."""
import argparse
import collections
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from research.experiments.same_mode_bst import run as core


def assemble(evidence, blocks, arm):
    # T7/T8 require unobserved durations. Retain T1--T6 and category timing.
    return np.column_stack([evidence] + [
        np.column_stack([blocks[k][:, :18], blocks[k][:, 24:]]) if k == 'T' else blocks[k]
        for k in arm
    ])


def missing_for(missing, arm, n):
    return np.logical_or.reduce([missing[k] for k in arm]) if arm else np.zeros(n, bool)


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


def gallery_acceptance(rows, galleries, score_sets, missing_sets, threshold,
                       base_threshold):
    by_task = collections.defaultdict(list)
    for gallery, values, miss in zip(galleries, score_sets, missing_sets):
        by_query = collections.defaultdict(list)
        for i, (query, _, rep, pos) in enumerate(gallery):
            if pos >= 4:
                cutoff = base_threshold if miss[i] else threshold
                by_query[(query, rep)].append(bool(values[i] >= cutoff))
        for (query, _), accepted in by_query.items():
            by_task[rows[query]['task']].append(float(any(accepted)))
    return float(np.mean([np.mean(values) for values in by_task.values()])) if by_task else 0.0


def guarded_threshold(rows, labels, scores, missing, base_scores, base_threshold,
                      galleries, gallery_scores, gallery_missing,
                      baseline_gallery_scores):
    """Maximize pair recall under an inner-fold FMR and no-match constraint."""
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    missing = np.asarray(missing, dtype=bool)
    base_scores = np.asarray(base_scores, dtype=float)
    fallback_pred = base_scores >= base_threshold
    baseline_accept = gallery_acceptance(rows, galleries, baseline_gallery_scores,
                                         [np.zeros(len(x), dtype=bool) for x in baseline_gallery_scores],
                                         base_threshold, base_threshold)

    candidate_scores = np.unique(scores[~missing])
    thresholds = np.r_[np.inf, candidate_scores]
    best = None
    for threshold in thresholds:
        pred = scores >= threshold
        pred[missing] = fallback_pred[missing]
        fmr = float(pred[labels == 0].mean())
        fsr = float(1.0 - pred[labels == 1].mean())
        acceptance = gallery_acceptance(rows, galleries, gallery_scores,
                                        gallery_missing, threshold, base_threshold)
        if fmr <= 0.10 + 1e-12 and acceptance <= baseline_accept + 1e-12:
            rank = (fsr, acceptance, -float(threshold))
            if best is None or rank < best[0]:
                best = (rank, float(threshold), fmr, fsr, acceptance)
    if best is None:
        return {'threshold': float('inf'), 'feasible': False,
                'baseline_no_match_accept': baseline_accept,
                'inner_fmr': None, 'inner_fsr': None,
                'inner_no_match_accept': None}
    return {'threshold': best[1], 'feasible': True,
            'baseline_no_match_accept': baseline_accept,
            'inner_fmr': best[2], 'inner_fsr': best[3],
            'inner_no_match_accept': best[4]}


def evaluate(dataset, out, repetitions):
    rows, tasks, folds = core.base.build_cth() if dataset == 'cth' else core.base.build_ait()
    minimum = 2 if dataset == 'cth' else 4
    candidates = ['', 'B', 'S', 'BS'] if dataset == 'cth' else ['', 'B', 'S', 'T', 'BS', 'BT', 'ST', 'BST']
    records, selections, guarded_calibrations = [], [], []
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
                ve, vb, vm, _ = fmap(val_pairs)
                ge, gb, gm, _ = fmap(gpairs)
                y = np.asarray([p[2] for p in fit_pairs])
                vy = np.asarray([p[2] for p in val_pairs])
                w = core.weights_for(rows, fit_pairs)
                base_gallery = core.model_scores('xgb', e, y, ge, w)
                base_val = core.model_scores('xgb', e, y, ve, w)
                for arm in candidates:
                    x, gx, vx = assemble(e, b, arm), assemble(ge, gb, arm), assemble(ve, vb, arm)
                    gs = base_gallery if not arm else core.model_scores('xgb', x, y, gx, w)
                    vs = base_val if not arm else core.model_scores('xgb', x, y, vx, w)
                    gmissing = missing_for(gm, arm, len(ge))
                    vmissing = missing_for(vm, arm, len(ve))
                    inner_scores[arm].append(credit(rows, gallery, gs, base_gallery, gmissing, target))
                    calibration.append((inner_fold, arm, vy, vs, vmissing, base_val,
                                        gallery, gs, gmissing, base_gallery))
            averaged = {arm: float(np.mean(values)) for arm, values in inner_scores.items()}
            selected = max(candidates, key=lambda arm: (round(averaged[arm], 12), -len(arm), arm == ''))
            selections.append({'fold': fold, 'target': target, 'inner_hit1': averaged, 'selected': selected or 'E'})
            pairs = core.pairs(rows, train, target)
            y = np.asarray([p[2] for p in pairs])
            weights = core.weights_for(rows, pairs)
            fmap = core.make_features(rows, train, minimum)
            e, blocks, _, _ = fmap(pairs)
            te, tb, tm, _ = fmap(outer_pairs)
            baseline = core.model_scores('xgb', e, y, te, weights)
            # Keep the pre-existing threshold calibration unchanged for the
            # original arms; the guarded threshold below is a separate arm.
            base_parts = [item[5] for item in calibration if item[1] == '']
            label_parts = [item[2] for item in calibration if item[1] == '']
            labels = np.concatenate(label_parts)
            base_oof = np.concatenate(base_parts)
            base_threshold = core.base.threshold(labels, base_oof)
            full = 'BS' if dataset == 'cth' else 'BST'
            for name, arm in [('E', ''), ('full', full), ('selected', selected)]:
                score = baseline if not arm else core.model_scores('xgb', assemble(e, blocks, arm), y, assemble(te, tb, arm), weights)
                missing = missing_for(tm, arm, len(te))
                score = np.where(missing, baseline, score)
                if arm:
                    selected_parts = [item[3] for item in calibration if item[1] == arm]
                    selected_missing = [item[4] for item in calibration if item[1] == arm]
                    try:
                        threshold = core.base.threshold(labels, np.concatenate(selected_parts),
                                                        np.concatenate(selected_missing), base_oof >= base_threshold)
                    except ValueError:
                        threshold = float('inf')
                else:
                    threshold = base_threshold
                guarded_info = None
                if name == 'selected':
                    selected_rows = [item for item in calibration if item[1] == arm]
                    guarded_info = guarded_threshold(rows,
                        np.concatenate([item[2] for item in selected_rows]),
                        np.concatenate([item[3] for item in selected_rows]),
                        np.concatenate([item[4] for item in selected_rows]),
                        base_oof, base_threshold,
                        [item[6] for item in selected_rows],
                        [item[7] for item in selected_rows],
                        [item[8] for item in selected_rows],
                        [item[9] for item in selected_rows])
                    guarded_calibrations.append({'dataset': dataset, 'fold': fold,
                                                 'target': target, 'selected': arm or 'E',
                                                 **guarded_info})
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
                    if name == 'selected' and guarded_info is not None:
                        guarded_cutoff = (base_threshold if missing[j]
                                          else guarded_info['threshold'])
                        records.append({'dataset': dataset, 'fold': fold, 'target': target,
                                        'learner': 'xgb', 'arm': 'selected_guarded',
                                        'query_id': rows[a]['id'], 'candidate_id': rows[b]['id'],
                                        'query_task': rows[a]['task'], 'candidate_task': rows[b]['task'],
                                        'query_mode': rows[a]['mode'], 'candidate_mode': rows[b]['mode'],
                                        'replicate': rep, 'position': pos,
                                        'same_task': int(same), 'label': label,
                                        'score': float(score[j]),
                                        'baseline_score': float(baseline[j]),
                                        'threshold': float(guarded_cutoff),
                                        'predicted_link': int(score[j] >= guarded_cutoff),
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
        'guarded_thresholds': guarded_calibrations,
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
