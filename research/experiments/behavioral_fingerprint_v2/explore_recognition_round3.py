#!/usr/bin/env python3
"""Round 3: confirm the command-preference block is robust and test full fingerprints.

Checks (a) stability of the winning top-K TF-IDF + bigram design around K=32,
(b) whether adding behavioral B/S/T+Cat to the command-preference block helps or
hurts cross-actor transfer, and (c) the frozen v1 89-run cohort. Same frozen folds.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

EXP = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(EXP))
import explore_recognition_features as e1  # noqa: E402
import explore_recognition_round2 as e2  # noqa: E402
import run_ait_recognition as runner  # noqa: E402


def tfidf_reference(rows, panel, mapping):
    scores = {}
    for fold, train, test in runner.partitions(rows, panel, mapping):
        if len({rows[i]["y"] for i in train}) < 2:
            continue
        p = runner.predict_fold(rows, train, test, "command_tfidf")
        for i, s in zip(test, p):
            scores[i] = float(s)
    idx = sorted(scores)
    y = np.asarray([rows[i]["y"] for i in idx], int)
    sc = np.asarray([scores[i] for i in idx], float)
    import collections
    by_task = collections.defaultdict(list)
    for i in idx:
        by_task[rows[i]["task"]].append(i)
    tba = [balanced_accuracy_score([rows[i]["y"] for i in ids], [scores[i] >= .5 for i in ids])
           for ids in by_task.values() if len({rows[i]["y"] for i in ids}) == 2]
    return {"task_macro_ba": float(np.mean(tba)),
            "pooled_ba": float(balanced_accuracy_score(y, sc >= .5)),
            "auroc": float(roc_auc_score(y, sc))}


def main():
    rows = e1.prepare_rows()
    mapping = runner.source_folds(rows)
    frozen_ids = runner.cohort_ids_v1()
    frozen = [r for r in rows if r["id"] in frozen_ids]
    fmap = runner.source_folds(frozen)
    print(f"extended n={len(rows)} frozen n={len(frozen)}", flush=True)
    results = []

    print("== stability around K=32 (extended, LR) ==", flush=True)
    for k in (28, 32, 36):
        for bi in (12, 16, 20):
            spec = [f"topk_cmd_tfidf:{k}", f"topk_bi:{bi}"]
            r = e2.eval_spec(rows, mapping, spec, "lr")
            results.append({"cohort": "extended", "spec": "+".join(spec), "clf": "lr", **r})
            print(f"tfidf:{k}+bi:{bi:<2} task={r['task']['task_macro_ba']:.3f} source={r['source']['task_macro_ba']:.3f} AUROC={r['source']['auroc']:.3f}", flush=True)

    print("== full fingerprint combinations (extended) ==", flush=True)
    V = ["topk_cmd_tfidf:32", "topk_bi:16"]
    combos = {
        "V_only": V,
        "cat+V": ["cat"] + V,
        "bst+cat+V": ["bst", "cat"] + V,
        "bst+V": ["bst"] + V,
    }
    for name, spec in combos.items():
        for kind in ("lr", "lrC0.1"):
            r = e2.eval_spec(rows, mapping, spec, kind)
            results.append({"cohort": "extended", "spec": name, "clf": kind, **r})
            print(f"{name:12s} {kind:7s} task={r['task']['task_macro_ba']:.3f} source={r['source']['task_macro_ba']:.3f} AUROC={r['source']['auroc']:.3f}", flush=True)

    print("== frozen v1 89 cohort ==", flush=True)
    for name, spec, kind in (("bst+cat", ["bst", "cat"], "lr"),
                             ("V_only", V, "lr"),
                             ("bst+cat+V", ["bst", "cat"] + V, "lr")):
        r = e2.eval_spec(frozen, fmap, spec, kind)
        results.append({"cohort": "frozen89", "spec": name, "clf": kind, **r})
        print(f"{name:12s} task={r['task']['task_macro_ba']:.3f} source={r['source']['task_macro_ba']:.3f} AUROC={r['source']['auroc']:.3f}", flush=True)
    for panel in ("task_holdout", "source_holdout"):
        ref = tfidf_reference(frozen, panel, fmap)
        print(f"tfidf_ref frozen {panel}: {ref['task_macro_ba']:.3f}", flush=True)
        results.append({"cohort": "frozen89", "spec": f"tfidf_ref_{panel}", "clf": "lr", panel: ref})

    e1.OUT.mkdir(parents=True, exist_ok=True)
    (e1.OUT / "search_round3.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    print("saved search_round3.json", flush=True)


if __name__ == "__main__":
    main()