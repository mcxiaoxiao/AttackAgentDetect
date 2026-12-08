#!/usr/bin/env python3
"""Round 2: push the command-preference block to the TF-IDF source-holdout bound.

Focuses on top-K command vocabulary (the transferable signal found in round 1),
sweeping K, adding bigrams, trying sublinear/IDF weighting, and comparing learners.
Same frozen folds and training-only fitting as round 1.
"""
from __future__ import annotations

import collections
import json
import math
import pathlib
import sys

import numpy as np

EXP = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(EXP))
import explore_recognition_features as e1  # noqa: E402
import run_ait_recognition as runner  # noqa: E402


def fit_vocab_tf(rows, train, k):
    c = collections.Counter()
    df = collections.Counter()
    for i in train:
        seq = rows[i]["commands"]
        c.update(seq)
        df.update(set(seq))
    items = sorted(c.items(), key=lambda kv: (-kv[1], str(kv[0])))
    vocab = [t for t, _ in items[:k]]
    n = len(train)
    idf = {t: math.log((1 + n) / (1 + df.get(t, 0))) + 1 for t in vocab}
    return vocab, idf


def tf_matrix(rows, indices, vocab, idf, mode):
    idx = {t: j for j, t in enumerate(vocab)}
    out = np.zeros((len(indices), len(vocab)), dtype=float)
    for r, i in enumerate(indices):
        seq = rows[i]["commands"]
        n = len(seq)
        if not n:
            continue
        for t, cnt in collections.Counter(seq).items():
            if t not in idx:
                continue
            tf = (1 + math.log(cnt)) if mode in ("sublinear", "tfidf") else cnt / n
            if mode == "tfidf":
                tf *= idf[t]
            out[r, idx[t]] = tf
    return out


_ORIG_BLOCK = e1.block_matrix


def block_matrix2(rows, train, test, block):
    if block.startswith("topk_cmd_tf:") or block.startswith("topk_cmd_tfidf:"):
        mode = "tfidf" if block.startswith("topk_cmd_tfidf:") else "sublinear"
        k = int(block.split(":")[1])
        vocab, idf = fit_vocab_tf(rows, train, k)
        return (tf_matrix(rows, train, vocab, idf, mode),
                tf_matrix(rows, test, vocab, idf, mode))
    return _ORIG_BLOCK(rows, train, test, block)


def spec_matrices2(rows, train, test, spec):
    a, b = [], []
    for block in spec:
        x, y = block_matrix2(rows, train, test, block)
        a.append(x)
        b.append(y)
    return np.hstack(a), np.hstack(b)


def eval_spec(rows, mapping, spec, kind):
    # monkeypatch the block builder used by e1.evaluate via a local closure
    orig = e1.block_matrix
    e1.block_matrix = block_matrix2
    try:
        task = e1.evaluate(rows, "task_holdout", mapping, spec, kind)
        source = e1.evaluate(rows, "source_holdout", mapping, spec, kind)
    finally:
        e1.block_matrix = orig
    return {"task": task, "source": source}


def main():
    rows = e1.prepare_rows()
    mapping = runner.source_folds(rows)
    results = []

    print("== K sweep (LR, raw frequency) ==", flush=True)
    for k in (12, 16, 20, 24, 28, 32, 40, 48):
        spec = [f"topk_cmd:{k}"]
        r = eval_spec(rows, mapping, spec, "lr")
        results.append({"spec": "+".join(spec), "clf": "lr", **r})
        print(f"topk_cmd:{k:<3} task={r['task']['task_macro_ba']:.3f} source={r['source']['task_macro_ba']:.3f} AUROC={r['source']['auroc']:.3f}", flush=True)

    print("== bigram add-on (LR) ==", flush=True)
    for spec in (["topk_cmd:32", "topk_bi:16"], ["topk_cmd:24", "topk_bi:16"],
                 ["topk_cmd:32", "topk_bi:32"], ["topk_cmd:16", "topk_bi:16"]):
        r = eval_spec(rows, mapping, spec, "lr")
        results.append({"spec": "+".join(spec), "clf": "lr", **r})
        print(f"{'+'.join(spec):28s} task={r['task']['task_macro_ba']:.3f} source={r['source']['task_macro_ba']:.3f} AUROC={r['source']['auroc']:.3f}", flush=True)

    print("== weighting variants (LR) ==", flush=True)
    for spec in (["topk_cmd_tf:32"], ["topk_cmd_tfidf:32"], ["topk_cmd_tfidf:48"],
                 ["topk_cmd_tfidf:64"], ["topk_cmd_tfidf:32", "topk_bi:16"]):
        r = eval_spec(rows, mapping, spec, "lr")
        results.append({"spec": "+".join(spec), "clf": "lr", **r})
        print(f"{'+'.join(spec):28s} task={r['task']['task_macro_ba']:.3f} source={r['source']['task_macro_ba']:.3f} AUROC={r['source']['auroc']:.3f}", flush=True)

    print("== classifier comparison on topk_cmd:32 ==", flush=True)
    for kind in ("lrC0.1", "lrC10", "svm", "xgb", "et", "hgb"):
        r = eval_spec(rows, mapping, ["topk_cmd:32"], kind)
        results.append({"spec": "topk_cmd:32", "clf": kind, **r})
        print(f"topk_cmd:32 {kind:8s} task={r['task']['task_macro_ba']:.3f} source={r['source']['task_macro_ba']:.3f} AUROC={r['source']['auroc']:.3f}", flush=True)

    e1.OUT.mkdir(parents=True, exist_ok=True)
    (e1.OUT / "search_round2.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    best = max(results, key=lambda r: r["source"]["task_macro_ba"])
    print("BEST source:", best["spec"], best["clf"], round(best["source"]["task_macro_ba"], 4), flush=True)


if __name__ == "__main__":
    main()