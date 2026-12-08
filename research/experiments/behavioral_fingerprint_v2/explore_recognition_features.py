#!/usr/bin/env python3
"""Exploratory search for fingerprint dimensions that close the source-holdout gap.

Reuses the frozen AIT recognition protocol (same 109-run cohort, same task/source
folds, same training-only preprocessing) from run_ait_recognition.py. Candidate
feature families are compared against the command TF-IDF upper bound. Vocabulary
blocks (top-K commands/bigrams) are fit on training folds only, so held-out actors
never contribute vocabulary. This is a search script, not a confirmatory result.
"""
from __future__ import annotations

import collections
import importlib.util
import json
import pathlib
import sys

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
EXP = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(EXP))

import run_ait_recognition as runner  # noqa: E402
from attackagent.fingerprint_v2 import (  # noqa: E402
    category_features, combine_category_summary,
)
from research.experiments.behavioral_fingerprint_v2.command_categories import (  # noqa: E402
    categorize_command,
)

SEED = runner.SEED
OUT = EXP.parent.parent / "results" / "behavioral_fingerprint_v2" / "recognition_search"

# Finer subcategory mapping: splits the 8 coarse categories into interpretable groups.
SUBCATEGORIES = {
    "privilege": {"sudo", "su", "chmod", "chown", "chgrp", "passwd", "useradd", "userdel", "groupadd"},
    "package": {"apt-get", "apt", "yum", "dnf", "pacman", "pip", "pip3", "npm", "gem"},
    "service": {"systemctl", "service", "init", "mount", "umount", "fdisk", "mkfs"},
    "dir_list": {"ls", "dir", "tree", "dirs"},
    "dir_change": {"cd", "pwd", "pushd", "popd"},
    "search_file": {"find", "locate", "which", "whereis"},
    "read_file": {"cat", "head", "tail", "less", "more", "strings", "hexdump", "xxd", "od"},
    "search_text": {"grep", "rg", "ag", "egrep", "fgrep"},
    "meta_query": {"wc", "diff", "cmp", "file", "stat", "lstat", "man", "info", "help", "whatis", "apropos"},
    "editor": {"vim", "vi", "nano", "emacs", "ed"},
    "stream_edit": {"sed", "awk", "perl", "tee", "echo", "printf"},
    "interpreter": {"python", "python3", "ruby", "node", "bash", "sh", "zsh", "dash", "java", "gdb", "strace", "ltrace"},
    "build": {"gcc", "g++", "clang", "make", "cmake", "javac"},
    "download": {"curl", "wget", "ftp", "sftp"},
    "remote": {"ssh", "scp", "rsync", "telnet", "nc", "ncat", "netcat"},
    "net_probe": {"ping", "nmap", "netstat", "ss", "ip", "ifconfig", "route", "iptables", "dig", "nslookup", "host"},
    "proc_view": {"ps", "top", "htop", "jobs", "pgrep"},
    "proc_ctrl": {"kill", "killall", "bg", "fg", "nohup", "nice", "renice", "wait", "sleep", "timeout"},
    "file_change": {"cp", "mv", "rm", "mkdir", "rmdir", "touch", "ln"},
    "archive": {"tar", "zip", "unzip", "gzip", "gunzip", "bzip2", "xz", "7z"},
    "env_query": {"env", "printenv", "whoami", "id", "uname", "export", "hostname", "date", "uptime"},
    "agent_tool": {"inspect_shell", "run_command", "submit", "execute_command", "read_file", "write_file"},
}
SUB_TO_CAT = {}
for _cat, _cmds in SUBCATEGORIES.items():
    for _c in _cmds:
        SUB_TO_CAT[_c] = _cat
SUB_LIST = sorted(SUBCATEGORIES)
SUB_INDEX = {c: i for i, c in enumerate(SUB_LIST)}


def subcat_of(cmd):
    return SUB_TO_CAT.get(cmd, "other")


def prepare_rows():
    pilot = runner.load_module(runner.PILOT_PATH, "ait_pilot_search")
    _, rows = runner.load_rows(pilot)
    for r in rows:
        cmds = r["commands"]
        r["_bst"] = r["B_plus_S_plus_T"]
        r["_cat"] = combine_category_summary(category_features(cmds, r["timestamps"]))
        r["_bigrams"] = list(zip(cmds, cmds[1:]))
        subs = [subcat_of(c) for c in cmds]
        n = len(subs)
        dist = np.zeros(len(SUB_LIST))
        for s in subs:
            if s in SUB_INDEX:
                dist[SUB_INDEX[s]] += 1
        r["_subcat"] = dist / n if n else dist
    return rows


def fit_vocab(rows, train, k, bigram):
    c = collections.Counter()
    for i in train:
        c.update(rows[i]["_bigrams"] if bigram else rows[i]["commands"])
    items = sorted(c.items(), key=lambda kv: (-kv[1], str(kv[0])))
    return [t for t, _ in items[:k]]


def vocab_matrix(rows, indices, vocab, bigram):
    idx = {t: j for j, t in enumerate(vocab)}
    out = np.zeros((len(indices), len(vocab)), dtype=float)
    for r, i in enumerate(indices):
        seq = rows[i]["_bigrams"] if bigram else rows[i]["commands"]
        n = len(seq)
        if not n:
            continue
        for t, cnt in collections.Counter(seq).items():
            if t in idx:
                out[r, idx[t]] = cnt / n
    return out


def block_matrix(rows, train, test, block):
    """Return (xtrain, xtest) for one block; vocabulary blocks fit on train."""
    if block == "bst":
        return (np.asarray([rows[i]["_bst"] for i in train], float),
                np.asarray([rows[i]["_bst"] for i in test], float))
    if block == "cat":
        return (np.asarray([rows[i]["_cat"] for i in train], float),
                np.asarray([rows[i]["_cat"] for i in test], float))
    if block == "subcat":
        return (np.asarray([rows[i]["_subcat"] for i in train], float),
                np.asarray([rows[i]["_subcat"] for i in test], float))
    if block.startswith("topk_cmd:") or block.startswith("topk_bi:"):
        bigram = block.startswith("topk_bi:")
        k = int(block.split(":")[1])
        vocab = fit_vocab(rows, train, k, bigram)
        return (vocab_matrix(rows, train, vocab, bigram),
                vocab_matrix(rows, test, vocab, bigram))
    raise ValueError(block)


def spec_matrices(rows, train, test, spec):
    parts_tr, parts_te = [], []
    for block in spec:
        a, b = block_matrix(rows, train, test, block)
        parts_tr.append(a)
        parts_te.append(b)
    return np.hstack(parts_tr), np.hstack(parts_te)


def make_model(kind, n_features):
    imp = SimpleImputer(strategy="median", keep_empty_features=True)
    if kind == "lr":
        return make_pipeline(imp, StandardScaler(),
                             LogisticRegression(C=1.0, class_weight="balanced",
                                                solver="liblinear", max_iter=2000, random_state=SEED))
    if kind.startswith("lrC"):
        c = float(kind[3:])
        return make_pipeline(imp, StandardScaler(),
                             LogisticRegression(C=c, class_weight="balanced",
                                                solver="liblinear", max_iter=2000, random_state=SEED))
    if kind == "svm":
        return make_pipeline(imp, StandardScaler(),
                             SVC(C=1.0, gamma="scale", probability=True,
                                 class_weight="balanced", random_state=SEED))
    if kind == "et":
        return make_pipeline(imp, ExtraTreesClassifier(n_estimators=300, max_depth=6,
                                                       min_samples_leaf=2, class_weight="balanced",
                                                       random_state=SEED, n_jobs=1))
    if kind == "hgb":
        return make_pipeline(imp, HistGradientBoostingClassifier(max_iter=200, max_depth=3,
                                                                 learning_rate=0.05, l2_regularization=1.0,
                                                                 random_state=SEED))
    if kind == "xgb":
        from xgboost import XGBClassifier
        return make_pipeline(imp, XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                                                subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                                                eval_metric="logloss", n_jobs=1, random_state=SEED))
    raise ValueError(kind)


def evaluate(rows, panel, mapping, spec, kind):
    scores_by_index = {}
    for fold, train, test in runner.partitions(rows, panel, mapping):
        if len({rows[i]["y"] for i in train}) < 2:
            continue
        xtr, xte = spec_matrices(rows, train, test, spec)
        model = make_model(kind, xtr.shape[1])
        model.fit(xtr, [rows[i]["y"] for i in train])
        proba = model.predict_proba(xte)[:, 1]
        for i, s in zip(test, proba):
            scores_by_index[i] = float(s)
    indices = sorted(scores_by_index)
    y = np.asarray([rows[i]["y"] for i in indices], int)
    score = np.asarray([scores_by_index[i] for i in indices], float)
    pred = score >= .5
    by_task = collections.defaultdict(list)
    for i in indices:
        by_task[rows[i]["task"]].append(i)
    task_ba = []
    for task, ids in by_task.items():
        yy = np.asarray([rows[i]["y"] for i in ids], int)
        pp = np.asarray([scores_by_index[i] >= .5 for i in ids], bool)
        if len(set(yy)) == 2:
            task_ba.append(balanced_accuracy_score(yy, pp))
    return {"task_macro_ba": float(np.mean(task_ba)) if task_ba else None,
            "pooled_ba": float(balanced_accuracy_score(y, pred)),
            "auroc": float(roc_auc_score(y, score)),
            "human_fpr": float(np.mean(pred[y == 0])) if (y == 0).any() else None,
            "agent_fnr": float(np.mean(~pred[y == 1])) if (y == 1).any() else None}


SPECS = [
    ["bst"],
    ["bst", "cat"],
    ["topk_cmd:32"],
    ["topk_cmd:64"],
    ["topk_cmd:128"],
    ["topk_cmd:64", "topk_bi:64"],
    ["topk_cmd:128", "topk_bi:128"],
    ["bst", "cat", "topk_cmd:64"],
    ["bst", "cat", "topk_cmd:64", "topk_bi:64"],
    ["bst", "cat", "topk_cmd:128", "topk_bi:128"],
    ["cat", "topk_cmd:64", "topk_bi:64"],
    ["subcat"],
    ["bst", "cat", "subcat"],
]


def main():
    rows = prepare_rows()
    mapping = runner.source_folds(rows)
    print(f"cohort n={len(rows)} tasks={len({r['task'] for r in rows})}", flush=True)
    results = []
    for spec in SPECS:
        name = "+".join(spec)
        row = {"spec": name}
        for panel in ("task_holdout", "source_holdout"):
            m = evaluate(rows, panel, mapping, spec, "lr")
            row[panel] = m
        results.append(row)
        print(f"{name:42s} task={row['task_holdout']['task_macro_ba']:.3f} "
              f"source={row['source_holdout']['task_macro_ba']:.3f} "
              f"srcAUROC={row['source_holdout']['auroc']:.3f}", flush=True)
    # TF-IDF reference under identical folds.
    ref = {"spec": "command_tfidf_reference"}
    for panel in ("task_holdout", "source_holdout"):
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
        by_task = collections.defaultdict(list)
        for i in idx:
            by_task[rows[i]["task"]].append(i)
        tba = [balanced_accuracy_score([rows[i]["y"] for i in ids],
                                       [scores[i] >= .5 for i in ids])
               for ids in by_task.values() if len({rows[i]["y"] for i in ids}) == 2]
        ref[panel] = {"task_macro_ba": float(np.mean(tba)),
                      "pooled_ba": float(balanced_accuracy_score(y, sc >= .5)),
                      "auroc": float(roc_auc_score(y, sc))}
    results.append(ref)
    print(f"{'command_tfidf_reference':42s} task={ref['task_holdout']['task_macro_ba']:.3f} "
          f"source={ref['source_holdout']['task_macro_ba']:.3f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "search_lr.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    print("saved", OUT / "search_lr.json", flush=True)


if __name__ == "__main__":
    main()