#!/usr/bin/env python3
"""Round 5: corpus-independent command profile with a-priori canonicalization.

Adds (a) a fixed variant/version canonicalization (standard Unix naming knowledge,
not label-fitted) and (b) a broader a-priori standard-command taxonomy, then
re-tests the fixed command-profile dimension. All dimensions remain computable
from a single log with a fixed taxonomy.
"""
from __future__ import annotations

import collections
import json
import math
import pathlib
import re
import sys

import numpy as np

EXP = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(EXP))
import explore_recognition_features as e1  # noqa: E402
import explore_recognition_round4 as e4  # noqa: E402
import run_ait_recognition as runner  # noqa: E402

# Additional standard Linux utilities (a-priori taxonomy expansion).
EXTRA = tuple(sorted({
    "tmux", "screen", "clear", "reset", "locale", "localectl", "dpkg", "rpm",
    "bc", "getopt", "getent", "usermod", "runuser", "loadkeys", "snap", "redis-cli",
    "mysql", "mariadb", "apache2", "httpd", "nginx", "php", "systemd",
    "systemd-tty-ask-password-agent", "utempter", "run-parts", "nologin",
    "pkttyagent", "polkit-agent-helper-1", "dpkg-query", "lsattr", "chattr",
    "gettext", "envsubst", "mysqladmin", "mariadb-admin", "locale-check",
    "x86_64-linux-gnu-strings", "vim.basic", "gawk", "mawk", "php8.3", "python3.12",
}))
FIX5 = tuple(sorted(set(e4.FIXED_COMMANDS) | set(EXTRA)))
FIX5_INDEX = {c: i for i, c in enumerate(FIX5)}

VARIANT_MAP = {
    "vim.basic": "vim", "vi.basic": "vi", "gawk": "awk", "mawk": "awk",
    "mariadb": "mysql", "mariadb-admin": "mysqladmin", "apache2": "apache2",
    "httpd": "apache2", "locale-check": "locale", "dpkg-query": "dpkg",
    "systemd-tty-ask-password-agent": "systemd", "x86_64-linux-gnu-strings": "strings",
}


def canonicalize(cmd):
    c = str(cmd).lower()
    c = VARIANT_MAP.get(c, c)
    c = re.sub(r"^x86_64-linux-gnu-", "", c)
    c = re.sub(r"\d+(\.\d+)*$", "", c)  # strip trailing version (php8.3->php, python3.12->python)
    c = VARIANT_MAP.get(c, c)
    return c


def fix5_vector(commands, mode="tf"):
    cmds = [canonicalize(c) for c in commands]
    out = np.zeros(len(FIX5), dtype=float)
    n = len(cmds)
    if not n:
        return out
    for t, cnt in collections.Counter(cmds).items():
        if t in FIX5_INDEX:
            out[FIX5_INDEX[t]] = (1 + math.log(cnt)) if mode == "tf" else cnt / n
    return out


def block5(rows, train, test, block):
    if block in ("fix5", "fix5_tf", "fix5_freq"):
        mode = "freq" if block == "fix5_freq" else "tf"
        return (np.asarray([fix5_vector(rows[i]["commands"], mode) for i in train], float),
                np.asarray([fix5_vector(rows[i]["commands"], mode) for i in test], float))
    return e4.block4(rows, train, test, block)


def eval5(rows, mapping, spec, kind="lr"):
    orig = e1.block_matrix
    e1.block_matrix = block5
    try:
        t = e1.evaluate(rows, "task_holdout", mapping, spec, kind)
        s = e1.evaluate(rows, "source_holdout", mapping, spec, kind)
    finally:
        e1.block_matrix = orig
    return {"task": t, "source": s}


def main():
    rows = e1.prepare_rows()
    mapping = runner.source_folds(rows)
    cnt = collections.Counter(c for r in rows for c in r["commands"])
    canon = collections.Counter(canonicalize(c) for r in rows for c in r["commands"])
    covered = sum(v for k, v in canon.items() if k in FIX5_INDEX)
    print(f"fix5 size={len(FIX5)} canonical_coverage={covered/sum(canon.values()):.3f} "
          f"distinct_covered={sum(1 for k in canon if k in FIX5_INDEX)}/{len(canon)}", flush=True)
    results = []
    for spec in (["fix5_tf"], ["fix5_freq"], ["fix5"], ["cat", "fix5_tf"],
                 ["bst", "cat", "fix5_tf"], ["fix5_tf", "subtrans"],
                 ["bst", "fix5_tf"], ["cat", "subcat", "fix5_tf"]):
        for kind in ("lr", "lrC0.1"):
            r = eval5(rows, mapping, spec, kind)
            results.append({"spec": "+".join(spec), "clf": kind, **r})
            print(f"{'+'.join(spec):26s} {kind:7s} task={r['task']['task_macro_ba']:.3f} "
                  f"source={r['source']['task_macro_ba']:.3f} AUROC={r['source']['auroc']:.3f}", flush=True)
    e1.OUT.mkdir(parents=True, exist_ok=True)
    (e1.OUT / "search_round5_profile.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    best = max(results, key=lambda r: r["source"]["task_macro_ba"])
    print("BEST:", best["spec"], best["clf"], round(best["source"]["task_macro_ba"], 4), flush=True)


if __name__ == "__main__":
    main()