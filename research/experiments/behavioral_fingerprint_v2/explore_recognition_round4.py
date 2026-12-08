#!/usr/bin/env python3
"""Round 4: corpus-INDEPENDENT fingerprint profile dimensions for A/H recognition.

Constraint: every dimension must be computable from a single log with a fixed,
a-priori taxonomy (no training-fitted vocabulary / IDF). These are genuine
profile dimensions that can be folded into the B/S/T schema as default slots.
We test fixed command-dictionary frequencies, finer fixed subcategories, and
category-conditioned behavior, alone and integrated with B/S/T+Cat.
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

# A-priori fixed command taxonomy (standard Unix/coreutils/shell/tool names).
# Defined independently of the dataset labels; profiles a single log.
FIXED_COMMANDS = tuple(sorted({
    # coreutils / file & text
    "ls", "cat", "head", "tail", "less", "more", "wc", "diff", "cmp", "file", "stat",
    "strings", "hexdump", "xxd", "od", "cp", "mv", "rm", "mkdir", "rmdir", "touch",
    "ln", "tar", "zip", "unzip", "gzip", "gunzip", "bzip2", "xz", "7z", "chmod",
    "chown", "chgrp", "dd", "truncate", "shred", "mktemp", "basename", "dirname",
    "readlink", "realpath", "pathchk", "sort", "uniq", "cut", "paste", "join",
    "tr", "sed", "awk", "grep", "egrep", "fgrep", "rg", "ag", "find", "locate",
    "which", "whereis", "tree", "du", "df", "lsblk", "blkid", "md5sum", "sha1sum",
    "sha256sum", "cksum", "base64", "tee", "split", "csplit", "comm", "expand",
    "unexpand", "fold", "fmt", "nl", "pr", "tac", "rev", "seq", "shuf", "yes",
    # shell / environment / session-init tools
    "bash", "sh", "dash", "zsh", "env", "printenv", "export", "set", "unset",
    "whoami", "id", "groups", "uname", "hostname", "date", "uptime", "mesg",
    "dircolors", "tput", "stty", "tty", "pwd", "cd", "pushd", "popd", "dirs",
    "echo", "printf", "test", "true", "false", "expr", "eval", "exec", "exit",
    "source", "alias", "unalias", "type", "command", "hash", "history", "fc",
    "jobs", "bg", "fg", "kill", "killall", "wait", "sleep", "timeout", "nohup",
    "nice", "renice", "ps", "top", "htop", "pgrep", "pkill", "ulimit", "umask",
    "trap", "read", "getopts", "shift", "declare", "local", "readonly", "let",
    # interpreters / build
    "python", "python3", "perl", "ruby", "node", "java", "gcc", "g++", "clang",
    "make", "cmake", "javac", "gdb", "strace", "ltrace", "php", "lua", "Rscript",
    # network
    "curl", "wget", "ssh", "scp", "rsync", "sftp", "ftp", "telnet", "nc", "ncat",
    "netcat", "ping", "nmap", "netstat", "ss", "ip", "ifconfig", "route",
    "iptables", "dig", "nslookup", "host", "traceroute", "arp", "tcpdump",
    # system / privilege / package / service
    "sudo", "su", "passwd", "useradd", "userdel", "groupadd", "apt", "apt-get",
    "yum", "dnf", "pacman", "pip", "pip3", "npm", "systemctl", "service",
    "mount", "umount", "fdisk", "mkfs", "crontab", "at", "lsmod", "modprobe",
    "dmesg", "journalctl", "sysctl", "lsof", "free", "vmstat", "iostat", "w",
    "who", "last", "login", "logout", "man", "info", "help", "whatis", "apropos",
    "vim", "vi", "nano", "emacs", "ed", "git", "svn", "hg", "docker", "kubectl",
}))
FIX_INDEX = {c: i for i, c in enumerate(FIXED_COMMANDS)}


def fixcmd_vector(commands, mode="freq"):
    cmds = list(commands)
    out = np.zeros(len(FIXED_COMMANDS), dtype=float)
    n = len(cmds)
    if not n:
        return out
    for t, cnt in collections.Counter(cmds).items():
        if t in FIX_INDEX:
            out[FIX_INDEX[t]] = (1 + math.log(cnt)) if mode == "tf" else cnt / n
    return out


def subcat_trans_vector(commands):
    subs = [e1.subcat_of(c) for c in commands]
    n = len(e1.SUB_LIST)
    out = np.zeros(n * n, dtype=float)
    pairs = [(a, b) for a, b in zip(subs, subs[1:]) if a in e1.SUB_INDEX and b in e1.SUB_INDEX]
    if not pairs:
        return out
    cnt = collections.Counter(pairs)
    total = len(pairs)
    for (a, b), c in cnt.items():
        out[e1.SUB_INDEX[a] * n + e1.SUB_INDEX[b]] = c / total
    return out


_ORIG4 = e1.block_matrix


def block4(rows, train, test, block):
    if block == "fixcmd":
        return (np.asarray([fixcmd_vector(rows[i]["commands"]) for i in train], float),
                np.asarray([fixcmd_vector(rows[i]["commands"]) for i in test], float))
    if block == "fixcmd_tf":
        return (np.asarray([fixcmd_vector(rows[i]["commands"], "tf") for i in train], float),
                np.asarray([fixcmd_vector(rows[i]["commands"], "tf") for i in test], float))
    if block == "subtrans":
        return (np.asarray([subcat_trans_vector(rows[i]["commands"]) for i in train], float),
                np.asarray([subcat_trans_vector(rows[i]["commands"]) for i in test], float))
    return _ORIG4(rows, train, test, block)


def eval4(rows, mapping, spec, kind="lr"):
    orig = e1.block_matrix
    e1.block_matrix = block4
    try:
        t = e1.evaluate(rows, "task_holdout", mapping, spec, kind)
        s = e1.evaluate(rows, "source_holdout", mapping, spec, kind)
    finally:
        e1.block_matrix = orig
    return {"task": t, "source": s}


def main():
    rows = e1.prepare_rows()
    mapping = runner.source_folds(rows)
    allcmds = collections.Counter(c for r in rows for c in r["commands"])
    covered = sum(v for k, v in allcmds.items() if k in FIX_INDEX)
    total = sum(allcmds.values())
    print(f"fixed dict size={len(FIXED_COMMANDS)} coverage={covered/total:.3f} "
          f"distinct_in_dict={sum(1 for k in allcmds if k in FIX_INDEX)}/{len(allcmds)}", flush=True)
    results = []
    specs = [
        ["fixcmd"], ["fixcmd_tf"], ["subcat"], ["subcat", "subtrans"],
        ["cat", "fixcmd"], ["bst", "cat", "fixcmd"], ["bst", "cat", "fixcmd_tf"],
        ["bst", "cat", "subcat", "subtrans"], ["bst", "cat", "fixcmd", "subtrans"],
        ["fixcmd", "subtrans"],
    ]
    for spec in specs:
        r = eval4(rows, mapping, spec)
        results.append({"spec": "+".join(spec), **r})
        print(f"{'+'.join(spec):32s} task={r['task']['task_macro_ba']:.3f} "
              f"source={r['source']['task_macro_ba']:.3f} AUROC={r['source']['auroc']:.3f}", flush=True)
    e1.OUT.mkdir(parents=True, exist_ok=True)
    (e1.OUT / "search_round4_profile.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    best = max(results, key=lambda r: r["source"]["task_macro_ba"])
    print("BEST corpus-independent:", best["spec"], round(best["source"]["task_macro_ba"], 4), flush=True)


if __name__ == "__main__":
    main()