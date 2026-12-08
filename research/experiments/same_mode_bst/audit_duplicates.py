#!/usr/bin/env python3
"""Audit exact cross-task trace overlap across the frozen outer folds."""
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from research.experiments.same_mode_bst import run

OUT = ROOT / "research/results/same_mode_bst_guarded/duplicate_trace_audit.json"


def signatures(rows):
    out = {}
    for i, row in enumerate(rows):
        commands = tuple(row["commands"][:128])
        actions = tuple(row["actions"][:128])
        if commands:
            out.setdefault("commands", {})[i] = commands
        if actions and any(action is not None for action in actions):
            out.setdefault("actions", {})[i] = actions
        if commands and actions:
            out.setdefault("commands_and_actions", {})[i] = (commands, actions)
    return out


def audit(builder):
    rows, tasks, folds = builder()
    sigs = signatures(rows)
    result = {"traces": len(rows), "tasks": len(tasks), "sequence_types": {}}
    for kind, by_row in sigs.items():
        groups = defaultdict(list)
        for i, signature in by_row.items():
            groups[signature].append(i)
        cross_task_groups = [indices for indices in groups.values()
                             if len({rows[i]["task"] for i in indices}) > 1]
        per_fold = {}
        totals = Counter()
        for fold in range(3):
            train = [i for i, row in enumerate(rows) if folds[row["task"]] != fold]
            test = [i for i, row in enumerate(rows) if folds[row["task"]] == fold]
            train_index = defaultdict(list)
            for i in train:
                if i in by_row:
                    train_index[by_row[i]].append(i)
            matched_test = []
            cross_task_pairs = 0
            for i in test:
                if i not in by_row:
                    continue
                matches = [j for j in train_index.get(by_row[i], [])
                           if rows[j]["task"] != rows[i]["task"]]
                if matches:
                    matched_test.append(i)
                    cross_task_pairs += len(matches)
            counts = {
                "test_traces": len(test),
                "test_traces_with_observed_signature": sum(i in by_row for i in test),
                "heldout_traces_matching_an_exact_sequence_in_training_from_another_task": len(matched_test),
                "heldout_trace_percent": round(100 * len(matched_test) / len(test), 4) if test else 0.0,
                "cross_task_exact_trace_pairs": cross_task_pairs,
            }
            per_fold[str(fold)] = counts
            for key in ("test_traces", "test_traces_with_observed_signature",
                        "heldout_traces_matching_an_exact_sequence_in_training_from_another_task",
                        "cross_task_exact_trace_pairs"):
                totals[key] += counts[key]
        result["sequence_types"][kind] = {
            "unique_signatures": len(groups),
            "signatures_reused_across_tasks": len(cross_task_groups),
            "trace_rows_in_cross_task_groups": sum(len(indices) for indices in cross_task_groups),
            "folds": per_fold,
            "all_folds": {
                **dict(totals),
                "heldout_trace_percent": round(100 * totals[
                    "heldout_traces_matching_an_exact_sequence_in_training_from_another_task"
                ] / len(rows), 4) if rows else 0.0,
            },
        }
    return result


def main():
    output = {
        "status": "exact-sequence audit; not a near-duplicate or causal leakage test",
        "event_cap": 128,
        "signature_normalization": "ordered observed command names and mapped action labels; no semantic normalization",
        "datasets": {
            "CTH": audit(run.base.build_cth),
            "AIT": audit(run.base.build_ait),
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(output, indent=2) + "\n")
    print(OUT)


if __name__ == "__main__":
    main()
