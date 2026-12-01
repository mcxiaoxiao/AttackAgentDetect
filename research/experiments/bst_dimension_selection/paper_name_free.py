"""Selected numeric B/S/T source-label ablations without named command vectors."""

from itertools import combinations
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from research.experiments.bst_dimension_selection.paper_config import (
    LEGACY_IDS, SCALAR_LEGACY_IDS, SIGNATURE_LEGACY_IDS, PAPER_OUT,
)
from research.experiments.bst_dimension_selection.run import write_json
from research.experiments.human_agent_bst_v3.run_table3_tfidf import load_pooled_prefix


def materialize(rows):
    for row in rows:
        blocks = {"B": row["relative_B"], "S": row["relative_S"],
                  "T": row["relative_BST"][len(row["relative_BS"]):]}
        for width in range(1, 4):
            for parts in combinations("BST", width):
                row["".join(parts)] = np.concatenate([blocks[b] for b in parts])


def panel(namespace, sources, label, splits, blocks):
    by_arm = {}
    for width in range(1, len(blocks) + 1):
        for parts in combinations(blocks, width):
            feature = "".join(parts)
            candidates = [(feature, kind, param)
                          for kind, param in (("LR", .1), ("LR", 1), ("trees", 3), ("trees", 5))]
            predictions = []
            for train, test, inner in splits:
                best, _, _ = namespace["select"](train, inner, candidates)
                scores = namespace["fit_score"](train, test, (feature, best["classifier"], best["parameter"]))
                for r, s in zip(test, scores):
                    if r["dataset"] == sources:
                        predictions.append({"dataset": sources, "task": r["task"], "label": r["y"],
                                            "prediction": int(s >= .5), "score": float(s)})
            by_arm[feature] = namespace["summarize_metrics"](predictions)[sources]
    print(label, flush=True)
    return by_arm


def main():
    if not PAPER_OUT:
        raise ValueError("Set ATTACKAGENT_PAPER_BST_OUT to the paper results directory")
    ns = load_pooled_prefix()
    rows = ns["rows"]
    data = ns["data"]
    materialize(rows)
    outer = ns["taskfold"](rows, 5)
    task_splits = [([r for i, r in enumerate(rows) if outer[i] != fold],
                    [r for i, r in enumerate(rows) if outer[i] == fold], "task") for fold in range(5)]
    family_splits = []
    for family in sorted({r["task"].split("/")[1] for r in data["CTH"]}):
        test = [r for r in data["CTH"] if r["task"].split("/")[1] == family]
        test_tasks = {r["task"] for r in test}
        family_splits.append(([r for r in rows if r["task"] not in test_tasks], test, "task"))
    ait = data["AIT"]
    timed_folds = {"AIT task holdout": (ns["taskfold"](ait, 5), "task"),
                   "AIT source holdout": (ns["sourcefold"](ait, 3), "source")}
    result = {"CTH task holdout": panel(ns, "CTH", "CTH task holdout", task_splits, "BS"),
              "CTH family holdout": panel(ns, "CTH", "CTH family holdout", family_splits, "BS")}
    for label, (folds, inner) in timed_folds.items():
        splits = [([r for i, r in enumerate(ait) if folds[i] != fold],
                   [r for i, r in enumerate(ait) if folds[i] == fold], inner)
                  for fold in sorted(set(folds))]
        result[label] = panel(ns, "AIT", label, splits, "BST")
    write_json(Path(PAPER_OUT) / "name_free.json", {
        "legacy_ids": LEGACY_IDS,
        "scalar_window_measurements": SCALAR_LEGACY_IDS,
        "pairwise_signature_measurements": SIGNATURE_LEGACY_IDS,
        "panels": result,
    })


if __name__ == "__main__":
    main()
