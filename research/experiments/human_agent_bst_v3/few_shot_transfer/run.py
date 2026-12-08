#!/usr/bin/env python3
"""Few-shot target-task adaptation; see protocol.md."""
from pathlib import Path
import collections, csv, gzip, hashlib, io, json, math, re, shlex, sys, zipfile

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from attackagent.fingerprint_v2 import (  # noqa: E402
    command_composition_profile,
    fingerprint_matrix,
    summarize as fingerprint_summarize,
)
from attackagent.traces import ATOM_GROUP, ASSIGNMENT, WRAPPERS, command_heads, terminal_lines  # noqa: E402
from research.experiments.behavioral_fingerprint_v2.command_categories import (  # noqa: E402
    CATEGORY_LIST,
    categorize_sequence,
)
from research.experiments.log_fingerprint_pilot_v1.run import load_runs  # noqa: E402
from research.experiments.overnight_fingerprint_v1.run import load_corpus  # noqa: E402
from research.scripts.build_behavior_corpus_v1 import shell_inputs  # noqa: E402

SEED = 20261123  # match the source-selected classifier's original random seed
REPEATS = 100
OUT = ROOT / "research/results/human_agent_bst_v3/few_shot_transfer"
OUT.mkdir(parents=True, exist_ok=True)


def entropy(values):
    counts = collections.Counter(values)
    n = len(values)
    return -sum((v / n) * math.log2(v / n) for v in counts.values()) if n else np.nan


def relative_block(commands):
    """Reproduce the numeric relative B/S arm used by the pooled experiment."""
    n = len(commands)
    counts = collections.Counter(commands)
    actions = [ATOM_GROUP.get(v) for v in commands]
    known = [v for v in actions if v is not None]
    action_counts = collections.Counter(known)
    repeated = [commands[i] == commands[i - 1] for i in range(1, n)]
    lag2 = [commands[i] == commands[i - 2] for i in range(2, n)]
    aba = [commands[i] == commands[i - 2] and commands[i] != commands[i - 1]
           for i in range(2, n)]
    gaps, latest, novelty = [], {}, []
    for i, command in enumerate(commands):
        novelty.append(command not in latest)
        if command in latest:
            gaps.append((i - latest[command]) / max(1, n - 1))
        latest[command] = i
    runs, run, previous = [], 0, None
    for command in commands:
        run = run + 1 if command == previous else 1
        if command != previous and previous is not None:
            runs.append(last_run)
        previous, last_run = command, run
    if n:
        runs.append(last_run)
    b = [len(counts) / n, entropy(commands) / math.log2(n) if n > 1 else np.nan,
         max(counts.values()) / n, sum(v == 1 for v in counts.values()) / max(1, len(counts)),
         sum(v * v for v in counts.values()) / (n * n),
         len(action_counts) / len(known) if known else np.nan,
         entropy(known) / math.log2(len(known)) if len(known) > 1 else np.nan,
         max(action_counts.values()) / len(known) if known else np.nan,
         np.mean(repeated) if repeated else np.nan, max(runs) / n if runs else np.nan]
    valid_action_pairs = [(actions[i - 1], actions[i]) for i in range(1, n)
                          if actions[i - 1] is not None and actions[i] is not None]
    s = [np.mean(novelty), np.mean(novelty[:max(1, (n + 1) // 2)]),
         np.mean(novelty[n // 2:]), float(np.median(gaps)) if gaps else np.nan,
         float(np.mean(gaps)) if gaps else np.nan, np.mean(lag2) if lag2 else np.nan,
         np.mean(aba) if aba else np.nan,
         np.mean([actions[i] != actions[i - 1] for i in range(1, n)
                  if actions[i] is not None and actions[i - 1] is not None])
         if any(actions[i] is not None and actions[i - 1] is not None for i in range(1, n)) else np.nan,
         len(set(zip(commands, commands[1:]))) / (n - 1) if n > 1 else np.nan,
         entropy(valid_action_pairs) / math.log2(len(valid_action_pairs))
         if len(valid_action_pairs) > 1 else np.nan]
    return np.asarray(b, float), np.asarray(s, float)


def relative_features(commands):
    commands = commands[:128]
    b, s = relative_block(commands)
    blocks_b, blocks_s = [b], [s]
    for width in (4, 8, 16):
        parts = [commands[i:i + width] for i in range(0, len(commands), width)
                 if len(commands[i:i + width]) >= 2]
        if not parts:
            parts = [commands]
        matrices = [np.stack([relative_block(part)[index] for part in parts]) for index in (0, 1)]
        for matrix, target in zip(matrices, (blocks_b, blocks_s)):
            for reducer in (np.mean, np.std):
                values = []
                for column in matrix.T:
                    finite = column[np.isfinite(column)]
                    values.append(float(reducer(finite)) if len(finite) else np.nan)
                target.append(np.asarray(values))
    return np.concatenate(blocks_b), np.concatenate(blocks_s)


def recover_cth_commands():
    raw = [r for r in load_corpus()
           if r["source_dataset"] == "cyber-task-horizons"
           and r["track"] in ("ctf", "security")
           and r["mode"] in ("human", "agent")]
    counts = collections.Counter((r["task_group"], r["mode"]) for r in raw)
    raw = [r for r in raw if counts[(r["task_group"], "human")]
            and counts[(r["task_group"], "agent")]]
    by_path = collections.defaultdict(list)
    for row in raw:
        raw_path, member = row["record_locator"].split("#", 1)
        by_path[raw_path].append((row, member))
    root = ROOT / "research/data/raw/cyber-task-horizons"
    recovered = []
    for raw_path, records in sorted(by_path.items()):
        path = root / raw_path
        if path.name.endswith(".gz"):
            with gzip.open(path, "rb") as handle:
                archive = zipfile.ZipFile(io.BytesIO(handle.read()))
        else:
            archive = zipfile.ZipFile(path)
        with archive:
            for row, member in records:
                sample = json.loads(archive.read(member))
                if row["mode"] == "human":
                    logs = sample.get("store", {}).get("HumanAgentState:logs", {})
                    texts = [line for key, value in sorted(logs.items())
                             if key.endswith(".input") and isinstance(value, str)
                             for line in terminal_lines(value)]
                else:
                    texts, _ = shell_inputs(sample.get("messages", []))
                command_text = "\n".join(texts)
                commands = command_heads_all(command_text)
                expected = row["commands"]
                if [v for v in commands if v in ATOM_GROUP] != expected:
                    raise AssertionError(f"Recovered CTH commands differ for {row['trace_id']}")
                if command_heads(command_text) != expected:
                    raise AssertionError(f"Source adapter mismatch for {row['trace_id']}")
                item = dict(row)
                item["commands"] = commands
                item["actions"] = [ATOM_GROUP.get(v) for v in commands]
                recovered.append(item)
    if len(recovered) != len(raw):
        raise AssertionError("CTH recovery did not preserve every eligible trace")
    return recovered


def command_heads_all(text):
    names, heredoc_end = [], None
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if heredoc_end is not None:
            if line == heredoc_end:
                heredoc_end = None
            continue
        marker = re.search(r"<<-?\s*['\"]?([A-Za-z_][A-Za-z0-9_]*)", line)
        if marker:
            heredoc_end = marker.group(1)
        try:
            lexer = shlex.shlex(line, posix=True, punctuation_chars=';&|')
            lexer.whitespace_split = True
            lexer.commenters = '#'
            tokens = list(lexer)
        except ValueError:
            continue
        at_start = True
        for token in tokens:
            if token and all(ch in ';&|' for ch in token):
                at_start = True
                continue
            if not at_start:
                continue
            base = Path(token).name.lower()
            if ASSIGNMENT.match(token) or base in WRAPPERS:
                continue
            if base:
                names.append(base)
            at_start = False
    return names


def build_rows():
    cth = recover_cth_commands()
    ait = load_runs()
    data = {"CTH": [], "AIT": []}
    for row in cth:
        commands = row["commands"][:128]
        if len(commands) < 2:
            continue
        old, _ = fingerprint_matrix(commands, actions=row["actions"], window=8,
                                    min_window_events=2, max_events=128)
        baseline = np.r_[fingerprint_summarize(old["B"]), fingerprint_summarize(old["S"])]
        relative_b, relative_s = relative_features(commands)
        feature_row = {"id": row["trace_id"], "task": row["task_group"],
                       "source": "unknown", "y": int(row["mode"] == "agent"),
                       "dataset": "CTH", "commands": commands,
                       "baseline": baseline,
                       "relative_BS": np.r_[relative_b, relative_s]}
        data["CTH"].append(feature_row)
    for row in ait:
        events = [e for e in row["events"] if e["login"]][:128]
        commands = [e["command"] for e in events]
        if len(commands) < 2:
            continue
        actions = [ATOM_GROUP.get(c) for c in commands]
        old, _ = fingerprint_matrix(commands, actions=actions,
                                    timestamps=[e["time"] for e in events], window=8,
                                    min_window_events=2, max_events=128)
        baseline = np.r_[fingerprint_summarize(old["B"]), fingerprint_summarize(old["S"])]
        relative_b, relative_s = relative_features(commands)
        data["AIT"].append({"id": row["id"], "task": row["task"], "source": row["source"],
                            "y": int(row["y"]), "dataset": "AIT", "commands": commands,
                            "baseline": baseline,
                            "relative_BS": np.r_[relative_b, relative_s]})
    generic = [c for c in CATEGORY_LIST if c != "agent_tools"]
    category_index = {c: i for i, c in enumerate(generic)}
    for rows in data.values():
        for row in rows:
            cats = categorize_sequence(row["commands"])
            ids = [category_index[c] for c in cats if c in category_index]
            freq = np.zeros(len(generic))
            transitions = np.zeros((len(generic), len(generic)))
            for idx in ids:
                freq[idx] += 1
            if ids:
                freq /= len(ids)
            for left, right in zip(ids, ids[1:]):
                transitions[left, right] += 1
            if len(ids) > 1:
                transitions /= len(ids) - 1
            categories = np.r_[freq, transitions.ravel()]
            profile = command_composition_profile(row["commands"])
            row["baseline_cat"] = np.r_[row["baseline"], categories]
            row["baseline_cat_profile"] = np.r_[row["baseline"], categories, profile]
            row["baseline_profile"] = np.r_[row["baseline"], profile]
    assert len(data["CTH"]) == 206 and len(data["AIT"]) == 109, {
        k: len(v) for k, v in data.items()
    }
    return data


def model(feature, kind, parameter, rows):
    has_profile = feature.endswith("_profile")
    if has_profile:
        core_feature = feature[:-8]
        core_dims = len(rows[0][core_feature])
        numeric_steps = [SimpleImputer(strategy="median", keep_empty_features=True)]
        if kind == "LR":
            numeric_steps.append(StandardScaler())
        transformer = ColumnTransformer([
            ("continuous", make_pipeline(*numeric_steps), slice(0, core_dims)),
            ("B_entity_presence", "passthrough", slice(core_dims, None)),
        ], remainder="drop")
        classifier = (LogisticRegression(C=parameter, solver="liblinear", max_iter=2000,
                                         random_state=SEED)
                      if kind == "LR" else
                      ExtraTreesClassifier(n_estimators=120, max_depth=parameter,
                                           min_samples_leaf=3, n_jobs=1,
                                           random_state=SEED))
        return make_pipeline(transformer, classifier)
    steps = [SimpleImputer(strategy="median", keep_empty_features=True)]
    if kind == "LR":
        steps += [StandardScaler(), LogisticRegression(C=parameter, solver="liblinear",
                                                         max_iter=2000, random_state=SEED)]
    else:
        steps.append(ExtraTreesClassifier(n_estimators=120, max_depth=parameter,
                                          min_samples_leaf=3, n_jobs=1,
                                          random_state=SEED))
    return make_pipeline(*steps)


def sample_weights(rows):
    datasets = {r["dataset"] for r in rows}
    if len(datasets) == 1:
        counts = collections.Counter(r["y"] for r in rows)
        return np.asarray([len(rows) / (2 * counts[r["y"]]) for r in rows])
    counts = collections.Counter((r["dataset"], r["y"]) for r in rows)
    if len(counts) != 4:
        raise ValueError(f"Few-shot adaptation requires all dataset/role cells: {counts}")
    return np.asarray([len(rows) / (4 * counts[(r["dataset"], r["y"])]) for r in rows])


def predict(train, test, feature, kind, parameter):
    estimator = model(feature, kind, parameter, train)
    x = np.asarray([r[feature] for r in train])
    y = np.asarray([r["y"] for r in train])
    z = np.asarray([r[feature] for r in test])
    estimator.fit(x, y, **{estimator.steps[-1][0] + "__sample_weight": sample_weights(train)})
    return estimator.predict_proba(z)[:, 1]


def score_split(test, scores, threshold=0.5):
    prediction = (scores >= threshold).astype(int)
    per_task = []
    for task in sorted({r["task"] for r in test}):
        indices = [i for i, row in enumerate(test) if row["task"] == task]
        y = [test[i]["y"] for i in indices]
        if len(set(y)) == 2:
            per_task.append(float(balanced_accuracy_score(y, prediction[indices])))
    y = np.asarray([r["y"] for r in test])
    cm = confusion_matrix(y, prediction, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {"task_macro_BA": float(np.mean(per_task)),
            "pooled_AUROC": float(roc_auc_score(y, scores)),
            "human_FPR": float(fp / (tn + fp)),
            "agent_FNR": float(fn / (fn + tp)),
            "test_tasks": len(per_task), "test_traces": len(test)}, prediction


def choose_threshold(rows, scores):
    unique = np.sort(np.unique(scores))
    candidates = np.r_[0.0, (unique[:-1] + unique[1:]) / 2.0, 1.0]
    values = [score_split(rows, scores, float(value))[0]["task_macro_BA"]
              for value in candidates]
    best = max(values)
    return min((float(value) for value, metric in zip(candidates, values)
                if np.isclose(metric, best)), key=lambda value: abs(value - 0.5))


def main():
    data = build_rows()
    source_results = json.loads((ROOT / "research/results/human_agent_bst_v3/pooled/results.json").read_text())
    configurations = {
        "AIT_to_CTH": {"source": "AIT", "target": "CTH", "support_sizes": [0, 1, 2, 4, 8]},
        "CTH_to_AIT": {"source": "CTH", "target": "AIT", "support_sizes": [0, 1, 2, 3]},
    }
    all_summaries, predictions, split_manifest = {}, [], []
    for direction_index, (direction, config) in enumerate(configurations.items()):
        source, target = data[config["source"]], data[config["target"]]
        reference = source_results["cross_dataset_transfer"][direction]
        arms = {
            "integrated_BS_refit": {"selection": reference["selected"], "mode": "refit"},
            "compact_BS_refit": {"selection": reference["compact_BS_selection"], "mode": "refit"},
            "integrated_BS_threshold_only": {"selection": reference["selected"], "mode": "threshold"},
        }
        target_tasks = sorted({r["task"] for r in target})
        for task in target_tasks:
            if {r["y"] for r in target if r["task"] == task} != {0, 1}:
                raise AssertionError(f"Target task lacks one H/A class: {task}")
        rng = np.random.default_rng(SEED + 1 + direction_index)
        split_maps = {}
        for k in config["support_sizes"]:
            if k == 0:
                split_maps[k] = [set()]
            else:
                split_maps[k] = [set(rng.choice(target_tasks, size=k, replace=False).tolist())
                                 for _ in range(REPEATS)]
        all_summaries[direction] = {}
        for arm_name, arm_spec in arms.items():
            selection = arm_spec["selection"]
            feature, kind, parameter = (selection["feature"], selection["classifier"],
                                        selection["parameter"])
            all_summaries[direction][arm_name] = {}
            for k, supports in split_maps.items():
                split_metrics = []
                for repeat, support_tasks in enumerate(supports):
                    support = [r for r in target if r["task"] in support_tasks]
                    test = [r for r in target if r["task"] not in support_tasks]
                    test_tasks = sorted({r["task"] for r in test})
                    if set(support_tasks) & set(test_tasks):
                        raise AssertionError("A target task appears in both support and test")
                    if set(support_tasks) | set(test_tasks) != set(target_tasks):
                        raise AssertionError("Support/test tasks do not cover the target cohort")
                    split_manifest.append({"direction": direction, "support_tasks": k,
                                           "repeat": repeat,
                                           "support_task_ids": "|".join(sorted(support_tasks)),
                                           "test_task_ids": "|".join(test_tasks),
                                           "support_traces": len(support),
                                           "test_traces": len(test)})
                    if arm_spec["mode"] == "threshold":
                        if support:
                            support_scores = predict(source, support, feature, kind, parameter)
                            threshold = choose_threshold(support, support_scores)
                        else:
                            threshold = 0.5
                        scores = predict(source, test, feature, kind, parameter)
                    else:
                        threshold = 0.5
                        train = source + support
                        scores = predict(train, test, feature, kind, parameter)
                    metric, labels = score_split(test, scores, threshold)
                    split_metrics.append(metric)
                    for row, score, label in zip(test, scores, labels):
                        predictions.append({"direction": direction, "arm": arm_name,
                                            "support_tasks": k, "repeat": repeat,
                                            "support_task_ids": "|".join(sorted(support_tasks)),
                                            "task": row["task"], "trace_id": row["id"],
                                            "label": row["y"], "score": float(score),
                                            "threshold": float(threshold),
                                            "prediction": int(label)})
                ba = np.asarray([m["task_macro_BA"] for m in split_metrics])
                all_summaries[direction][arm_name][str(k)] = {
                    "source_selected_feature": feature,
                    "source_selected_classifier": kind,
                    "source_selected_parameter": parameter,
                    "labeled_target_support_tasks": int(k),
                    "split_count": len(split_metrics),
                    "mean_task_macro_BA": float(ba.mean()),
                    "split_P10_task_macro_BA": float(np.quantile(ba, 0.10)),
                    "split_P90_task_macro_BA": float(np.quantile(ba, 0.90)),
                    "mean_pooled_AUROC": float(np.mean([m["pooled_AUROC"] for m in split_metrics])),
                    "mean_human_FPR": float(np.mean([m["human_FPR"] for m in split_metrics])),
                    "mean_agent_FNR": float(np.mean([m["agent_FNR"] for m in split_metrics])),
                    "mean_evaluated_tasks": float(np.mean([m["test_tasks"] for m in split_metrics])),
                    "mean_evaluated_traces": float(np.mean([m["test_traces"] for m in split_metrics])),
                    "split_values_are_confidence_intervals": False,
                }
                print(direction, arm_name, "K=", k,
                      all_summaries[direction][arm_name][str(k)]["mean_task_macro_BA"],
                      flush=True)
    source_hashes = {}
    for rel_path in [
        "research/experiments/human_agent_bst_v3/few_shot_transfer/run.py",
        "research/experiments/human_agent_bst_v3/few_shot_transfer/protocol.md",
        "research/results/human_agent_bst_v3/pooled/results.json",
        "attackagent/fingerprint_v2.py",
    ]:
        path = ROOT / rel_path
        source_hashes[rel_path] = hashlib.sha256(path.read_bytes()).hexdigest()
    result = {"status": "exploratory post-hoc few-shot sensitivity; not confirmatory",
              "seed": SEED, "repeats": REPEATS, "source_hashes": source_hashes,
              "source_experiment_hashes": source_results.get("hashes", {}),
              "cohorts": {name: {"traces": len(rows),
                                 "human": sum(r["y"] == 0 for r in rows),
                                 "agent": sum(r["y"] == 1 for r in rows),
                                 "tasks": len({r["task"] for r in rows})}
                          for name, rows in data.items()},
              "directions": all_summaries}
    (OUT / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    with (OUT / "predictions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    with (OUT / "splits.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(split_manifest[0]))
        writer.writeheader()
        writer.writerows(split_manifest)
    print(json.dumps(all_summaries, indent=2))


if __name__ == "__main__":
    main()
