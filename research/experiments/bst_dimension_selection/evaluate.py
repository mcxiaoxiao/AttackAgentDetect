"""Evaluate scalar B/S/T masks on the frozen same-mode retrieval galleries."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.optimize import minimize
from scipy.special import expit, logit

from attackagent.fingerprint_v2 import (
    B_NAMES, S_NAMES, T_NAMES, action_trigram_tokens, command_composition_profile,
    command_bigram_tokens, command_trigram_tokens, fingerprint_matrix, summarize,
    lcs_similarity,
)
from research.experiments.bst_redesign_20261123.candidate2 import run as reference

PAIRWISE_IDS = {"S10", "S11", "S12", "S13", "S14"}
NAMES = {"B": B_NAMES, "S": S_NAMES + ("S10", "S11", "S12", "S13", "S14"),
         "T": T_NAMES[:6] + (T_NAMES[8], T_NAMES[9])}
ALL = B_NAMES + NAMES["S"] + NAMES["T"]
BLOCK_NAMES = {"B": B_NAMES, "S": S_NAMES, "T": T_NAMES}
PREVIOUS = ("B1", "B2", "B3", "B8", "S6", "S7") + T_NAMES[:6]
METRICS = ("hit1", "ba", "fmr", "fsr", "no_match_accept", "ha_outrank")
INNER_DRAWS = 20
EPS = 1e-12


@dataclass(frozen=True)
class Arm:
    ids: tuple[str, ...]
    b_aux: bool = False
    overlap: bool = True
    length_presence: bool = False

    def without(self, feature):
        return Arm(tuple(item for item in self.ids if item != feature),
                   self.b_aux, self.overlap, self.length_presence)


class Gallery:
    def __init__(self, records, rows, pair_ids):
        self.records = tuple(records)
        matched = [i for i, row in enumerate(records) if row[3] < 4]
        unmatched = [i for i, row in enumerate(records) if row[3] >= 4]
        self.matched = self._quartets(records, matched, 0)
        self.unmatched = self._quartets(records, unmatched, 4)
        named_tasks = [row["task"] for row in rows]
        self.tasks = sorted({named_tasks[records[i][0]] for i in matched[::4]})
        by_task = {task: i for i, task in enumerate(self.tasks)}
        self.m_tasks = np.array([by_task[named_tasks[records[i][0]]] for i in matched[::4]])
        self.u_tasks = np.array([by_task[named_tasks[records[i][0]]] for i in unmatched[::4]])
        self.pairs = np.array([pair_ids[a, b] for a, b, _, _ in records])
        self.m_counts = np.bincount(self.m_tasks, minlength=len(self.tasks))
        self.u_counts = np.bincount(self.u_tasks, minlength=len(self.tasks))
        if not len(self.tasks) or not self.u_counts.all():
            raise ValueError("Each query task must have matched and no-match galleries")

    @staticmethod
    def _quartets(records, indices, start):
        groups = np.asarray(indices, dtype=int).reshape(-1, 4)
        for group in groups:
            query, _, rep, _ = records[group[0]]
            if any(records[index][0::2] != (query, rep) or records[index][3] != start + j
                   for j, index in enumerate(group)):
                raise ValueError("Unexpected gallery row order")
        return groups

    def _task_means(self, values, tasks, counts):
        return np.bincount(tasks, weights=values, minlength=len(counts)) / counts

    def errors(self, decisions):
        matched = decisions[self.matched]
        fmr = self._task_means(matched[:, 1:].mean(axis=1), self.m_tasks, self.m_counts)
        fsr = self._task_means(~matched[:, 0], self.m_tasks, self.m_counts)
        no_match = self._task_means(decisions[self.unmatched].any(axis=1),
                                    self.u_tasks, self.u_counts)
        return fmr, fsr, no_match

    def metrics(self, scores, missing, cutoff, base_scores, base_cutoff):
        decisions = np.where(missing, base_scores >= base_cutoff, scores >= cutoff)
        fmr, fsr, no_match = self.errors(decisions)
        rank = np.where(missing[self.matched].any(axis=1, keepdims=True),
                        base_scores[self.matched], scores[self.matched])
        tied = rank == rank.max(axis=1, keepdims=True)
        hit = self._task_means(tied[:, 0] / tied.sum(axis=1), self.m_tasks, self.m_counts)
        ha = self._task_means((rank[:, 1] > rank[:, 0]) + .5 * (rank[:, 1] == rank[:, 0]),
                              self.m_tasks, self.m_counts)
        by_task = np.column_stack([hit, 1 - (fmr + fsr) / 2, fmr, fsr, no_match, ha])
        return {task: dict(zip(METRICS, map(float, row))) for task, row in zip(self.tasks, by_task)}

    def cutoff(self, scores, missing, base_scores, base_cutoff, rejection_budget=1.,
               policy="recall"):
        base_decisions = base_scores >= base_cutoff
        fmr, _, no_match = self.errors(base_decisions)
        fmr_limit = min(.10, rejection_budget * fmr.mean())
        no_match_limit = rejection_budget * no_match.mean()
        fixed = missing & base_decisions
        available = ~missing
        candidates = np.unique(scores[available])

        if policy == "balanced_accuracy":
            best_score, best_cutoff = -np.inf, -np.inf
            for cutoff in np.r_[np.inf, candidates[::-1]]:
                decisions = fixed | (available & (scores >= cutoff))
                fmr, fsr, no_match = self.errors(decisions)
                if (fmr.mean() > fmr_limit + EPS or
                        no_match.mean() > no_match_limit + EPS):
                    continue
                score = 1 - (fmr.mean() + fsr.mean()) / 2
                if (score > best_score + EPS or
                        (abs(score - best_score) <= EPS and cutoff > best_cutoff)):
                    best_score, best_cutoff = score, float(cutoff)
            return float("inf") if best_score == -np.inf else best_cutoff
        if policy != "recall":
            raise ValueError(f"Unknown cutoff policy: {policy}")

        def feasible(index):
            decisions = fixed | (available & (scores >= candidates[index]))
            fmr, _, no_match = self.errors(decisions)
            return fmr.mean() <= fmr_limit + EPS and no_match.mean() <= no_match_limit + EPS

        low, high = -1, len(candidates)
        while high - low > 1:
            mid = (low + high) // 2
            if feasible(mid):
                high = mid
            else:
                low = mid
        if high == len(candidates):
            return float("inf")
        # A cutoff with no retained augmented positives realizes the reject-all
        # plateau. Higher cutoffs within a nonempty recall plateau are equivalent
        # on positives and preferentially reject more negatives.
        positive_indices = self.matched[:, 0]
        positive = (available[positive_indices] &
                    (scores[positive_indices] >= candidates[high]))
        if not positive.any():
            return float("inf")
        return float(scores[positive_indices][positive].min())


class Dataset:
    def __init__(self, name):
        self.name = name
        self.rows, self.tasks, self.folds = (
            reference.base.build_cth() if name == "cth" else reference.base.build_ait())
        self.available = tuple(item for item in ALL if name == "ait" or not item.startswith("T"))
        self.trace_folds = np.array([self.folds[row["task"]] for row in self.rows])
        pairs = list(combinations(range(len(self.rows)), 2))
        self.a, self.b = np.asarray(pairs).T
        self.pair_ids = np.full((len(self.rows), len(self.rows)), -1, dtype=int)
        self.pair_ids[self.a, self.b] = self.pair_ids[self.b, self.a] = np.arange(len(pairs))
        self.y = np.array([int(self.rows[a]["task"] == self.rows[b]["task"] and
                               self.rows[a]["mode"] == self.rows[b]["mode"]) for a, b in pairs])
        self.action_sequences = [tuple(row["actions"][:128]) for row in self.rows]
        self.action_lcs = np.asarray([
            lcs_similarity(self.action_sequences[a], self.action_sequences[b])
            for a, b in pairs
        ], dtype=float)
        inputs = [row["commands"][:128] for row in self.rows]
        raw = []
        for row, commands in zip(self.rows, inputs):
            blocks, _ = fingerprint_matrix(
                commands, actions=row["actions"][:128], timestamps=row["timestamps"],
                window=8, min_window_events=2 if name == "cth" else 4, max_events=128)
            if blocks is None:
                raw.append(np.full(3 * len(ALL), np.nan))
                continue
            summary = []
            for item in ALL:
                if item in PAIRWISE_IDS:
                    summary.extend([np.nan] * 3)
                else:
                    block = item[0]
                    index = BLOCK_NAMES[block].index(item)
                    summary.extend(summarize(blocks[block][:, [index]]))
            raw.append(summary)
        self.raw = np.array(raw)
        self.observed = np.isfinite(self.raw).reshape(len(self.rows), -1, 3).any(axis=2)
        self.dimension_index = {item: i for i, item in enumerate(ALL)}
        action_trigram_docs = [
            " ".join(action_trigram_tokens(row["actions"][:128])) or "EMPTYTOKEN"
            for row in self.rows
        ]
        command_trigram_docs = [
            " ".join(command_trigram_tokens(commands)) or "EMPTYTOKEN"
            for commands in inputs
        ]
        command_bigram_docs = [
            " ".join(command_bigram_tokens(commands)) or "EMPTYTOKEN"
            for commands in inputs
        ]
        self.signature_docs = {"S10": action_trigram_docs, "S11": command_trigram_docs,
                               "S12": command_bigram_docs, "S13": command_bigram_docs}
        self.observed[:, self.dimension_index["S10"]] = np.array(
            [bool(action_trigram_tokens(row["actions"][:128])) for row in self.rows]
        )
        self.observed[:, self.dimension_index["S11"]] = np.array(
            [bool(command_trigram_tokens(commands)) for commands in inputs]
        )
        self.observed[:, self.dimension_index["S12"]] = np.array(
            [bool(command_bigram_tokens(commands)) for commands in inputs]
        )
        self.observed[:, self.dimension_index["S13"]] = self.observed[:, self.dimension_index["S12"]]
        self.observed[:, self.dimension_index["S14"]] = np.asarray([
            any(action is not None for action in sequence)
            for sequence in self.action_sequences
        ])
        self.docs = (
            [" ".join(commands) or "EMPTYTOKEN" for commands in inputs],
            [" ".join(f"{a}__{b}" for a, b in zip(row["actions"], row["actions"][1:])
                      if a is not None and b is not None) or "EMPTYTOKEN" for row in self.rows],
        )
        symbols = list(map(set, inputs))
        self.dynamic_overlap = np.array([
            len(symbols[a] & symbols[b]) / len(symbols[a] | symbols[b])
            if symbols[a] | symbols[b] else np.nan for a, b in pairs
        ])
        lengths = np.log1p(list(map(len, inputs)))
        length_features = np.column_stack([np.abs(lengths[self.a] - lengths[self.b]),
                                           (lengths[self.a] + lengths[self.b]) / 2])
        presence = np.array([command_composition_profile(commands) for commands in inputs], dtype=bool)
        union = (presence[self.a] | presence[self.b]).sum(axis=1)
        overlap = np.divide((presence[self.a] & presence[self.b]).sum(axis=1), union,
                            out=np.zeros(len(pairs)), where=union != 0)
        self.b_aux = np.column_stack([length_features, self.dynamic_overlap])
        self.lp = np.column_stack([length_features, overlap])
        self.inner = {}
        self.outer = {}
        self.galleries = {}
        for fold in range(3):
            inside = np.flatnonzero(self.trace_folds == fold).tolist()
            outside = np.flatnonzero(self.trace_folds != fold).tolist()
            self.inner[fold] = Split(self, inside, outside)
            self.outer[fold] = Split(self, outside, inside)
            self.galleries[fold] = self.gallery(fold, INNER_DRAWS)
        self.inner_galleries = {
            fold: Gallery([record for j in range(3) if j != fold
                           for record in self.galleries[j].records], self.rows, self.pair_ids)
            for fold in range(3)
        }

    def gallery(self, fold, repetitions):
        indices = np.flatnonzero(self.trace_folds == fold).tolist()
        return Gallery(reference.galleries(self.rows, indices, fold, repetitions),
                       self.rows, self.pair_ids)

    def arm(self, ids, length_presence=False, overlap=True):
        active = tuple(item for item in ids if item in self.available)
        return Arm(active, any(item.startswith("B") for item in active), overlap, length_presence)

    def coverage(self):
        return {item: int(self.observed[:, self.dimension_index[item]].sum())
                for item in self.available}

    def evaluate(self, arm, repetitions=INNER_DRAWS, learner="xgb", retain=False,
                 include_legacy=True, rejection_budget=1., reference_learner=None,
                 cutoff_policy="recall"):
        reference_learner = reference_learner or learner
        baseline = Arm((), length_presence=arm.length_presence)
        auto_tune = learner == "compact-auto" and arm != baseline
        candidate_learners = tuple(f"compact-c{c}" for c in
                                   ("0.01", "0.02", "0.03", "0.05", "0.1", "0.5", "1"))
        if auto_tune:
            inner_scores_by_learner = {
                candidate: {fold: split.predict(arm, candidate)
                            for fold, split in self.inner.items()}
                for candidate in candidate_learners
            }
            inner_scores = None
            scorer = None
        else:
            scorer = reference_learner if arm == baseline else learner
            inner_scores = {fold: split.predict(arm, scorer) for fold, split in self.inner.items()}
        inner_baseline = (inner_scores if arm == baseline else
                          {fold: split.predict(baseline, reference_learner)
                           for fold, split in self.inner.items()})
        methods = {"guarded": {}}
        if include_legacy:
            methods["legacy"] = {}
        cutoffs, predictions, selected_regularizations = [], [], []
        rank_counts = np.zeros(3, dtype=int)
        for fold in range(3):
            inner_folds = [j for j in range(3) if j != fold]
            # The two outer-training folds take turns as fit and calibration folds.
            calibration_pairs = list(zip(reversed(inner_folds), inner_folds))
            held_pairs = [self.outer[val].pair_ids for _, val in calibration_pairs]
            labels = np.concatenate([self.y[pairs] for pairs in held_pairs])
            base_pair_scores = np.concatenate([inner_baseline[fit][0][pairs]
                                               for (fit, _), pairs in zip(calibration_pairs, held_pairs)])
            base_threshold = reference.base.threshold(labels, base_pair_scores)
            if auto_tune:
                inner_base_g = np.concatenate([
                    inner_baseline[fit][0][self.galleries[val].pairs]
                    for fit, val in calibration_pairs
                ])
                candidates = []
                for candidate in candidate_learners:
                    candidate_scores = inner_scores_by_learner[candidate]
                    candidate_scores_g = np.concatenate([
                        candidate_scores[fit][0][self.galleries[val].pairs]
                        for fit, val in calibration_pairs
                    ])
                    candidate_missing_g = np.concatenate([
                        candidate_scores[fit][1][self.galleries[val].pairs]
                        for fit, val in calibration_pairs
                    ])
                    candidate_cutoff = self.inner_galleries[fold].cutoff(
                        candidate_scores_g, candidate_missing_g, inner_base_g,
                        base_threshold, rejection_budget, policy=cutoff_policy)
                    candidate_metrics = self.inner_galleries[fold].metrics(
                        candidate_scores_g, candidate_missing_g, candidate_cutoff,
                        inner_base_g, base_threshold)
                    hit = np.mean([value["hit1"] for value in candidate_metrics.values()])
                    ba = np.mean([value["ba"] for value in candidate_metrics.values()])
                    c = float(candidate.removeprefix("compact-c"))
                    candidates.append(((hit + ba) / 2, -c, candidate, candidate_cutoff))
                _, _, scorer, guarded = max(candidates)
                inner_scores = inner_scores_by_learner[scorer]
                selected_regularizations.append(float(scorer.removeprefix("compact-c")))
            else:
                scorer = reference_learner if arm == baseline else learner
            outer = self.outer[fold]
            gallery = self.galleries[fold] if repetitions == INNER_DRAWS else self.gallery(fold, repetitions)
            raw_scores, raw_missing = outer.predict(arm, scorer)
            scores = raw_scores[gallery.pairs]
            missing = raw_missing[gallery.pairs]
            base_scores = (scores if arm == baseline else
                           outer.predict(baseline, reference_learner)[0][gallery.pairs])
            if arm == baseline:
                guarded = legacy = base_threshold
            else:
                inner_scores_g = np.concatenate([inner_scores[fit][0][self.galleries[val].pairs] for fit, val in calibration_pairs])
                inner_missing_g = np.concatenate([inner_scores[fit][1][self.galleries[val].pairs] for fit, val in calibration_pairs])
                inner_base_g = np.concatenate([inner_baseline[fit][0][self.galleries[val].pairs] for fit, val in calibration_pairs])
                if not auto_tune:
                    guarded = self.inner_galleries[fold].cutoff(
                        inner_scores_g, inner_missing_g, inner_base_g, base_threshold,
                        rejection_budget, policy=cutoff_policy)
                legacy = None
                if include_legacy:
                    inner_pair_scores = np.concatenate([inner_scores[fit][0][pairs]
                                                        for (fit, _), pairs in zip(calibration_pairs, held_pairs)])
                    inner_pair_missing = np.concatenate([inner_scores[fit][1][pairs]
                                                         for (fit, _), pairs in zip(calibration_pairs, held_pairs)])
                    try:
                        legacy = reference.base.threshold(
                            labels, inner_pair_scores, inner_pair_missing, base_pair_scores >= base_threshold)
                    except ValueError:
                        legacy = float("inf")
            thresholds = {"guarded": guarded, "legacy": legacy}
            for method in methods:
                cutoff = thresholds[method]
                methods[method].update(gallery.metrics(scores, missing, cutoff, base_scores, base_threshold))
                if retain:
                    predictions.append((fold, method, gallery, scores, missing, cutoff,
                                        base_scores, base_threshold))
            rank_counts += [len(missing), missing.sum(),
                            missing[gallery.matched].any(axis=1).sum()]
            cutoff_record = {kind: float(value) if value is not None and np.isfinite(value) else None
                             for kind, value in (("baseline", base_threshold),
                                                 ("guarded", guarded), ("legacy", legacy))}
            if auto_tune:
                cutoff_record["selected_learner"] = scorer
            cutoffs.append(cutoff_record)
        result = {method: task_summary(values) for method, values in methods.items()}
        result.update(cutoffs=cutoffs, candidate_rows=int(rank_counts[0]),
                      fallback_pairs=int(rank_counts[1]), fallback_matched_galleries=int(rank_counts[2]))
        if auto_tune:
            result["selected_regularizations"] = selected_regularizations
        if retain:
            result.update(tasks=methods, predictions=predictions)
        return result


class Split:
    def __init__(self, dataset, fit, hold):
        self.dataset = dataset
        hold_pairs = reference.pairs(dataset.rows, hold, "mode")
        train_pairs = reference.pairs(dataset.rows, fit, "mode")
        self.pair_ids = np.array([dataset.pair_ids[a, b] for a, b, _ in hold_pairs])
        self.fit_ids = np.array([dataset.pair_ids[a, b] for a, b, _ in train_pairs])
        self.weights = reference.weights_for(dataset.rows, train_pairs)
        # Retain the evidence and scalar differences for each candidate mask.
        indices = np.r_[self.fit_ids, self.pair_ids]
        self.a, self.b = dataset.a[indices], dataset.b[indices]
        evidence = []
        for docs, sizes in zip(dataset.docs, ((1, 2), (1, 1))):
            vectorizer = TfidfVectorizer(ngram_range=sizes, token_pattern=r"(?u)\b[\w.+-]+\b")
            vectorizer.fit([docs[i] for i in fit])
            mat = vectorizer.transform(docs)
            evidence.append(np.asarray(mat[self.a].multiply(mat[self.b]).sum(axis=1)).ravel())
        self.evidence = np.column_stack(evidence)
        self.pairwise_evidence = {}
        for item, docs in dataset.signature_docs.items():
            vectorizer = TfidfVectorizer(ngram_range=(1, 1),
                                         token_pattern=r"(?u)\b[\w.+-]+\b")
            vectorizer.fit([docs[i] for i in fit])
            matrix = vectorizer.transform(docs)
            self.pairwise_evidence[item] = np.asarray(
                matrix[self.a].multiply(matrix[self.b]).sum(axis=1)
            ).ravel()
        self.pairwise_evidence["S14"] = dataset.action_lcs[indices]
        # Remove the part of exact command-bigram similarity explained by the
        # fixed Baseline similarities. Fit only on training-task pairs.
        n_fit = len(self.fit_ids)
        base_design = np.column_stack([np.ones(len(self.evidence)), self.evidence])
        beta, *_ = np.linalg.lstsq(base_design[:n_fit],
                                   self.pairwise_evidence["S12"][:n_fit], rcond=None)
        self.pairwise_evidence["S13"] = (
            self.pairwise_evidence["S12"] - base_design @ beta
        )
        columns = [3 * dataset.dimension_index[item] + i
                   for item in dataset.available for i in range(3)]
        raw = dataset.raw[:, columns]
        imputer = SimpleImputer(strategy="median", keep_empty_features=True).fit(raw[fit])
        imputed = imputer.transform(raw)
        z = StandardScaler().fit(imputed[fit]).transform(imputed)
        self.differences = np.abs(z[self.a] - z[self.b])
        self.local_index = {item: i for i, item in enumerate(dataset.available)}
        self.b_aux = dataset.b_aux[indices]
        self.lp = dataset.lp[indices]
        self.baselines = {}
        self.late_components = {}

    def design(self, arm, *, interactions=False, compact=False, block_average=False):
        parts = [self.evidence]
        if arm.length_presence:
            parts.append(self.lp)
        missing = np.zeros(len(self.a), dtype=bool)
        block_similarities = {}
        for block in "BTS":
            items = [item for item in NAMES[block] if item in arm.ids]
            if items:
                scalar_items = [item for item in items if item not in PAIRWISE_IDS]
                if scalar_items:
                    local = [3 * self.local_index[item] + i
                             for item in scalar_items for i in range(3)]
                    scalar_differences = self.differences[:, local]
                    if compact:
                        scalar_differences = scalar_differences.reshape(
                            len(self.a), len(scalar_items), 3).mean(axis=2)
                    by_dimension = (scalar_differences if compact else
                                    scalar_differences.reshape(len(self.a), len(scalar_items), 3))
                    similarities = [
                        np.exp(-by_dimension[:, index] if compact else
                               -by_dimension.mean(axis=2)[:, index])
                        for index in range(len(scalar_items))
                    ]
                    if block_average:
                        block_similarities[block] = similarities
                    else:
                        parts.append(scalar_differences)
                        block_similarities[block] = similarities
                else:
                    block_similarities[block] = []
                for item in items:
                    if item in PAIRWISE_IDS:
                        block_similarities.setdefault(block, []).append(
                            self.pairwise_evidence[item])
                        if not block_average:
                            parts.append(self.pairwise_evidence[item][:, None])
                global_columns = [self.dataset.dimension_index[item] for item in items]
                observed = self.dataset.observed[:, global_columns].any(axis=1)
                missing |= ~(observed[self.a] & observed[self.b])
            if block == "B" and arm.b_aux:
                parts.append(self.b_aux if arm.overlap else self.b_aux[:, :2])
                if arm.overlap:
                    missing |= ~np.isfinite(self.b_aux[:, 2])
        if block_average:
            for block in "BTS":
                if block in block_similarities:
                    parts.append(np.column_stack(block_similarities[block]).mean(axis=1)[:, None])
        if interactions:
            active_blocks = [block for block in "BST" if block in block_similarities]
            summaries = {}
            for block in active_blocks:
                values = np.column_stack(block_similarities[block])
                summaries[block] = values.mean(axis=1)
            for left, right in combinations(active_blocks, 2):
                parts.append((summaries[left] * summaries[right])[:, None])
        return np.column_stack(parts), missing

    def predict(self, arm, learner):
        baseline = not arm.ids and not arm.b_aux
        if baseline and (arm, learner) in self.baselines:
            return self.baselines[arm, learner]
        block_average = learner.startswith("blockavg-")
        compact = learner in {"compact", "compact-interaction",
                              "compact-c0.01", "compact-c0.02", "compact-c0.03",
                              "compact-c0.05", "compact-c0.1", "compact-c0.5",
                              "compact-c1"} or learner.startswith(("mono-c", "mono-interaction-c",
                                                                      "compact-interaction-c",
                                                                      "blockavg-"))
        interactions = (learner in {"interaction", "compact-interaction"} or
                        learner.startswith(("mono-interaction-c", "compact-interaction-c",
                                             "blockavg-interaction-c")))
        x, missing = self.design(arm, interactions=interactions, compact=compact,
                                 block_average=block_average)
        n = len(self.fit_ids)
        scores = np.full(len(self.dataset.y), np.nan)
        if baseline and learner == "cosine":
            predicted = self.evidence[n:].mean(axis=1)
        elif learner in {"late", "late0.25", "late0.5"}:
            fusion_strength = {"late": 1.0, "late0.25": .25, "late0.5": .5}[learner]
            active = [block for block in "BST"
                      if any(item.startswith(block) for item in arm.ids)]
            base_probability = np.clip(self.evidence[:, :2].mean(axis=1), 1e-4, 1 - 1e-4)
            fused_logit = logit(base_probability[n:]).copy()
            for block in active:
                ids = tuple(item for item in arm.ids if item.startswith(block))
                component_key = (block, ids, bool(arm.b_aux and block == "B"),
                                 bool(arm.length_presence and block == "B"), arm.overlap)
                if component_key not in self.late_components:
                    component_arm = Arm(ids,
                                        b_aux=bool(arm.b_aux and block == "B"),
                                        overlap=arm.overlap,
                                        length_presence=bool(arm.length_presence and block == "B"))
                    component_x, _ = self.design(component_arm)
                    component_model = make_pipeline(
                        StandardScaler(),
                        LogisticRegression(C=.1, solver="liblinear", max_iter=2000,
                                           random_state=reference.SEED),
                    )
                    component_model.fit(component_x[:n], self.dataset.y[self.fit_ids],
                                        logisticregression__sample_weight=self.weights)
                    component_probability = np.clip(
                        component_model.predict_proba(component_x[n:])[:, 1], 1e-4, 1 - 1e-4)
                    self.late_components[component_key] = component_probability
                component_probability = self.late_components[component_key]
                fused_logit += fusion_strength * (
                    logit(component_probability) - logit(base_probability[n:]))
            predicted = expit(fused_logit)
        elif learner in {"lr", "interaction", "compact", "compact-interaction",
                         "compact-c0.01", "compact-c0.02", "compact-c0.03",
                         "compact-c0.05", "compact-c0.1", "compact-c0.5",
                         "compact-c1"} or learner.startswith(("compact-interaction-c",
                                                               "blockavg-c",
                                                               "blockavg-interaction-c")):
            c = ({"lr": 1.0, "compact-c0.01": .01, "compact-c0.02": .02,
                 "compact-c0.03": .03, "compact-c0.05": .05,
                  "compact-c0.1": .1, "compact-c0.5": .5,
                  "compact-c1": 1.0}.get(learner, .1)
                 if not learner.startswith("compact-interaction-c") else
                 float(learner.removeprefix("compact-interaction-c")))
            if learner.startswith("blockavg-interaction-c"):
                c = float(learner.removeprefix("blockavg-interaction-c"))
            elif learner.startswith("blockavg-c"):
                c = float(learner.removeprefix("blockavg-c"))
            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=c, solver="liblinear", max_iter=2000,
                                   random_state=reference.SEED),
            )
            model.fit(x[:n], self.dataset.y[self.fit_ids],
                      logisticregression__sample_weight=self.weights)
            predicted = model.predict_proba(x[n:])[:, 1]
        elif learner in {"lr-c0.1", "lr-c10", "lr-c100"}:
            c = {"lr-c0.1": .1, "lr-c10": 10., "lr-c100": 100.}[learner]
            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=c, solver="liblinear", max_iter=2000,
                                   random_state=reference.SEED),
            )
            model.fit(x[:n], self.dataset.y[self.fit_ids],
                      logisticregression__sample_weight=self.weights)
            predicted = model.predict_proba(x[n:])[:, 1]
        elif learner == "anchor":
            # Keep the declared cosine baseline as a fixed log-odds offset and
            # learn only the residual contribution of the selected evidence.
            residual = x[:, 2:]
            scaler = StandardScaler().fit(residual[:n])
            residual = scaler.transform(residual)
            base = self.evidence.mean(axis=1)
            offset = logit(np.clip(base, 1e-4, 1 - 1e-4))
            design = np.column_stack([np.ones(n), residual[:n]])
            target = self.dataset.y[self.fit_ids].astype(float)
            weights = self.weights / self.weights.sum()

            def objective(theta):
                probability = expit(offset[:n] + design @ theta)
                loss = -(weights * (target * np.log(np.clip(probability, 1e-12, 1))
                                    + (1 - target) * np.log(np.clip(1 - probability, 1e-12, 1)))).sum()
                return loss + .5 * np.square(theta[1:]).sum()

            fit = minimize(objective, np.zeros(design.shape[1]), method="L-BFGS-B",
                           options={"maxiter": 500, "ftol": 1e-10})
            if not fit.success and not np.isfinite(fit.fun):
                raise RuntimeError(f"Baseline-offset logistic fit failed: {fit.message}")
            score_design = np.column_stack([np.ones(len(residual[n:])), residual[n:]])
            predicted = expit(offset[n:] + score_design @ fit.x)
        elif learner.startswith(("mono-c", "mono-interaction-c")):
            prefix = "mono-interaction-c" if learner.startswith("mono-interaction-c") else "mono-c"
            c = float(learner.removeprefix(prefix))
            scaler = StandardScaler().fit(x[:n])
            z = scaler.transform(x)
            signs = [1, 1]
            if arm.length_presence:
                signs.extend([-1, 0, 1])
            for block in "BTS":
                items = [item for item in NAMES[block] if item in arm.ids]
                scalar_items = [item for item in items if item not in PAIRWISE_IDS]
                signs.extend([-1] * len(scalar_items) * (1 if compact else 3))
                signs.extend(0 if item == "S13" else 1 for item in items
                             if item in PAIRWISE_IDS)
                if block == "B" and arm.b_aux:
                    signs.extend([-1, 0, 1] if arm.overlap else [-1, 0])
            if interactions:
                n_blocks = sum(any(item.startswith(block) for item in arm.ids)
                               for block in "BST")
                signs.extend([1] * (n_blocks * (n_blocks - 1) // 2))
            if len(signs) != x.shape[1]:
                raise ValueError(f"monotone coefficient map has {len(signs)} signs for {x.shape[1]} columns")
            target = self.dataset.y[self.fit_ids].astype(float)
            sample_weights = self.weights / self.weights.sum()

            def objective(theta):
                probability = expit(theta[0] + z[:n] @ theta[1:])
                probability = np.clip(probability, 1e-12, 1 - 1e-12)
                loss = -np.sum(sample_weights * (target * np.log(probability)
                                                  + (1 - target) * np.log(1 - probability)))
                regularizer = .5 * np.square(theta[1:]).sum() / c
                gradient_error = sample_weights * (probability - target)
                gradient = np.r_[gradient_error.sum(), z[:n].T @ gradient_error
                                 + theta[1:] / c]
                return loss + regularizer, gradient

            bounds = [(None, None)] + [
                (0, None) if sign > 0 else (None, 0) if sign < 0 else (None, None)
                for sign in signs
            ]
            fit = minimize(objective, np.zeros(x.shape[1] + 1), jac=True,
                           method="L-BFGS-B", bounds=bounds,
                           options={"maxiter": 1000, "ftol": 1e-10})
            if not fit.success and not np.isfinite(fit.fun):
                raise RuntimeError(f"Monotone logistic fit failed: {fit.message}")
            predicted = expit(fit.x[0] + z[n:] @ fit.x[1:])
        else:
            predicted = reference.model_scores(
                learner, x[:n], self.dataset.y[self.fit_ids], x[n:], self.weights)
        scores[self.pair_ids] = predicted
        all_missing = np.ones(len(self.dataset.y), dtype=bool)
        all_missing[self.pair_ids] = missing[n:]
        if baseline:
            self.baselines[arm, learner] = scores, all_missing
        return scores, all_missing


def task_summary(by_task):
    return {metric: float(np.mean([row[metric] for row in by_task.values()]))
            for metric in METRICS}


def paired_intervals(tasks, base_tasks):
    order = sorted(tasks)
    assert order == sorted(base_tasks)
    rng = np.random.default_rng(reference.SEED)
    bootstrap = rng.integers(0, len(order), (10000, len(order)))
    result = {}
    for metric in METRICS:
        deltas = np.array([tasks[task][metric] - base_tasks[task][metric] for task in order])
        result[metric] = {"delta": float(deltas.mean()),
                          "paired_ci95": np.quantile(deltas[bootstrap].mean(axis=1), [.025, .975]).tolist()}
    return result
