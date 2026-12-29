"""Training-fitted two-input, six-input and full B/S/T logistic scorers.

Callers supply task splits and training pairs. The package fits vocabularies,
scalar scaling and logistic weights on those inputs. It ships no fitted model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .bst import extract_bst
from .fingerprint_v2 import terminal_action

SIX_FEATURE_NAMES = (
    "command_1_2gram_cosine",
    "action_bigram_cosine",
    "abs_diff_log1p_length",
    "mean_log1p_length",
    "command_jaccard",
    "S6_command_trigram_cosine",
)


@dataclass(frozen=True)
class BSTTrace:
    """Ordered executable names with optional aligned action labels and seconds."""

    commands: tuple[str, ...]
    actions: tuple[str | None, ...] | None = None
    timestamps: tuple[float | None, ...] | None = None
    durations: tuple[float | None, ...] | None = None


def _tokens(items):
    return items


class BSTPairScorer:
    """Fit a compact LR on explicitly supplied training traces and pairs.

    ``configuration`` is 'two', 'six', or 'full'. All share a full-profile
    availability rule, using B/S or B/S/T according to ``use_timing``. Missing
    pairs receive fixed cosine scoring. ``rank`` applies the fallback to the
    whole gallery when any pair lacks required observations, as in the paper.
    Scores are ranking scores. Select thresholds and C on separate training
    validation tasks. This class does not perform the paper's nested protocol.
    """

    def __init__(
        self,
        *,
        configuration="full",
        use_timing=False,
        C=0.1,
        window=8,
        min_window_events=4,
        max_events=128,
        seed=20261111,
    ):
        if configuration not in {"two", "six", "full"}:
            raise ValueError("configuration must be two, six, or full")
        if not np.isfinite(C) or C <= 0:
            raise ValueError("C must be finite and positive")
        self.configuration, self.use_timing, self.C = configuration, use_timing, C
        self.window, self.min_window_events, self.max_events = (
            window,
            min_window_events,
            max_events,
        )
        self.seed = seed

    def _prepare(self, traces):
        if not traces:
            raise ValueError("at least one trace is required")
        profiles = [
            extract_bst(
                t.commands,
                actions=t.actions,
                timestamps=t.timestamps,
                durations=t.durations,
                window=self.window,
                min_window_events=self.min_window_events,
                max_events=self.max_events,
            )
            for t in traces
        ]
        scalar_ids = [
            k
            for b in ("BST" if self.use_timing else "BS")
            for k in profiles[0].columns[b]
        ]
        summaries_by_trace = [p.summary() for p in profiles]
        summaries = np.array(
            [
                [
                    summary[f"{k}.{stat}"]
                    for k in scalar_ids
                    for stat in ("mean", "sd", "trend")
                ]
                for summary in summaries_by_trace
            ],
            dtype=float,
        )
        observed = np.array(
            [
                [
                    any(summary[f"{k}.mean"] is not None for k in p.columns[b])
                    for b in ("BST" if self.use_timing else "BS")
                ]
                for p, summary in zip(profiles, summaries_by_trace)
            ],
            dtype=bool,
        ).all(axis=1)
        commands = [tuple(t.commands[: self.max_events]) for t in traces]
        actions = [
            tuple(terminal_action(c) for c in cs)
            if t.actions is None
            else tuple(t.actions[: self.max_events])
            for cs, t in zip(commands, traces)
        ]
        # Tuple ngrams preserve command boundaries even for punctuation in names.
        documents = [
            [list(cs) + list(zip(cs, cs[1:])) for cs in commands],
            [
                [
                    (a, b)
                    for a, b in zip(seq, seq[1:])
                    if a is not None and b is not None
                ]
                for seq in actions
            ],
            [list(zip(cs, cs[1:], cs[2:])) for cs in commands],
        ]
        return profiles, scalar_ids, summaries, observed, commands, documents

    def _encode(self, traces, *, fit=False):
        profiles, ids, summaries, observed, commands, docs = self._prepare(traces)
        # Convert ngram tuples to unambiguous strings for sklearn vocabularies.
        import json

        docs = [
            [
                [json.dumps(t, ensure_ascii=False) for t in document]
                for document in group
            ]
            for group in docs
        ]
        if fit:
            self.scalar_ids_ = tuple(ids)
            self.vocabularies_ = []
            matrices = []
            for documents in docs:
                vectorizer = TfidfVectorizer(analyzer=_tokens, lowercase=False)
                documents = [d or ["EMPTYTOKEN"] for d in documents]
                matrices.append(vectorizer.fit_transform(documents))
                self.vocabularies_.append(vectorizer)
            self.scalar_imputer_ = SimpleImputer(
                strategy="median", keep_empty_features=True
            )
            self.scalar_scaler_ = StandardScaler()
            scaled = self.scalar_scaler_.fit_transform(
                self.scalar_imputer_.fit_transform(summaries)
            )
        else:
            matrices = [
                v.transform([d or ["EMPTYTOKEN"] for d in documents])
                for v, documents in zip(self.vocabularies_, docs)
            ]
            scaled = self.scalar_scaler_.transform(
                self.scalar_imputer_.transform(summaries)
            )
        return scaled, observed, commands, matrices

    def _pairs(self, encoded, pairs):
        scaled, observed, commands, matrices = encoded
        pairs = np.asarray(pairs)
        if pairs.size == 0:
            return (
                np.empty((0, len(self.feature_names_))),
                np.array([], bool),
                np.array([]),
            )
        if (
            pairs.ndim != 2
            or pairs.shape[1] != 2
            or not np.issubdtype(pairs.dtype, np.integer)
        ):
            raise ValueError("pairs must be an N by 2 integer array")
        if (pairs < 0).any() or (pairs >= len(commands)).any():
            raise ValueError("pair index out of range")
        a, b = pairs.T
        cos = [np.asarray(m[a].multiply(m[b]).sum(axis=1)).ravel() for m in matrices]
        lengths = np.log1p([len(c) for c in commands])
        jac = [
            len(set(commands[i]) & set(commands[j]))
            / max(1, len(set(commands[i]) | set(commands[j])))
            for i, j in pairs
        ]
        six = np.column_stack(
            [
                cos[0],
                cos[1],
                abs(lengths[a] - lengths[b]),
                (lengths[a] + lengths[b]) / 2,
                jac,
                cos[2],
            ]
        )
        if self.configuration == "two":
            values = six[:, :2]
        elif self.configuration == "six":
            values = six
        else:
            difference = (
                abs(scaled[a] - scaled[b])
                .reshape(len(pairs), len(self.scalar_ids_), 3)
                .mean(axis=2)
            )
            values = np.column_stack([six, difference])
        return values, ~(observed[a] & observed[b]), (cos[0] + cos[1]) / 2

    def fit(self, traces: Sequence[BSTTrace], pairs, labels, *, sample_weight=None):
        """Fit from training traces and N index pairs with binary match labels."""
        traces = list(traces)
        encoded = self._encode(traces, fit=True)
        self.feature_names_ = (
            SIX_FEATURE_NAMES[:2]
            if self.configuration == "two"
            else SIX_FEATURE_NAMES
            + (self.scalar_ids_ if self.configuration == "full" else ())
        )
        values, missing, _ = self._pairs(encoded, pairs)
        y = np.asarray(labels)
        if y.ndim != 1 or len(y) != len(values) or set(y.tolist()) != {0, 1}:
            raise ValueError("labels must align with pairs and contain both 0 and 1")
        if sample_weight is not None:
            sample_weight = np.asarray(sample_weight, dtype=float)
            if (
                sample_weight.shape != y.shape
                or not np.isfinite(sample_weight).all()
                or (sample_weight <= 0).any()
            ):
                raise ValueError(
                    "sample_weight must contain one finite positive weight per pair"
                )
        # Train all supplied pairs with training-only median imputation. Missing
        # blocks control prediction fallback and remain visible in diagnostics.
        self.pair_scaler_ = StandardScaler().fit(values)
        self.classifier_ = LogisticRegression(
            C=self.C,
            solver="liblinear",
            class_weight="balanced",
            max_iter=3000,
            random_state=self.seed,
        )
        self.classifier_.fit(
            self.pair_scaler_.transform(values), y, sample_weight=sample_weight
        )
        self.training_pairs_ = len(y)
        self.training_missing_pairs_ = int(missing.sum())
        return self

    def transform_pairs(self, traces, pairs):
        """Return unscaled named pair features and missing-block flags."""
        self._check_fitted()
        values, missing, _ = self._pairs(self._encode(list(traces)), pairs)
        return values, missing

    def _check_fitted(self):
        if not hasattr(self, "classifier_"):
            raise ValueError("fit the scorer on training pairs first")

    def predict_pairs(self, traces, pairs):
        """Return per-pair scores with fixed-cosine fallback for missing blocks."""
        self._check_fitted()
        values, missing, base = self._pairs(self._encode(list(traces)), pairs)
        if not len(values):
            return np.array([])
        scores = self.classifier_.predict_proba(self.pair_scaler_.transform(values))[
            :, 1
        ]
        return np.where(missing, base, scores)

    def rank(self, query: BSTTrace, candidates: Sequence[BSTTrace]):
        """Return candidate indices and scores, descending with stable ties."""
        self._check_fitted()
        if not candidates:
            return []
        traces = [query, *candidates]
        pairs = [(0, i) for i in range(1, len(traces))]
        values, missing, base = self._pairs(self._encode(traces), pairs)
        scores = (
            base
            if missing.any()
            else self.classifier_.predict_proba(self.pair_scaler_.transform(values))[
                :, 1
            ]
        )
        return [(int(i), float(scores[i])) for i in np.argsort(-scores, kind="stable")]
