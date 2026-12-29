"""Selectable B/S/T measurements with versioned public column identifiers."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from .fingerprint_v2 import (
    B_NAMES,
    S_NAMES,
    T_NAMES,
    action_sequence_tokens,
    action_trigram_tokens,
    command_bigram_tokens,
    command_trigram_tokens,
    fingerprint_matrix,
    terminal_action,
    summarize,
)

BST_SCHEMA_VERSION = "bst-3"
_LEGACY_BLOCKS = {"B": B_NAMES, "S": S_NAMES, "T": T_NAMES}
# Preserve the published bst-1 mapping and profile for callers that name it.
_BST1_DEFAULT = (
    "B2",
    "B5",
    "B6",
    "B7",
    "S1",
    "S2",
    "S5",
    "S6",
    "S7",
    "T1",
    "T2",
    "T3",
    "T5",
    "T6",
)
# Preserve bst-2's published ID mapping and selected profile.
_BST2_DEFAULT = (
    "B2",
    "B6",
    "B7",
    "S6",
    "S7",
    "S8",
    "S9",
    "S11",
    "T3",
    "T9",
)
# The bst-3 default is the 14-dimension profile selected by pair-over-single
# margin across the 2026-12-01 expansion finalists and confirmed over 100 draws.
# Its B4/B5/S8/T10 additions keep every CTH and AIT arm above the fixed Baseline.
_BST3_DEFAULT = (
    "B2",
    "B7",
    "B4",
    "B5",
    "S1",
    "S6",
    "S7",
    "S8",
    "S9",
    "S11",
    "T3",
    "T9",
    "T1",
    "T10",
)
_LEGACY_SIGNATURES = {"S": ("S10", "S11", "S12", "S13", "S14")}
_SIGNATURE_KINDS = {
    "S10": "action_trigram_tfidf_signature",
    "S11": "command_trigram_tfidf_signature",
    "S12": "command_bigram_tfidf_signature",
    "S13": "baseline_residualized_command_bigram_tfidf_signature",
    "S14": "action_order_lcs_signature",
}
_DESCRIPTIONS = {
    "B1": "Distinct command share",
    "B2": "Command-name entropy",
    "B3": "Dominant-command share",
    "B4": "Adjacent action-switch share",
    "B5": "Next-action conditional entropy",
    "B6": "Longest same-action run share",
    "B7": "Mapped action-bigram repetition",
    "B8": "Adjacent identical-command share",
    "B9": "Action-category entropy",
    "S1": "First-seen command share",
    "S2": "Long-revisit share",
    "S3": "Normalized log revisit span",
    "S4": "Three-action A-B-A return share",
    "S5": "Four-action first-to-last return share",
    "S6": "Command-bigram reuse share",
    "S7": "Command-trigram reuse share",
    "S8": "Preceding-window action distribution divergence",
    "S9": "Action-trigram reuse share",
    "S10": "Action-trigram TF-IDF signature",
    "S11": "Command-trigram TF-IDF signature",
    "S12": "Command-bigram TF-IDF signature",
    "S13": "Baseline-residualized command-bigram TF-IDF signature",
    "S14": "Action-category order signature",
    "T1": "Median log launch gap",
    "T2": "Log launch-gap interquartile range",
    "T3": "Launch-gap burstiness",
    "T4": "Launch gaps of at most one second",
    "T5": "Launch gaps of at least ten seconds",
    "T6": "Lag-one log launch-gap correlation",
    "T7": "Median log event duration",
    "T8": "Median log idle interval",
    "T9": "Repeat-versus-switch launch-gap contrast",
    "T10": "Relative repeat-versus-switch launch-gap contrast",
}


@dataclass(frozen=True)
class BSTDimension:
    id: str
    legacy_id: str
    name: str
    enabled_by_default: bool
    representation: str = "window_scalar"


def _catalog(
    default_legacy, scalar_blocks, signatures=None
) -> tuple[BSTDimension, ...]:
    signatures = signatures or {}
    entries = []
    for block, scalar_ids in scalar_blocks.items():
        feature_kinds = {
            **{item: "window_scalar" for item in scalar_ids},
            **{item: _SIGNATURE_KINDS[item] for item in signatures.get(block, ())},
        }
        all_ids = tuple(scalar_ids) + tuple(signatures.get(block, ()))
        default = [legacy for legacy in default_legacy if legacy in feature_kinds]
        ordered = default + [legacy for legacy in all_ids if legacy not in default]
        for column, legacy in enumerate(ordered, 1):
            entries.append(
                BSTDimension(
                    f"{block}{column}",
                    legacy,
                    _DESCRIPTIONS[legacy],
                    legacy in default,
                    feature_kinds[legacy],
                )
            )
    return tuple(entries)


_BST1_BLOCKS = {
    block: tuple(item for item in ids if int(item[1:]) <= 8)
    for block, ids in _LEGACY_BLOCKS.items()
}
BST_DIMENSIONS_V1 = _catalog(_BST1_DEFAULT, _BST1_BLOCKS)
BST_DIMENSIONS_V2 = _catalog(_BST2_DEFAULT, _LEGACY_BLOCKS, _LEGACY_SIGNATURES)
BST_DIMENSIONS = _catalog(_BST3_DEFAULT, _LEGACY_BLOCKS, _LEGACY_SIGNATURES)
BST_DIMENSIONS_BY_VERSION = {
    "bst-1": BST_DIMENSIONS_V1,
    "bst-2": BST_DIMENSIONS_V2,
    "bst-3": BST_DIMENSIONS,
}
_PUBLIC_IDS_BY_VERSION = {
    version: frozenset(item.id for item in dimensions)
    for version, dimensions in BST_DIMENSIONS_BY_VERSION.items()
}


@dataclass(frozen=True)
class BSTFingerprint:
    """Selected window columns and the input coverage audit."""

    schema_version: str
    columns: dict[str, tuple[str, ...]]
    blocks: dict[str, np.ndarray] | None
    audit: dict
    signatures: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def summary(self) -> dict[str, float | None]:
        """Return scalar mean, population SD and position trend by public ID.

        Missing measurements and one-window trends are None. Signatures stay
        in ``signatures`` because they require a pairwise comparison.
        """
        output = {}
        for block, columns in self.columns.items():
            values = (
                summarize(self.blocks[block])
                if self.blocks is not None
                else np.full(3 * len(columns), np.nan)
            )
            for index, column in enumerate(columns):
                for j, statistic in enumerate(("mean", "sd", "trend")):
                    value = values[3 * index + j]
                    output[f"{column}.{statistic}"] = (
                        float(value) if np.isfinite(value) else None
                    )
        return output

    def to_dict(self) -> dict:
        """Export a JSON-compatible object, encoding missing values as null."""
        blocks = (
            None
            if self.blocks is None
            else {
                block: [
                    [float(v) if np.isfinite(v) else None for v in row]
                    for row in matrix
                ]
                for block, matrix in self.blocks.items()
            }
        )
        return {
            "schema_version": self.schema_version,
            "columns": {key: list(value) for key, value in self.columns.items()},
            "blocks": blocks,
            "signatures": {k: list(v) for k, v in self.signatures.items()},
            "summary": self.summary(),
            "audit": dict(self.audit),
        }


def extract_bst(
    symbols: Sequence[str],
    actions: Sequence[str | None] | None = None,
    timestamps: Sequence[float | None] | None = None,
    durations: Sequence[float | None] | None = None,
    *,
    extra_dimensions: Iterable[str] | Literal["all"] = (),
    schema_version: str = BST_SCHEMA_VERSION,
    window: int = 8,
    min_window_events: int = 4,
    max_events: int = 128,
) -> BSTFingerprint:
    """Extract the default profile and opt-in public IDs in schema order.

    Pass a public ID, an iterable of IDs, or `"all"` for every candidate.
    Consult `BST_DIMENSIONS` to map stable public IDs to legacy paper IDs.
    Unobserved measurements remain NaN. If there is no observable window,
    the result still carries the requested columns and the coverage audit.
    """
    for name, value in (
        ("window", window),
        ("min_window_events", min_window_events),
        ("max_events", max_events),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if min_window_events > window:
        raise ValueError("min_window_events must be at most window")
    if isinstance(symbols, (str, bytes)) or any(
        not isinstance(v, str) for v in symbols
    ):
        raise TypeError("symbols must be a sequence of command strings")
    for name, values in (
        ("actions", actions),
        ("timestamps", timestamps),
        ("durations", durations),
    ):
        if values is not None and len(values) != len(symbols):
            raise ValueError(f"{name} must align one-to-one with symbols")
    if actions is not None and any(
        v is not None and not isinstance(v, str) for v in actions
    ):
        raise TypeError("actions must contain strings or None")
    for name, values in (("timestamps", timestamps), ("durations", durations)):
        if values is not None:
            try:
                finite = all(
                    v is None
                    or (
                        np.isfinite(float(v)) and (name != "durations" or float(v) >= 0)
                    )
                    for v in values
                )
            except (TypeError, ValueError, OverflowError):
                finite = False
            if not finite:
                raise ValueError(
                    f"{name} must contain finite numbers or None, with nonnegative durations"
                )
    if schema_version not in BST_DIMENSIONS_BY_VERSION:
        raise ValueError(f"Unknown B/S/T schema version: {schema_version}")
    schema = BST_DIMENSIONS_BY_VERSION[schema_version]
    known_ids = _PUBLIC_IDS_BY_VERSION[schema_version]
    defaults = {item.id for item in schema if item.enabled_by_default}
    if isinstance(extra_dimensions, str):
        extras = known_ids if extra_dimensions == "all" else {extra_dimensions}
    else:
        extras = set(extra_dimensions)
    unknown = extras - known_ids
    if unknown:
        raise ValueError(f"Unknown {schema_version} dimension IDs: {sorted(unknown)}")

    chosen = {
        block: tuple(
            item
            for item in schema
            if item.id.startswith(block) and (item.id in defaults or item.id in extras)
        )
        for block in _LEGACY_BLOCKS
    }
    columns = {
        block: tuple(
            item.id for item in items if item.representation == "window_scalar"
        )
        for block, items in chosen.items()
    }
    signatures_to_emit = {
        item.id
        for items in chosen.values()
        for item in items
        if item.representation != "window_scalar"
    }
    normalized_actions = (
        [terminal_action(str(symbol)) for symbol in symbols[:max_events]]
        if actions is None
        else list(actions[:max_events])
    )
    signatures = {}
    for block_items in chosen.values():
        for item in block_items:
            if item.id not in signatures_to_emit:
                continue
            if item.legacy_id == "S10":
                tokens = action_trigram_tokens(normalized_actions)
            elif item.legacy_id == "S14":
                tokens = action_sequence_tokens(normalized_actions)
            elif item.legacy_id == "S11":
                tokens = command_trigram_tokens(symbols[:max_events])
            else:
                tokens = command_bigram_tokens(symbols[:max_events])
            signatures[item.id] = tokens
    full, audit = fingerprint_matrix(
        symbols,
        actions=actions,
        timestamps=timestamps,
        durations=durations,
        window=window,
        min_window_events=min_window_events,
        max_events=max_events,
    )
    if full is None:
        return BSTFingerprint(schema_version, columns, None, audit, signatures)
    blocks = {
        block: full[block][
            :,
            [
                _LEGACY_BLOCKS[block].index(item.legacy_id)
                for item in items
                if item.representation == "window_scalar"
            ],
        ]
        for block, items in chosen.items()
    }
    return BSTFingerprint(schema_version, columns, blocks, audit, signatures)
