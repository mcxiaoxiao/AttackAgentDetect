"""Shared selected dimensions and output location for the manuscript rerun."""

from pathlib import Path
import os

from attackagent.bst import BST_DIMENSIONS

PRIMARY_LEARNER = "compact-auto"
REJECTION_BUDGET = 0.75
SELECTED_DIMENSIONS = tuple(dimension for dimension in BST_DIMENSIONS
                            if dimension.enabled_by_default)
LEGACY_IDS = tuple(dimension.legacy_id for dimension in SELECTED_DIMENSIONS)
PUBLIC_IDS = tuple(dimension.id for dimension in SELECTED_DIMENSIONS)
SCALAR_DIMENSIONS = tuple(dimension for dimension in SELECTED_DIMENSIONS
                          if dimension.representation == "window_scalar")
SIGNATURE_DIMENSIONS = tuple(dimension for dimension in SELECTED_DIMENSIONS
                             if dimension.representation != "window_scalar")
SCALAR_LEGACY_IDS = tuple(dimension.legacy_id for dimension in SCALAR_DIMENSIONS)
SIGNATURE_LEGACY_IDS = tuple(dimension.legacy_id for dimension in SIGNATURE_DIMENSIONS)
SCALAR_BS_LEGACY_IDS = tuple(item for item in SCALAR_LEGACY_IDS if item[0] in "BS")
SCALAR_PUBLIC_IDS = tuple(dimension.id for dimension in SCALAR_DIMENSIONS)
SIGNATURE_PUBLIC_IDS = tuple(dimension.id for dimension in SIGNATURE_DIMENSIONS)
PAPER_OUT = os.environ.get("ATTACKAGENT_PAPER_BST_OUT")


def output_path(default: Path, name: str) -> Path:
    return Path(PAPER_OUT) / name if PAPER_OUT else default


def selected_blocks(blocks, names="BST"):
    return {name: blocks[name][:, [int(item[1:]) - 1
                                   for item in SCALAR_LEGACY_IDS if item[0] == name]]
            for name in names}
