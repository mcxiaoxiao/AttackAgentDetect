"""Open research tools for normalizing and comparing security behavior traces."""

from .api import fit_detector, list_methods, load_auditd, predict_modes, rank_candidates
from .bst import (
    BST_DIMENSIONS, BST_DIMENSIONS_BY_VERSION, BST_DIMENSIONS_V1, BST_DIMENSIONS_V2,
    BST_SCHEMA_VERSION,
    BSTDimension, BSTFingerprint, extract_bst,
)
from .evidence import LabeledEvidence, ModeScore, RankedCandidate, TraceEvidence

from .pairwise import BSTPairScorer, BSTTrace, SIX_FEATURE_NAMES

__version__ = "0.2.0"

__all__ = [
    "BST_DIMENSIONS",
    "BST_DIMENSIONS_BY_VERSION",
    "BST_DIMENSIONS_V1",
    "BST_DIMENSIONS_V2",
    "BST_SCHEMA_VERSION",
    "BSTDimension",
    "BSTPairScorer",
    "BSTTrace",
    "SIX_FEATURE_NAMES",
    "BSTFingerprint",
    "LabeledEvidence",
    "ModeScore",
    "RankedCandidate",
    "TraceEvidence",
    "__version__",
    "extract_bst",
    "fit_detector",
    "list_methods",
    "load_auditd",
    "predict_modes",
    "rank_candidates",
]
