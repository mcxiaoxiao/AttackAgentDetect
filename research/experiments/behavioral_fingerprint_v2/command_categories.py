"""Historical import path for the shared command categories."""

from attackagent._command_categories import (
    CATEGORY_LIST,
    COMMAND_CATEGORIES,
    COMMAND_TO_CATEGORY,
    NUM_CATEGORIES,
    categorize_command,
    categorize_sequence,
)

__all__ = [
    "CATEGORY_LIST", "COMMAND_CATEGORIES", "COMMAND_TO_CATEGORY", "NUM_CATEGORIES",
    "categorize_command", "categorize_sequence",
]
