"""Historical import path for the shared fixed command profile."""

from attackagent._command_profile import (
    COMMAND_PROFILE_TAXONOMY,
    NUM_PROFILE,
    PROFILE_INDEX,
    canonicalize_command,
    command_presence_vector,
    command_profile_vector,
)

__all__ = [
    "COMMAND_PROFILE_TAXONOMY", "NUM_PROFILE", "PROFILE_INDEX", "canonicalize_command",
    "command_presence_vector", "command_profile_vector",
]
