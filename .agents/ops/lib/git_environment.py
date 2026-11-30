"""Keep an explicitly selected Git repository independent of the caller's."""

from __future__ import annotations

import os
from collections.abc import Mapping

GIT_REPOSITORY_ENV = frozenset(
    {
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_COMMON_DIR",
        "GIT_DIR",
        "GIT_GRAFT_FILE",
        "GIT_IMPLICIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_NAMESPACE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_PREFIX",
        "GIT_QUARANTINE_PATH",
        "GIT_REPLACE_REF_BASE",
        "GIT_SHALLOW_FILE",
        "GIT_WORK_TREE",
    }
)


def git_environment(env: Mapping[str, str] | None = None) -> dict[str, str]:
    return {
        key: value
        for key, value in (os.environ if env is None else env).items()
        if key not in GIT_REPOSITORY_ENV
    }
