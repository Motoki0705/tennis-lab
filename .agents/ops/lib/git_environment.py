"""Keep an explicitly selected Git repository independent of the caller's."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping
from pathlib import Path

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


class CheckoutUnavailable(ValueError):
    """Git could not identify a checkout's common directory."""


def common_directory(root: Path) -> Path:
    try:
        common = subprocess.check_output(
            [
                "git",
                "-C",
                str(root),
                "rev-parse",
                "--path-format=absolute",
                "--git-common-dir",
            ],
            text=True,
            stderr=subprocess.PIPE,
            env=git_environment(),
        ).strip()
    except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
        raise CheckoutUnavailable("Git could not locate the checkout") from exc
    return Path(common)
