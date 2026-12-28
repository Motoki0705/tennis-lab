"""Feature storage on meiji-ia, shared by extraction and flow matching."""

import os
import re
import sys
from pathlib import Path


def _checked_user(version: str) -> str:
    user = os.environ["USER"]
    for part in (user, version):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", part):
            raise ValueError(f"Invalid feature path component: {part!r}")
    return user


def feature_directory(version: str) -> Path:
    """The local disk of the host."""
    user = _checked_user(version)
    return Path("/var/tmp") / user / "mono_scene_fm_features" / version


def shared_feature_directory(version: str) -> Path:
    """NFS. The copy that stays."""
    user = _checked_user(version)
    return Path("/hpc_share") / user / "data/mono_scene_fm_features" / version


if __name__ == "__main__":
    (version,) = sys.argv[1:]
    print(feature_directory(version))
