"""Feature storage on meiji-ia, shared by extraction and flow matching."""

import os
import re
import sys
from pathlib import Path


def shared_feature_directory(version: str) -> Path:
    """On NFS, the only disk of the server that may hold data."""
    user = os.environ["USER"]
    for part in (user, version):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", part):
            raise ValueError(f"Invalid feature path component: {part!r}")
    return Path("/hpc_share") / user / "data/mono_scene_fm_features" / version


if __name__ == "__main__":
    (version,) = sys.argv[1:]
    print(shared_feature_directory(version))
