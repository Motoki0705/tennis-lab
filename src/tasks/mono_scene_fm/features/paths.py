"""Host-local meiji-ia feature storage shared by extraction and flow matching."""

import os
import re
import sys
from pathlib import Path


def feature_directory(version: str) -> Path:
    user = os.environ["USER"]
    for part in (user, version):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", part):
            raise ValueError(f"Invalid feature path component: {part!r}")
    return Path("/var/tmp") / user / "mono_scene_fm_features" / version


if __name__ == "__main__":
    (version,) = sys.argv[1:]
    print(feature_directory(version))
