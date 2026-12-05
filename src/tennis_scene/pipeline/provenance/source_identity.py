"""Source identity shared by the standard component and publication recipes."""

from __future__ import annotations

import subprocess
from pathlib import Path

from src.utils.checksum import dual_sha256
from src.utils.paths import PROJECT_ROOT


def source_commit() -> str:
    """Complete revision of the checkout that supplies the pipeline code."""
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True,
    ).strip()


def source_digests(source: Path) -> dict[str, str]:
    return {str(path.relative_to(source)): dual_sha256(path) for path in sorted(source.rglob("*.py"))}
