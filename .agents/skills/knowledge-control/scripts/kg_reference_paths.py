"""Resolve repository paths for ordinary and pinned sparse validation."""
from __future__ import annotations

import os
import re
import subprocess
from collections.abc import Callable
from pathlib import Path


def pinned_path_exists(root: Path, commit: str) -> Callable[[Path], bool]:
    """Use the checked-out commit's trees and regular files, even when omitted."""
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("--reference-tree requires a full commit SHA")

    def git(*args: str) -> bytes:
        try:
            return subprocess.check_output(
                ["git", "--no-replace-objects", *args], cwd=root, stderr=subprocess.PIPE, timeout=30,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise ValueError("cannot read the pinned reference tree") from exc

    if git("rev-parse", "--show-prefix").strip() or git("rev-parse", "HEAD").decode().strip() != commit:
        raise ValueError("--reference-tree must be the checked-out repository HEAD")
    paths = set()
    for entry in git("ls-tree", "-rzt", commit).split(b"\0"):
        if not entry:
            continue
        metadata, name = entry.split(b"\t", 1)
        if metadata.split(b" ", 1)[0] in {b"040000", b"100644", b"100755"}:
            paths.add(os.fsdecode(name))

    def exists(target: Path) -> bool:
        if not target.is_relative_to(root):
            return False
        return target == root or target.relative_to(root).as_posix() in paths

    return exists
