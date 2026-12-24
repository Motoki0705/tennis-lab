"""Real bind mounts below an expired worktree must survive its removal."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

OPS = Path(__file__).resolve().parents[3] / ".agents/ops"

SCRIPT = r"""
import json, subprocess, sys
from pathlib import Path
from worktree_cleanup.inventory import identity, remove_tree
from worktree_cleanup.storage import CleanupError

tree, outside, kind = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
name = 'directory' if kind == 'directory' else 'file'
point = tree / 'inner' / name
subprocess.run(['mount', '--bind', str(outside / name), str(point)], check=True)
errors = []
for mounted in (True, False):
    try:
        remove_tree(tree, identity(tree))
    except (OSError, CleanupError) as exc:
        errors.append(str(exc))
    if mounted:
        subprocess.run(['umount', str(point)], check=True)
print(json.dumps(errors))
"""


@pytest.mark.parametrize("kind", ["directory", "file"])
def test_a_bind_mount_is_refused_and_removal_resumes_once_it_is_gone(
    tmp_path: Path, private_mount_namespace: None, kind: str
) -> None:
    tree, outside = tmp_path / "tree", tmp_path / "outside"
    for base in (tree / "inner", outside):
        (base / "directory").mkdir(parents=True)
        (base / "file").write_text(base.name)
    (outside / "directory/data").write_text("external")
    (outside / "directory").chmod(0o555)
    result = subprocess.run(
        [
            "unshare",
            "--user",
            "--map-root-user",
            "--mount",
            "--propagation",
            "private",
            sys.executable,
            "-c",
            SCRIPT,
            str(tree),
            str(outside),
            kind,
        ],
        capture_output=True,
        text=True,
        env=dict(os.environ, PYTHONPATH=str(OPS)),
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert (outside / "directory/data").read_text() == "external"
    assert (outside / "directory").stat().st_mode & 0o777 == 0o555
    assert (outside / "file").read_text() == "outside"
    (error,) = json.loads(result.stdout)
    assert "./inner" in error and f"'{kind}'" in error, error
    assert not tree.exists()
