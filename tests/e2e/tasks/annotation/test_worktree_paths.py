from __future__ import annotations

import subprocess
from pathlib import Path

from src.tasks.base.annotation.paths import AnnotationLayout


def test_worktree_and_main_resolve_same_root(tmp_path: Path) -> None:
    main = tmp_path / "main"
    subprocess.run(["git", "init", "-q", str(main)], check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.test",
            "commit",
            "--allow-empty",
            "-qm",
            "base",
        ],
        cwd=main,
        check=True,
    )
    worktree = main / ".claude/worktrees/test"
    subprocess.run(
        ["git", "worktree", "add", "-q", "-b", "test", str(worktree)],
        cwd=main,
        check=True,
    )
    assert AnnotationLayout.production(main) == AnnotationLayout.production(worktree)
    assert (
        AnnotationLayout.production(worktree).root == main / "outputs/chat_annotation"
    )
