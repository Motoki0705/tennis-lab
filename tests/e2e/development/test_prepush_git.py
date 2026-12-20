from __future__ import annotations

import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest

from scripts.ci_metrics import prepush

ROOT = Path(__file__).resolve().parents[3]
ARCHITECTURE = "tests/e2e/development/test_architecture_boundaries.py"


@pytest.fixture
def git(tmp_path: Path) -> Callable[..., str]:
    def run(*args: str) -> str:
        return subprocess.check_output(
            ["git", "-c", "core.hooksPath=/dev/null", *args],
            cwd=tmp_path,
            stderr=subprocess.PIPE,
            text=True,
        ).strip()

    run("init", "-b", "main")
    run("config", "user.name", "Test")
    run("config", "user.email", "test@example.com")
    run("config", "commit.gpgSign", "false")
    return run


def test_diff_excludes_main_only_changes_and_includes_both_rename_paths(
    tmp_path: Path, git: Callable[..., str]
) -> None:
    before = "before\nrename.py"
    after = "after rename.py"
    (tmp_path / before).write_text("print('example')\n")
    git("add", "--", before)
    git("commit", "-m", "base")
    git("branch", "work")
    (tmp_path / "main-only.py").touch()
    git("add", "main-only.py")
    git("commit", "-m", "main change")
    git("update-ref", "refs/remotes/origin/main", "main")
    git("switch", "work")
    git("mv", "--", before, after)
    git("commit", "-m", "work change")
    (tmp_path / "uncommitted.py").touch()
    git("add", "uncommitted.py")

    assert set(prepush.changed_paths(tmp_path, "origin/main", "HEAD")) == {
        before,
        after,
    }


def test_gitlink_update_requests_checks_even_when_git_ignores_submodules(
    tmp_path: Path, git: Callable[..., str]
) -> None:
    path = "third_party/nht"
    # Gitlinks can point to commits in a separate repo with no working-tree checkout.
    for oid in ("a" * 40, "b" * 40):
        git("update-index", "--add", "--cacheinfo", f"160000,{oid},{path}")
        git("commit", "-m", "record submodule revision")

    git("config", "diff.ignoreSubmodules", "all")
    assert git("diff", "--name-only", "HEAD^...HEAD") == ""
    changed = prepush.changed_paths(tmp_path, "HEAD^", "HEAD")
    assert changed == [path]
    selected, _ = prepush.select_tests(ROOT, changed)
    assert ARCHITECTURE in selected


def test_missing_base_is_a_selection_error(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as error:
        prepush.main(["--base", "refs/heads/missing-prepush-base", "--list"])

    assert error.value.code == 2
    assert "cannot determine changed paths" in capsys.readouterr().err
