"""Worker tree setup survives a checkout interrupted by its time limit (#4320).

A real Git repository is used: the contract is about Git's worktree state, and a
mocked Git would not show whether the half-written checkout is really repaired.
"""

from __future__ import annotations

import importlib
import json
import subprocess
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from tests.support.agents_ops.runtime_dev import use_repository

OPS = Path(__file__).resolve().parents[3] / ".agents/ops"


def run(*args: str, cwd: Path) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = (tmp_path / "main").resolve()
    root.mkdir()
    run("init", "-q", "-b", "main", cwd=root)
    run("config", "user.email", "test@example.invalid", cwd=root)
    run("config", "user.name", "test", cwd=root)
    for n in range(20):
        (root / f"file{n}.txt").write_text(f"content {n}\n")
    run("add", ".", cwd=root)
    run("commit", "-q", "-m", "base", cwd=root)
    use_repository(monkeypatch, root)
    return root


@pytest.fixture
def snapshot(repo: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(OPS))
    module = importlib.import_module("parent.snapshot")
    calls: list[tuple[str, ...]] = []

    def storage(*args: str) -> Any:
        calls.append(args)
        return SimpleNamespace(
            run=lambda **_: SimpleNamespace(returncode=0),
        )

    # Storage tiers need real D:/E: roots; this test is about the Git checkout.
    monkeypatch.setattr(module, "child_command", storage)
    module.storage_calls = calls  # type: ignore[attr-defined]
    return module


def worktree_lock(repo: Path, tree: Path) -> str | None:
    for entry in run("worktree", "list", "--porcelain", cwd=repo).split("\n\n"):
        lines = entry.splitlines()
        if lines and lines[0] == f"worktree {tree}":
            locked = [line for line in lines if line.startswith("locked")]
            return locked[0].removeprefix("locked").strip() if locked else None
    raise AssertionError(f"{tree} is not registered")


def interrupt_checkout(
    snapshot: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> list[tuple[str, ...]]:
    """Register the worktree as `worktree add` does, then time out before checkout."""
    real: Callable[..., bytes] = snapshot.git
    adds: list[tuple[str, ...]] = []

    def git(*args: str, **kwargs: Any) -> bytes:
        if args[:2] == ("worktree", "add"):
            adds.append(args)
            real("worktree", "add", "--no-checkout", *args[2:], **kwargs)
            raise subprocess.TimeoutExpired(["git", *args], kwargs["timeout"])
        return real(*args, **kwargs)

    monkeypatch.setattr(snapshot, "git", git)
    return adds


def test_new_worker_tree_is_clean_unlocked_and_at_base(
    repo: Path, snapshot: ModuleType, tmp_path: Path
) -> None:
    tree = repo / ".claude/worktrees/parent-1-issue-2-primary"
    snapshot.prepare_worker_tree(tree, "codex/w", "main", tmp_path / "state")

    base = run("rev-parse", "main", cwd=repo).strip()
    assert run("rev-parse", "HEAD", cwd=tree).strip() == base
    assert run("status", "--porcelain", cwd=tree) == ""
    assert worktree_lock(repo, tree) is None
    assert snapshot.storage_calls == [  # type: ignore[attr-defined]
        ("storage-tier", "--repo", str(repo), "prepare-worktree", str(tree))
    ]


def test_timed_out_checkout_is_resumed_by_resending_the_same_setup(
    repo: Path,
    snapshot: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tree = repo / ".claude/worktrees/parent-1-issue-2-primary"
    state = tmp_path / "state"
    adds = interrupt_checkout(snapshot, monkeypatch)

    with pytest.raises(ValueError, match="resend the same delegation") as refused:
        snapshot.prepare_worker_tree(tree, "codex/w", "main", state)
    assert "900 seconds" in str(refused.value)
    assert len(adds) == 1
    # The half-made tree is what the feedback observed: registered, locked by
    # the interrupted setup, with the files missing from its checkout.
    assert worktree_lock(repo, tree) == snapshot.SETUP_LOCK_REASON
    assert not (tree / "file0.txt").exists()
    assert snapshot.storage_calls == []  # type: ignore[attr-defined]

    snapshot.prepare_worker_tree(tree, "codex/w", "main", state)

    assert len(adds) == 1, "the retry must reuse the registered worktree"
    assert (tree / "file19.txt").read_text() == "content 19\n"
    assert run("status", "--porcelain", cwd=tree) == ""
    assert run("rev-parse", "HEAD", cwd=tree) == run("rev-parse", "main", cwd=repo)
    assert worktree_lock(repo, tree) is None
    assert len(snapshot.storage_calls) == 1  # type: ignore[attr-defined]


def test_lock_owned_by_someone_else_is_never_reset(
    repo: Path,
    snapshot: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tree = repo / ".claude/worktrees/parent-1-issue-2-primary"
    state = tmp_path / "state"
    real = snapshot.git
    interrupt_checkout(snapshot, monkeypatch)
    with pytest.raises(ValueError, match="resend"):
        snapshot.prepare_worker_tree(tree, "codex/w", "main", state)
    monkeypatch.setattr(snapshot, "git", real)
    run("worktree", "unlock", str(tree), cwd=repo)
    run("worktree", "lock", "--reason", "kept by a human", str(tree), cwd=repo)
    (tree / "notes.txt").write_text("human work\n")

    with pytest.raises(ValueError, match="locked \\(kept by a human\\)"):
        snapshot.prepare_worker_tree(tree, "codex/w", "main", state)

    assert worktree_lock(repo, tree) == "kept by a human"
    assert (tree / "notes.txt").read_text() == "human work\n"
    assert not (tree / "file0.txt").exists()


def test_interrupted_setup_with_a_different_reservation_is_refused(
    repo: Path,
    snapshot: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tree = repo / ".claude/worktrees/parent-1-issue-2-primary"
    state = tmp_path / "state"
    interrupt_checkout(snapshot, monkeypatch)
    with pytest.raises(ValueError, match="resend"):
        snapshot.prepare_worker_tree(tree, "codex/w", "main", state)
    (repo / "later.txt").write_text("later\n")
    run("add", ".", cwd=repo)
    run("commit", "-q", "-m", "later", cwd=repo)

    with pytest.raises(ValueError, match="bound to a different base"):
        snapshot.prepare_worker_tree(tree, "codex/w", "main", state)

    assert worktree_lock(repo, tree) == snapshot.SETUP_LOCK_REASON
    intent = next((state / "worker-setup").iterdir())
    assert json.loads(intent.read_text())["worktree"] == str(tree)
