"""Expiry empties trees it may not enter yet, and nothing outside of them."""

from __future__ import annotations

import errno
import importlib
import os
import stat
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

OPS = Path(__file__).resolve().parents[3] / ".agents/ops"


@pytest.fixture
def inventory(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.syspath_prepend(str(OPS))
    return importlib.import_module("worktree_cleanup.inventory")


@pytest.fixture
def tree(tmp_path: Path) -> Iterator[Path]:
    path = tmp_path / "tree"
    path.mkdir()
    yield path
    # Pytest's own cleanup neither opens what a failed case left closed nor
    # survives its depth.
    while (path / "deep/deep").exists():
        (path / "deep/deep").rename(path / "next")
        (path / "deep").rmdir()
        (path / "next").rename(path / "deep")
    for directory, names, _ in os.walk(tmp_path):
        for name in names:
            if not (entry := Path(directory, name)).is_symlink():
                entry.chmod(0o700)


def clear(inventory: Any, path: Path, **options: Any) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        inventory.clear_directory(fd, **options)
    finally:
        os.close(fd)


def mode(path: Path) -> int:
    return stat.S_IMODE(path.lstat().st_mode)


@pytest.mark.parametrize("closed", [0o555, 0o000, 0o600])
def test_closed_directories_are_removed_without_touching_anything_they_link_to(
    inventory: Any, tree: Path, tmp_path: Path, closed: int
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "file").write_text("keep")
    (outside / "file").chmod(0o444)
    inner = tree / "generation/inner"
    inner.mkdir(parents=True)
    (inner / "module.py").write_text("frozen copy")
    (inner / "module.py").chmod(0o444)
    (inner / "to-directory").symlink_to(outside, target_is_directory=True)
    (inner / "to-file").symlink_to(outside / "file")
    (inner / "dangling").symlink_to(outside / "missing")
    os.link(outside / "file", inner / "hardlink")
    outside.chmod(0o555)
    inner.chmod(closed)
    inner.parent.chmod(closed)

    clear(inventory, tree)

    assert os.listdir(tree) == []
    assert (mode(outside), mode(outside / "file")) == (0o555, 0o444)
    assert os.listdir(outside) == ["file"]
    assert (outside / "file").read_text() == "keep"
    assert (outside / "file").stat().st_nlink == 1


@pytest.mark.parametrize("permissions", [0o500, 0o700])
@pytest.mark.parametrize("moment", ["before_open", "after_open", "before_chmod"])
@pytest.mark.parametrize("kind", ["hardlink", "directory", "symlink"])
def test_an_entry_swapped_for_an_outside_one_is_neither_opened_up_nor_emptied(
    inventory: Any,
    tree: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    moment: str,
    permissions: int,
) -> None:
    """Every moment lies between listing the directory and changing its mode.

    A read-only victim shows a changed mode, a writable one lost contents.
    """
    target, victim = tree / "closed", tmp_path / "victim"
    target.mkdir(mode=0o000)
    if kind == "hardlink":
        victim.write_text("keep")
    else:
        victim.mkdir()
        (victim / "file").write_text("keep")
    victim.chmod(permissions)
    before = victim.stat()
    moved = tmp_path / "moved-away"
    real_open, real_chmod = os.open, os.chmod

    def swap() -> None:
        real_chmod(target, 0o700)  # Moving a directory rewrites its "..".
        target.rename(moved)
        real_chmod(moved, 0o000)
        if kind == "hardlink":
            os.link(victim, target)
        elif kind == "symlink":
            target.symlink_to(victim, target_is_directory=True)
        else:
            real_chmod(victim, 0o700)
            victim.rename(target)
            real_chmod(target, permissions)

    def racing_chmod(path: Any, *args: Any, **kwargs: Any) -> None:
        if moment == "before_chmod" and not moved.exists():
            swap()
        real_chmod(path, *args, **kwargs)

    def racing_open(path: Any, *args: Any, **kwargs: Any) -> int:
        if path != "closed" or moment == "before_chmod" or moved.exists():
            return real_open(path, *args, **kwargs)
        if moment == "before_open":
            swap()
            return real_open(path, *args, **kwargs)
        try:
            return real_open(path, *args, **kwargs)
        finally:
            swap()

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", racing_open)
        patch.setattr(os, "chmod", racing_chmod)
        with pytest.raises((OSError, inventory.CleanupError)):
            clear(inventory, tree)

    assert moved.exists()
    survivor = target if kind == "directory" else victim
    after = survivor.stat()
    assert (after.st_ino, after.st_mode) == (before.st_ino, before.st_mode)
    content = survivor if kind == "hardlink" else survivor / "file"
    assert content.read_text() == "keep"


def test_a_mount_inside_the_tree_stops_removal_before_its_mode_or_contents_change(
    inventory: Any, tree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mounting needs privileges; the kernel's answer for one inode is replaced."""
    mounted = tree / "ordinary/mounted"
    mounted.mkdir(parents=True)
    (mounted / "external").write_text("keep")
    mounted.chmod(0o555)
    removal = importlib.import_module("worktree_cleanup.removal")
    real, inode = removal.fd_mount_id, mounted.stat().st_ino

    def mount_id(fd: int) -> int:
        return int(real(fd)) + (os.fstat(fd).st_ino == inode)

    with monkeypatch.context() as patch:
        patch.setattr(removal, "fd_mount_id", mount_id)
        with pytest.raises(inventory.CleanupError, match="ordinary.*mounted.*mount"):
            clear(inventory, tree)
    assert mode(mounted) == 0o555
    assert (mounted / "external").read_text() == "keep"

    clear(inventory, tree)  # Unmounted: the same tree is finished from here.
    assert os.listdir(tree) == []


def test_depth_costs_neither_recursion_nor_descriptors(
    inventory: Any, tree: Path
) -> None:
    import resource

    depth = sys.getrecursionlimit() + 500
    fd = os.open(tree, os.O_RDONLY)
    for _ in range(depth):
        os.mkdir("deep", dir_fd=fd)
        child = os.open("deep", os.O_RDONLY, dir_fd=fd)
        os.close(fd)
        fd = child
    os.close(os.open("leaf", os.O_CREAT | os.O_WRONLY, dir_fd=fd))
    os.close(fd)
    limits = resource.getrlimit(resource.RLIMIT_NOFILE)
    highest = max(int(name) for name in os.listdir("/proc/self/fd"))
    resource.setrlimit(resource.RLIMIT_NOFILE, (highest + 10, limits[1]))
    try:
        clear(inventory, tree)
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, limits)
    assert os.listdir(tree) == []


def test_a_directory_moved_out_while_it_is_emptied_does_not_redirect_removal(
    inventory: Any, tree: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its new parent also holds an entry named like the next one to remove."""
    (tree / "parent/child").mkdir(parents=True)
    (tree / "parent/child/last").write_text("discard")
    elsewhere = tmp_path / "elsewhere"
    (elsewhere / "child").mkdir(parents=True)
    real_unlink = os.unlink

    def move_then_unlink(path: Any, *args: Any, **kwargs: Any) -> None:
        if path == "last":
            (tree / "parent/child").rename(elsewhere / "moved")
        real_unlink(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "unlink", move_then_unlink)
        with pytest.raises((OSError, inventory.CleanupError)):
            clear(inventory, tree)
    assert sorted(os.listdir(elsewhere)) == ["child", "moved"]


def test_a_refused_mode_change_names_the_directory_and_leaves_the_rest_to_a_retry(
    inventory: Any, tree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    closed = tree / "outer/closed"
    closed.mkdir(parents=True)
    (closed / "file").write_text("discard")
    closed.chmod(0o555)

    def refuse(*args: Any, **kwargs: Any) -> None:
        raise PermissionError(errno.EPERM, "Operation not permitted")

    with monkeypatch.context() as patch:
        patch.setattr(os, "chmod", refuse)
        patch.setattr(os, "fchmod", refuse)
        with pytest.raises(inventory.CleanupError, match="outer.*closed.*not permit"):
            clear(inventory, tree)
    assert mode(closed) == 0o555 and (closed / "file").exists()
    clear(inventory, tree)
    assert os.listdir(tree) == []


def test_git_registration_files_outlive_a_failure_elsewhere_in_the_directory(
    inventory: Any, tree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A retry identifies the half-removed registration by these two files."""
    kept = {"gitdir", inventory.TOKEN_FILE}
    for name in (*kept, "HEAD", "index"):
        (tree / name).write_text(name)
    (tree / "logs").mkdir()
    (tree / "logs/HEAD").write_text("log")
    real_unlink = os.unlink

    def fail_in_logs(path: Any, *, dir_fd: int) -> None:
        if os.readlink(f"/proc/self/fd/{dir_fd}").endswith("/logs"):
            raise PermissionError(errno.EPERM, "injected")
        real_unlink(path, dir_fd=dir_fd)

    with monkeypatch.context() as patch:
        patch.setattr(os, "unlink", fail_in_logs)
        with pytest.raises((OSError, inventory.CleanupError), match="injected"):
            clear(inventory, tree, administration=True)
    assert kept <= set(os.listdir(tree))

    order: list[str] = []

    def record(path: Any, *, dir_fd: int) -> None:
        order.append(path)
        real_unlink(path, dir_fd=dir_fd)

    monkeypatch.setattr(os, "unlink", record)
    clear(inventory, tree, administration=True)
    assert order[-2:] == ["gitdir", inventory.TOKEN_FILE]
    assert os.listdir(tree) == []
