"""Expiry contracts using real throwaway Git worktrees and injected time/stops."""

from __future__ import annotations

import copy
import fcntl
import importlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.support.agents_ops.runtime_dev import dev_command, path_launcher

ROOT = Path(__file__).resolve().parents[3]
BORN = 1_790_000_000_123_456_789
LIFETIME = 168 * 3600 * 10**9


class Lab:
    def __init__(self, tmp: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.repo = tmp / "repo"
        self.repo.mkdir()
        self.state_root = tmp / "xdg/tennis-lab-agents"
        self.state = tmp / "expiry"
        monkeypatch.setenv("XDG_STATE_HOME", str(tmp / "xdg"))
        monkeypatch.delenv("TRAINING_QUEUE_DIR", raising=False)
        monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
        monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
        monkeypatch.setenv("GIT_AUTHOR_NAME", "expiry-test")
        monkeypatch.setenv("GIT_AUTHOR_EMAIL", "expiry@example.com")
        monkeypatch.setenv("GIT_COMMITTER_NAME", "expiry-test")
        monkeypatch.setenv("GIT_COMMITTER_EMAIL", "expiry@example.com")
        monkeypatch.syspath_prepend(str(ROOT / ".agents/ops"))
        self.module = importlib.import_module("worktree_cleanup.cleanup")
        self.inventory = importlib.import_module("worktree_cleanup.inventory")
        self.lifecycle = importlib.import_module("worktree_cleanup.lifecycle")
        self.storage = importlib.import_module("worktree_cleanup.storage")
        self.real_snapshot = self.lifecycle.processes.snapshot
        self.real_stop_tree = self.lifecycle.processes.stop_tree
        self.references = importlib.import_module("worktree_cleanup.references")
        self.real_references = self.references.scan
        monkeypatch.setattr(
            self.references,
            "scan",
            lambda root, **kw: {
                "path": str(root),
                "references": [],
                "uninspectable": [],
                "related": kw.get("related") or [],
                "errors": [],
            },
        )
        # Explicit process tests supply an isolated forest. Other lifecycle
        # contracts must never inspect or signal concurrent host jobs.
        monkeypatch.setattr(self.lifecycle.processes, "snapshot", lambda: {})
        self.now = BORN
        monkeypatch.setattr(self.inventory, "birth_time", lambda fd: BORN)
        self.git("init", "-q", "-b", "main")
        (self.repo / ".gitignore").write_text(".claude/worktrees/\n.venv\nignored/\n")
        (self.repo / "tracked").write_text("original\n")
        self.git("add", ".")
        self.git("commit", "-qm", "initial")

    def git(self, *args: str, cwd: Path | None = None) -> str:
        proc = subprocess.run(
            ["git", "-C", str(cwd or self.repo), *args],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        return proc.stdout.strip()

    def add(self, name: str = "task", *, path: Path | None = None) -> Path:
        path = path or self.repo / ".claude/worktrees" / name
        self.git("worktree", "add", "-qb", name, str(path))
        return path

    def cleaner(self) -> Any:
        return self.module.Cleaner(
            self.repo, directory=self.state, clock=lambda: self.now
        )

    def run(self, *, cleanup: bool = False, dry_run: bool = False) -> dict[str, Any]:
        code, report = self.cleaner().run(cleanup=cleanup, dry_run=dry_run)
        assert code == 0, report
        return dict(report)

    def records(self) -> dict[str, Any]:
        return dict(json.loads((self.state / "worktrees.json").read_text())["records"])


@pytest.fixture
def lab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Lab:
    return Lab(tmp_path, monkeypatch)


@pytest.mark.parametrize("offset,removed", [(-1, False), (0, True), (1, True)])
def test_exact_168_hour_boundary_for_saved_locked_unmerged_worktree(
    lab: Lab, offset: int, removed: bool
) -> None:
    path = lab.add()
    (path / "local-commit").write_text("unmerged and unpushed")
    lab.git("add", "local-commit", cwd=path)
    lab.git("commit", "-qm", "local work", cwd=path)
    head = lab.git("rev-parse", "HEAD", cwd=path)
    (path / "ignored").mkdir()
    (path / "ignored/cache").write_text("discard me")
    admin = Path(lab.git("rev-parse", "--absolute-git-dir", cwd=path))
    (admin / "index.lock").write_text("Git operation in progress")
    (admin / "MERGE_HEAD").write_text(head)
    lab.git("worktree", "lock", str(path))
    lab.now = BORN + LIFETIME + offset
    report = lab.run(cleanup=True)
    assert report["entries"][0]["selected"] is removed
    assert report["entries"][0]["discarded_changes"] is True
    assert report["entries"][0]["unsaved"] == []
    assert path.exists() is not removed
    assert (str(path) in lab.git("worktree", "list", "--porcelain")) is not removed
    assert lab.git("rev-parse", "task") == head  # branch recovery remains possible
    if removed:
        assert report["results"] == [
            {
                "path": str(path),
                "head": head,
                "decided_at": lab.storage.utc(lab.now),
                "deleted": True,
            }
        ]
        log = [
            json.loads(line)
            for line in (lab.state / "results.jsonl").read_text().splitlines()
        ]
        assert [r["phase"] for r in log] == ["intent", "done"]
        assert log[-1]["deleted"] is True


def leave_unsaved(lab: Lab, path: Path, kind: str) -> None:
    if kind == "untracked":
        (path / "untracked").write_text("work in progress")
    elif kind == "detached":
        lab.git("checkout", "-q", "--detach", cwd=path)
        lab.git("commit", "-q", "--allow-empty", "-m", "only here", cwd=path)
    else:
        (path / "tracked").write_text("work in progress")
        if kind == "staged":
            lab.git("add", "tracked", cwd=path)
        elif kind == "hidden":
            lab.git("update-index", "--assume-unchanged", "tracked", cwd=path)


@pytest.mark.parametrize(
    "kind,reason",
    [
        ("modified", "uncommitted"),
        ("staged", "uncommitted"),
        ("untracked", "uncommitted"),
        ("hidden", "uncommitted"),
        ("detached", "unreachable_commits"),
    ],
)
def test_unsaved_work_outlives_expiry_until_it_is_saved(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, kind: str, reason: str
) -> None:
    path = lab.add()
    leave_unsaved(lab, path, kind)
    head = lab.git("rev-parse", "HEAD", cwd=path)
    lab.now += 10 * LIFETIME
    with monkeypatch.context() as patch:
        patch.setattr(
            lab.lifecycle.Stopper,
            "stop",
            lambda *_: pytest.fail("stopped a worktree that must be kept"),
        )
        for dry in [True, False]:
            report = lab.run(cleanup=True, dry_run=dry)
            (entry,) = report["entries"]
            assert entry["expired"] and not entry["selected"]
            assert entry["protected_by"] == "unsaved-work"
            assert entry["unsaved"] == [reason]
            assert report["results"] == []
    assert lab.git("rev-parse", "HEAD", cwd=path) == head
    if kind == "detached":
        lab.git("branch", "rescued", cwd=path)
    else:
        assert "work in progress" in {
            (path / name).read_text()
            for name in ("tracked", "untracked")
            if (path / name).exists()
        }
        lab.git("update-index", "--no-assume-unchanged", "tracked", cwd=path)
        lab.git("add", ".", cwd=path)
        lab.git("commit", "-qm", "saved", cwd=path)
    assert lab.run(cleanup=True)["results"][0]["deleted"] is True
    assert not path.exists()


@pytest.mark.parametrize(
    "kind", ["corrupt-index", "closed-untracked", "closed-tracked", "closed-nested"]
)
def test_unverifiable_contents_are_kept_and_reported_as_failure(
    lab: Lab, kind: str
) -> None:
    """Git status succeeds without mentioning work inside a closed directory."""
    path = lab.add()
    work = path / ("tracked" if kind == "corrupt-index" else "inner/work")
    work.parent.mkdir(exist_ok=True)
    if kind == "closed-tracked":
        work.write_text("original\n")
    elif kind == "closed-nested":
        lab.git("init", "-q", cwd=work.parent)
        lab.git("commit", "-q", "--allow-empty", "-m", "only here", cwd=work.parent)
    if kind in {"closed-tracked", "closed-nested"}:
        lab.git("add", "inner", cwd=path)
        lab.git("commit", "-qm", "record inner", cwd=path)
    work.write_text("work in progress")
    if kind == "corrupt-index":
        admin = Path(lab.git("rev-parse", "--absolute-git-dir", cwd=path))
        (admin / "index").write_bytes(b"corrupt index")
    else:
        work.parent.chmod(0o000)
    lab.now += LIFETIME
    for dry in [True, False]:
        code, report = lab.cleaner().run(cleanup=True, dry_run=dry)
        assert code == 1 and report["outcome"] == "partial_failure"
        assert report["entries"][0]["unsaved"] is None
        assert "cannot verify unsaved work" in json.dumps(
            [report["results"], report["errors"]]
        )
    assert next(iter(lab.records().values()))["phase"] == "observed"
    if kind != "corrupt-index":
        work.parent.chmod(0o755)
        assert lab.run(cleanup=True)["entries"][0]["protected_by"] == "unsaved-work"
    assert work.read_text() == "work in progress"


@pytest.mark.parametrize("closed", [".git", ".git/objects", ".git/refs"])
def test_a_nested_repository_git_cannot_recognize_is_kept(
    lab: Lab, closed: str
) -> None:
    """Without files of its own it leaves no trace in the output of git status."""
    path = lab.add()
    inner = path / "inner"
    inner.mkdir()
    lab.git("init", "-q", cwd=inner)
    lab.git("commit", "-q", "--allow-empty", "-m", "only here", cwd=inner)
    head = lab.git("rev-parse", "HEAD", cwd=inner)
    (inner / closed).chmod(0o600)
    assert lab.git("status", "--porcelain", cwd=path) == ""
    lab.now += LIFETIME
    code, report = lab.cleaner().run(cleanup=True)
    assert code == 1 and "inner/.git" in report["results"][0]["error"]
    assert next(iter(lab.records().values()))["phase"] == "observed"
    (inner / closed).chmod(0o755)
    assert lab.run(cleanup=True)["entries"][0]["protected_by"] == "unsaved-work"
    assert lab.git("rev-parse", "HEAD", cwd=inner) == head


def test_known_unsaved_work_is_kept_without_failing_over_a_closed_directory(
    lab: Lab,
) -> None:
    path = lab.add()
    (path / "tracked").write_text("work in progress")
    (path / "closed").mkdir(mode=0o000)
    lab.now += LIFETIME
    (entry,) = lab.run(cleanup=True)["entries"]
    assert (entry["protected_by"], entry["unsaved"]) == (
        "unsaved-work",
        ["uncommitted"],
    )
    assert (path / "tracked").read_text() == "work in progress"


@pytest.mark.parametrize("ref", ["refs/heads/HEAD", "refs/tags/HEAD"])
def test_a_shared_ref_named_head_does_not_stop_every_removal(
    lab: Lab, ref: str
) -> None:
    path = lab.add()
    lab.git("update-ref", ref, "HEAD")
    lab.now += LIFETIME
    assert lab.run(cleanup=True)["results"][0]["deleted"] is True
    assert not path.exists()


def test_work_written_while_stopping_cancels_removal_and_is_kept_afterwards(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = lab.add()
    lab.now += LIFETIME
    with monkeypatch.context() as patch:
        patch.setattr(
            lab.lifecycle.Stopper,
            "stop",
            lambda *_: (path / "late").write_text("written during the stop"),
        )
        code, report = lab.cleaner().run(cleanup=True)
    assert code == 1 and "unsaved work remains" in report["results"][0]["error"]
    assert next(iter(lab.records().values()))["phase"] == "stopping"
    (entry,) = lab.run(cleanup=True)["entries"]
    assert entry["protected_by"] == "unsaved-work"
    assert (path / "late").read_text() == "written during the stop"
    lab.git("add", ".", cwd=path)
    lab.git("commit", "-qm", "saved", cwd=path)
    assert lab.run(cleanup=True)["results"][0]["deleted"] is True
    assert not path.exists()


@pytest.mark.parametrize("moment", ["before_rename", "after_rename"])
def test_work_written_after_the_last_check_returns_to_its_original_path(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, moment: str
) -> None:
    path = lab.add()
    lab.now += LIFETIME
    rename, stop_moved = (
        lab.inventory.quarantine_tree,
        lab.lifecycle.Stopper.stop_moved,
    )

    def write_then_rename(source: Path, *args: Any) -> None:
        (source / "late").write_text("written late")
        rename(source, *args)

    def write_then_stop(self: Any, root: Path, original: Path) -> None:
        (root / "late").write_text("written late")
        stop_moved(self, root, original)

    with monkeypatch.context() as patch:
        if moment == "before_rename":
            patch.setattr(lab.inventory, "quarantine_tree", write_then_rename)
        else:
            patch.setattr(lab.lifecycle.Stopper, "stop_moved", write_then_stop)
        code, report = lab.cleaner().run(cleanup=True)
    assert code == 1 and "unsaved work remains" in report["results"][0]["error"]
    for _ in range(2):  # The returned worktree is an ordinary kept one.
        assert (path / "late").read_text() == "written late"
        assert lab.git("status", "--porcelain", cwd=path) == "?? late"
        assert lab.run(cleanup=True)["entries"][0]["protected_by"] == "unsaved-work"
    lab.git("add", ".", cwd=path)
    lab.git("commit", "-qm", "saved", cwd=path)
    assert lab.run(cleanup=True)["results"][0]["deleted"] is True
    assert not path.exists()


def test_a_kept_worktree_can_be_moved_without_blocking_the_others(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, other = lab.add(), lab.add("other")
    moved = path.with_name("renamed")
    lab.now += LIFETIME
    lab.git("worktree", "lock", "--reason", "agent-workflows", str(other))
    with monkeypatch.context() as patch:
        patch.setattr(
            lab.lifecycle.Stopper,
            "stop",
            lambda *_: (path / "late").write_text("written during the stop"),
        )
        assert lab.cleaner().run(cleanup=True)[0] == 1
    lab.git("worktree", "unlock", str(other))
    lab.git("worktree", "move", str(path), str(moved))
    report = lab.run(cleanup=True)
    assert [r["path"] for r in report["results"] if r["deleted"]] == [str(other)]
    assert (moved / "late").read_text() == "written during the stop"


def test_missing_gitfile_does_not_hide_unsaved_work(lab: Lab) -> None:
    path = lab.add()
    (path / "tracked").write_text("work in progress")
    (path / ".git").unlink()
    lab.now += LIFETIME
    (entry,) = lab.run(cleanup=True)["entries"]
    assert entry["unsaved"] == ["uncommitted"]
    assert (path / "tracked").read_text() == "work in progress"


def test_missing_directory_keeps_the_only_reference_to_a_commit(lab: Lab) -> None:
    path = lab.add()
    leave_unsaved(lab, path, "detached")
    head = lab.git("rev-parse", "HEAD", cwd=path)
    moved = lab.repo.parent / "moved"
    shutil.move(path, moved)
    lab.now += LIFETIME
    (entry,) = lab.run(cleanup=True)["entries"]
    assert entry["unsaved"] == ["unreachable_commits"]
    assert lab.git("rev-parse", "HEAD", cwd=moved) == head
    lab.git("branch", "rescued", head)
    assert lab.run(cleanup=True)["results"][0]["deleted"] is True


@pytest.mark.parametrize("kind", ["submodule", "nested"])
def test_repositories_inside_a_worktree_are_kept(lab: Lab, kind: str) -> None:
    if kind == "submodule":
        source = lab.repo.parent / "source"
        source.mkdir()
        lab.git("init", "-q", "-b", "main", cwd=source)
        lab.git("commit", "-q", "--allow-empty", "-m", "first", cwd=source)
        allow = ("-c", "protocol.file.allow=always", "submodule")
        lab.git(*allow, "add", "-q", str(source), "inner")
        lab.git("commit", "-qm", "add submodule")
        path = lab.add()
        lab.git(*allow, "update", "--init", "-q", cwd=path)
    else:
        path = lab.add()
        (path / "inner").mkdir()
        lab.git("init", "-q", cwd=path / "inner")
    lab.git("commit", "-q", "--allow-empty", "-m", "only here", cwd=path / "inner")
    lab.git("add", "inner", cwd=path)
    lab.git("commit", "-qm", "record the inner commit", cwd=path)
    assert lab.git("status", "--porcelain", cwd=path) == ""
    lab.now += LIFETIME
    (entry,) = lab.run(cleanup=True)["entries"]
    assert entry["unsaved"] == ["nested_repository"]
    assert (path / "inner/.git").exists()


def test_changes_set_aside_by_an_unfinished_rebase_are_kept(lab: Lab) -> None:
    path = lab.add()
    lab.git("commit", "-q", "--allow-empty", "-m", "second", cwd=path)
    (path / "tracked").write_text("work in progress")
    editor = "sequence.editor=sed -i 1ibreak"
    lab.git("-c", editor, "rebase", "-qi", "--autostash", "HEAD~1", cwd=path)
    assert lab.git("status", "--porcelain", cwd=path) == ""
    lab.now += LIFETIME
    (entry,) = lab.run(cleanup=True)["entries"]
    assert entry["unsaved"] == ["uncommitted"]
    lab.git("rebase", "--abort", cwd=path)
    assert (path / "tracked").read_text() == "work in progress"


@pytest.mark.parametrize("ref", ["refs/tags/kept", "refs/remotes/origin/kept"])
def test_commits_reached_by_a_tag_or_remote_do_not_keep_a_worktree(
    lab: Lab, ref: str
) -> None:
    path = lab.add()
    leave_unsaved(lab, path, "detached")
    lab.git("update-ref", ref, "HEAD", cwd=path)
    lab.now += LIFETIME
    assert lab.run(cleanup=True)["results"][0]["deleted"] is True


def test_branch_without_commits_does_not_fail_every_run(lab: Lab) -> None:
    path = lab.repo / ".claude/worktrees/orphan"
    lab.git("worktree", "add", "-q", "--orphan", "-b", "orphan", str(path))
    lab.now += LIFETIME
    assert lab.run(cleanup=True)["results"][0]["deleted"] is True


def test_migrates_existing_birth_and_never_uses_mtime_or_commits(lab: Lab) -> None:
    path = lab.add()
    lab.now = BORN + LIFETIME - 1
    for candidate in (path, lab.repo / ".git/worktrees/task"):
        os.utime(candidate, (1, 1))
    first = lab.run()["entries"][0]
    assert first["created_at"] == "2026-09-21T14:13:20.123456789Z"
    assert first["source"] == "birth_time"
    assert first["expired"] is False
    assert first["deadline"] == "2026-09-28T14:13:20.123456789Z"
    lab.now += 1
    assert lab.run(cleanup=True, dry_run=True)["entries"][0]["selected"] is True
    assert path.is_dir()
    lab.run(cleanup=True)
    assert not path.exists()


def test_first_observed_persists_and_is_not_reset_when_birth_becomes_available(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = lab.add()
    monkeypatch.setattr(lab.inventory, "birth_time", lambda fd: None)
    lab.now = BORN + 100 * 10**9
    first = lab.run()["entries"][0]
    assert first["source"] == "first_observed"
    assert first["created_at"] == lab.storage.utc(BORN + 100 * 10**9)
    key = first["id"]
    admin_identity = lab.records()[key]["admin_identity"]
    assert admin_identity["birth_time_ns"] is None
    lab.now += LIFETIME - 1
    monkeypatch.setattr(lab.inventory, "birth_time", lambda fd: BORN)
    assert lab.run(cleanup=True)["entries"][0]["expired"] is False
    assert path.is_dir()
    lab.now += 1
    lab.run(cleanup=True)
    assert not path.exists()
    assert len(lab.records()) == 1
    assert lab.records()[key]["admin_identity"] == admin_identity


def test_save_rejects_mismatched_record_id_without_replacing_state(lab: Lab) -> None:
    lab.add()
    lab.run()
    state = lab.storage.State(lab.state, lab.repo)
    before = state.path.read_bytes()
    (key,) = state.records
    state.records[key]["id"] = ("1" if key[0] == "0" else "0") + key[1:]

    with pytest.raises(
        lab.storage.CleanupError, match=f"malformed worktree record: {key}"
    ):
        state.save()

    assert state.path.read_bytes() == before


def test_recreation_at_same_path_gets_new_creation_record(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = lab.add()
    first = lab.run()["entries"][0]
    lab.git("worktree", "remove", str(path))
    lab.now = BORN + LIFETIME
    monkeypatch.setattr(lab.inventory, "birth_time", lambda fd: lab.now)
    lab.add("replacement", path=path)
    report = lab.run(cleanup=True)
    assert len(report["entries"]) == 1
    assert report["entries"][0]["id"] != first["id"]
    assert report["entries"][0]["source"] == "birth_time"
    assert report["entries"][0]["expired"] is False
    assert path.is_dir()


def test_keeps_main_external_worktrees_and_symlink_targets(
    lab: Lab, tmp_path: Path
) -> None:
    path = lab.add()
    external = lab.add("outside", path=tmp_path / "outside")
    shared = lab.repo / ".venv"
    shared.mkdir()
    (shared / "keep").write_text("shared environment")
    (path / ".venv").symlink_to(shared, target_is_directory=True)
    (path / "ignored").mkdir()
    (path / "ignored/outside-link").symlink_to(external, target_is_directory=True)
    (path / "ignored/main-link").symlink_to(lab.repo, target_is_directory=True)
    lab.now += LIFETIME
    report = lab.run(cleanup=True)
    assert not path.exists()
    assert external.is_dir()
    assert (shared / "keep").read_text() == "shared environment"
    assert (lab.repo / "tracked").read_text() == "original\n"
    assert (
        next(e for e in report["entries"] if e["path"] == str(external))["target"]
        is False
    )
    assert lab.git("worktree", "list", "--porcelain").count("worktree ") == 2


@pytest.mark.parametrize("component", ["leaf", "ancestor"])
def test_refuses_worktree_paths_redirected_by_symlink(
    lab: Lab, component: str, tmp_path: Path
) -> None:
    path = lab.add()
    outside = tmp_path / "outside"
    if component == "leaf":
        path.rename(outside)
        path.symlink_to(outside, target_is_directory=True)
        keep = outside / "tracked"
    else:
        root = path.parent
        root.rename(outside)
        root.symlink_to(outside, target_is_directory=True)
        keep = outside / "task/tracked"
    lab.now += LIFETIME
    code, report = lab.cleaner().run(cleanup=True)
    assert code == 1
    assert "symlink" in report["entries"][0]["scope_error"]
    assert keep.read_text() == "original\n"
    assert str(path) in lab.git("worktree", "list", "--porcelain")


@pytest.mark.parametrize("stage", ["rename", "unregister", "rmtree"])
def test_failure_is_not_success_and_retry_finishes_both_registration_and_files(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    path = lab.add()
    lab.now += LIFETIME
    with monkeypatch.context() as patch:

        def fail(*args: Any, **kwargs: Any) -> Any:
            raise OSError("injected deletion failure")

        if stage == "rename":
            patch.setattr(lab.inventory, "quarantine_tree", fail)
        elif stage == "unregister":
            patch.setattr(lab.inventory, "unregister", fail)
        else:
            patch.setattr(lab.inventory, "remove_tree", fail)
        code, report = lab.cleaner().run(cleanup=True)
        assert code == 1
        assert report["outcome"] == "partial_failure"
        assert report["results"][0]["deleted"] is False
        assert "injected" in report["results"][0]["error"]
    report = lab.run(cleanup=True)
    assert report["results"][0]["deleted"] is True
    assert not path.exists()
    assert str(path) not in lab.git("worktree", "list", "--porcelain")
    assert not list(path.parent.glob(".expired-*"))


def test_a_frozen_runtime_copy_does_not_stop_expiry(lab: Lab) -> None:
    path = lab.add()
    generation = path / "ignored/runtime/generations/000001"
    (generation / "private").mkdir(parents=True)
    (generation / ".pre-commit-config.yaml").write_text("frozen")
    (generation / "private/key").write_text("frozen")
    (generation / "private").chmod(0o000)
    generation.chmod(0o555)
    path.chmod(0o555)
    lab.now += LIFETIME
    assert lab.run(cleanup=True)["results"][0]["deleted"] is True
    assert not list(path.parent.iterdir())
    assert str(path) not in lab.git("worktree", "list", "--porcelain")


def test_a_mount_fails_only_its_own_worktree_until_it_is_unmounted(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, other = lab.add(), lab.add("other")
    mounted = path / "ignored/mounted"
    mounted.mkdir(parents=True)
    (mounted / "external").write_text("keep")
    removal = importlib.import_module("worktree_cleanup.removal")
    real, inode = removal.fd_mount_id, mounted.stat().st_ino
    lab.now += LIFETIME
    with monkeypatch.context() as patch:
        patch.setattr(
            removal,
            "fd_mount_id",
            lambda fd: real(fd) + (os.fstat(fd).st_ino == inode),
        )
        for attempt in range(2):
            code, report = lab.cleaner().run(cleanup=True)
            assert code == 1 and report["outcome"] == "partial_failure"
            assert json.loads((lab.state / "report-latest.json").read_text()) == report
            results = {row["path"]: row for row in report["results"]}
            assert results[str(path)]["deleted"] is False
            assert "'./ignored': 'mounted' is a mount" in results[str(path)]["error"]
            assert attempt or results[str(other)]["deleted"] is True
            (quarantine,) = path.parent.iterdir()
            assert (quarantine / "ignored/mounted/external").read_text() == "keep"
    assert lab.run(cleanup=True)["results"][0]["deleted"] is True
    assert not list(path.parent.iterdir())


def test_crash_after_rename_replays_durable_intent(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = lab.add()
    lab.now += LIFETIME

    class Crash(BaseException):
        pass

    real = lab.storage.State.save
    with monkeypatch.context() as patch:

        def interrupt(state: Any) -> None:
            if any(r["phase"] == "quarantined" for r in state.records.values()):
                raise Crash()
            real(state)

        patch.setattr(lab.storage.State, "save", interrupt)
        with pytest.raises(Crash):
            lab.cleaner().run(cleanup=True)
    assert not path.exists()
    assert next(iter(lab.records().values()))["phase"] == "stopping"
    lab.run(cleanup=True)
    assert not list(path.parent.glob(".expired-*"))
    assert str(path) not in lab.git("worktree", "list", "--porcelain")


def test_retry_does_not_delete_replacement_after_unregistration(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = lab.add()
    lab.now += LIFETIME
    with monkeypatch.context() as patch:
        patch.setattr(
            lab.inventory,
            "remove_tree",
            lambda *a: (_ for _ in ()).throw(OSError("interrupt")),
        )
        assert lab.cleaner().run(cleanup=True)[0] == 1
    # The old quarantined directory keeps its birth time across replacement.
    monkeypatch.setattr(
        lab.inventory,
        "birth_time",
        lambda fd: (
            BORN if ".expired-" in os.readlink(f"/proc/self/fd/{fd}") else lab.now
        ),
    )
    lab.add("replacement", path=path)
    (path / "new-work").write_text("keep")
    lab.run(cleanup=True)
    assert (path / "new-work").read_text() == "keep"
    assert str(path) in lab.git("worktree", "list", "--porcelain")
    assert not list(path.parent.glob(".expired-*"))


def test_concurrent_scan_and_cleanup_fail_without_mutation(lab: Lab) -> None:
    path = lab.add()
    lab.state.mkdir()
    with (lab.state / "cleanup.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for command in ("scan", "cleanup"):
            result = subprocess.run(
                dev_command(
                    "worktree-cleanup",
                    command,
                    "--repo",
                    str(lab.repo),
                    "--state-dir",
                    str(lab.state),
                ),
                cwd=lab.repo,
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            assert result.returncode == 3
            assert "holds cleanup.lock" in result.stderr
    assert path.is_dir()
    assert not (lab.state / "worktrees.json").exists()
    lab.run()


def test_corrupt_state_is_not_reinitialized(lab: Lab) -> None:
    lab.add()
    lab.state.mkdir()
    (lab.state / "worktrees.json").write_text('{"schema_version":1,"schema_version":1}')
    with pytest.raises(lab.storage.CleanupError, match="duplicate"):
        lab.run(cleanup=True)
    assert (lab.repo / ".claude/worktrees/task").is_dir()


def test_public_spin_scan_and_dry_run_do_not_delete(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    worktree = lab.add()
    shutil.copytree(
        ROOT / ".agents/ops",
        lab.repo / ".agents/ops",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    shutil.copytree(
        ROOT / ".spin", lab.repo / ".spin", ignore=shutil.ignore_patterns("__pycache__")
    )
    (lab.repo / "pyproject.toml").write_text(
        '[tool.spin]\npackage="src"\n[tool.spin.commands]\nEnvironment=[".spin/cmds.py:worktrees"]\n'
    )
    launcher = path_launcher(lab.repo.parent / "bin", lab.repo)
    env = {**os.environ, "PATH": f"{launcher.parent}{os.pathsep}{os.environ['PATH']}"}
    for args in (("scan",), ("cleanup", "--dry-run")):
        proc = subprocess.run(
            [sys.executable, "-m", "spin", "worktrees", *args, "--repo", str(worktree)],
            cwd=lab.repo,
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        assert proc.returncode == 0, proc.stderr
        # spin may prefix its package diagnostic; the JSON itself is unchanged.
        report = json.loads(proc.stdout[proc.stdout.index("{") :])
        entry = report["entries"][0]
        assert entry["source"] in {"birth_time", "first_observed"}
        assert {
            "created_at",
            "deadline",
            "selected",
            "discarded_changes",
        } <= entry.keys()
    assert (lab.repo / ".claude/worktrees/task").is_dir()


def test_real_statx_returns_creation_not_directory_mtime(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Use libc's real statx through a freshly imported function, not the fixture.
    module = importlib.reload(lab.inventory)
    path = lab.add()
    admin = Path(lab.git("rev-parse", "--absolute-git-dir", cwd=path))
    os.utime(admin, (1, 1))
    value = module.identity(admin, birth=True)["birth_time_ns"]
    if value is not None:
        seconds = int(
            subprocess.check_output(["stat", "--format=%W", str(admin)], text=True)
        )
        assert value // 10**9 == seconds
        assert seconds > 1


FAKE_RUNNER = """import json,os,pathlib,sys
directory=pathlib.Path(sys.argv[sys.argv.index("--run-dir")+1])
path=directory/"result.json"
record=json.loads(path.read_text())
if sys.argv[1]=="stop":
    with open(os.environ["EXPIRY_RUN_CALLS"],"a") as stream: stream.write(str(directory)+"\\n")
    if os.environ.get("EXPIRY_STOP_FAILS"):
        sys.exit(2)
    record.update(result="failed",turn_end_reason="stopped",cleanup_complete=not bool(os.environ.get("EXPIRY_UNCONFIRMED")))
    path.write_text(json.dumps(record))
elif os.environ.get("EXPIRY_STATUS_FAILS"):
    sys.exit(2)
group_alive=bool(os.environ.get("EXPIRY_GROUP_ALIVE"))
print(json.dumps({"schema_version":1,"run_id":record["run_id"],"runner_alive":False,"agent_alive":False,"agent_group_alive":group_alive}))
"""


def fake_run(
    lab: Lab, path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path]:
    runner = lab.repo.parent / "fake-runner"
    runner.write_text(f"#!{sys.executable}\n" + FAKE_RUNNER)
    runner.chmod(0o700)
    calls = lab.repo.parent / "run-calls"
    monkeypatch.setenv("EXPIRY_RUN_CALLS", str(calls))
    directory = lab.state_root / "logs/example"
    directory.mkdir(parents=True)
    (directory / "result.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "run_id": "fake",
                "result": "running",
                "contract": {
                    "cwd": str(path),
                    "task_id": "a" * 32,
                    "settings": {"profile": "event_vlm", "agent": "codex"},
                },
                "cleanup_complete": False,
            }
        )
    )
    # stop_run's default argument deliberately pins the production runner, so
    # inject only the Runtime construction, keeping real inspect/ended checks.
    runtime_class = lab.lifecycle.Runtime
    monkeypatch.setattr(
        lab.lifecycle, "Runtime", lambda original: runtime_class(runner)
    )
    return directory, calls


@pytest.mark.parametrize(
    "cleanup_complete,group_alive,deleted",
    [
        pytest.param(True, False, True, id="reclaimed"),
        pytest.param(False, False, False, id="cleanup-unconfirmed"),
        pytest.param(True, True, False, id="group-alive"),
    ],
)
def test_expiry_skips_stop_only_for_reclaimed_runs(
    lab: Lab,
    monkeypatch: pytest.MonkeyPatch,
    cleanup_complete: bool,
    group_alive: bool,
    deleted: bool,
) -> None:
    path = lab.add()
    directory, calls = fake_run(lab, path, monkeypatch)
    result_file = directory / "result.json"
    record = json.loads(result_file.read_text())
    record.update(result="failed", runner_lost=True, cleanup_complete=cleanup_complete)
    result_file.write_text(json.dumps(record))
    monkeypatch.setenv("EXPIRY_STOP_FAILS", "1")
    if group_alive:
        monkeypatch.setenv("EXPIRY_GROUP_ALIVE", "1")

    lab.now += LIFETIME
    code, report = lab.cleaner().run(cleanup=True)

    (result,) = report["results"]
    assert code == (0 if deleted else 1), result
    assert result["deleted"] is deleted
    assert path.is_dir() is not deleted
    assert (str(path) in lab.git("worktree", "list", "--porcelain")) is not deleted
    if deleted:
        assert not calls.exists()
    else:
        assert calls.read_text().splitlines() == [str(directory)]
        assert "related runner stop failed" in result["error"]


def test_expiry_attempts_stop_when_runner_status_fails(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = lab.add()
    directory, calls = fake_run(lab, path, monkeypatch)
    monkeypatch.setenv("EXPIRY_STATUS_FAILS", "1")

    lab.now += LIFETIME
    report = lab.run(cleanup=True)

    assert str(directory) in calls.read_text().splitlines()
    assert report["results"][0]["deleted"] is True
    assert not path.exists()


@pytest.mark.parametrize("unconfirmed", [False, True])
def test_research_run_stop_requires_runner_cleanup_proof(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, unconfirmed: bool
) -> None:
    path = lab.add()
    _, calls = fake_run(lab, path, monkeypatch)
    if unconfirmed:
        monkeypatch.setenv("EXPIRY_UNCONFIRMED", "1")
    cleaner = lab.cleaner()
    cleaner.stopper.timeout = 0
    lab.now += LIFETIME
    code, report = cleaner.run(cleanup=True)
    assert calls.exists()
    assert code == int(unconfirmed)
    assert path.exists() is unconfirmed
    if unconfirmed:
        assert report["results"][0]["deleted"] is False
        assert "unconfirmed" in report["results"][0]["error"]


def test_unrelated_broken_fixture_does_not_block_expired_worktree(lab: Lab) -> None:
    path = lab.add()
    fixture = lab.state_root / "parent-other-tmp/pytest-1/runner/result.json"
    fixture.parent.mkdir(parents=True)
    fixture.write_text('{"contract": {}, "contract": {}}')
    lab.now += LIFETIME
    lab.run(cleanup=True)
    assert not path.exists()
    assert fixture.read_text() == '{"contract": {}, "contract": {}}'


@pytest.mark.parametrize("source", ["roster", "lock", "marker", "broken-link"])
def test_common_assignment_blocks_expiry_before_any_stop(lab: Lab, source: str) -> None:
    active, other = lab.add("arbitrary-name"), lab.add("unassigned")
    (active / "unsaved").write_text("work in progress")
    db = lab.state_root.parent / "agent-workflows/leads.sqlite3"
    if source == "roster":
        db.parent.mkdir(parents=True)
        with closing(sqlite3.connect(db)) as conn:
            conn.execute("CREATE TABLE leads(cwd TEXT)")
            conn.execute("INSERT INTO leads VALUES (?)", (str(active),))
            conn.commit()
        saved = db.read_bytes()
    elif source == "lock":
        lab.git("worktree", "lock", "--reason", "agent-workflows", str(active))
    else:
        admin = Path(lab.git("rev-parse", "--absolute-git-dir", cwd=active).strip())
        marker = admin / "agent-workflows.active"
        if source == "marker":
            marker.touch()
        else:
            marker.symlink_to("unavailable-target")
    lab.now += LIFETIME
    for dry in [True, False]:
        report = lab.run(cleanup=True, dry_run=dry)
        entry = next(row for row in report["entries"] if row["path"] == str(active))
        assert not entry["selected"] and entry["protected_by"] == "agent-workflows"
        assert all(row["path"] != str(active) for row in report["results"])
    assert (active / "unsaved").read_text() == "work in progress"
    assert not other.exists()
    if source == "roster":
        assert db.read_bytes() == saved
    else:
        assert not db.exists()


def test_unreadable_common_roster_refuses_expiry(lab: Lab) -> None:
    active = lab.add()
    db = lab.state_root.parent / "agent-workflows/leads.sqlite3"
    db.parent.mkdir(parents=True)
    db.write_bytes(b"unknown roster")
    lab.now += LIFETIME
    with pytest.raises(lab.storage.CleanupError, match="agent-workflows"):
        lab.run(cleanup=True)
    assert active.exists() and db.read_bytes() == b"unknown roster"


@pytest.mark.parametrize("relation", ["related", "unrelated", "unknown"])
def test_corrupt_canonical_runner_is_classified_by_independent_contract(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, relation: str
) -> None:
    path = lab.add()
    directory, calls = fake_run(lab, path, monkeypatch)
    contract = json.loads((directory / "result.json").read_text())["contract"]
    if relation == "unrelated":
        contract["cwd"] = str(lab.repo / ".claude/worktrees/other")
    if relation != "unknown":
        (directory / "invocation.json").write_text(json.dumps({"contract": contract}))
    (directory / "result.json").write_text('{"result": 1, "result": 2}')
    lab.now += LIFETIME
    code, report = lab.cleaner().run(cleanup=True)
    assert code == (0 if relation == "unrelated" else 1)
    assert path.exists() is (relation != "unrelated")
    evidence = json.dumps(report)
    assert relation in evidence and str(directory) in evidence
    assert "duplicate keys" in evidence
    assert not calls.exists()


def test_dry_run_reports_related_corruption_without_stopping_or_repairing(
    lab: Lab,
) -> None:
    path = lab.add()
    directory = lab.state_root / "logs/example"
    directory.mkdir(parents=True)
    (directory / "result.json").write_text('{"contract": 1, "contract": 2}')
    (directory / "invocation.json").write_text(
        json.dumps({"contract": {"cwd": str(path)}})
    )
    original = (directory / "result.json").read_bytes()
    lab.now += LIFETIME
    code, report = lab.cleaner().run(cleanup=True, dry_run=True)
    assert code == 1 and report["results"] == [] and path.exists()
    assert (directory / "result.json").read_bytes() == original
    assert "related runner record" in report["stop_preflight"][0]["errors"][0]
    assert "duplicate keys" in report["errors"][0]


def test_retired_assignment_state_neither_protects_nor_blocks_expiry(
    lab: Lab,
) -> None:
    # Hosts keep the retired tl parent/lead state until it is archived. Only
    # the common roster and agent-workflows locks protect a worktree now.
    path = lab.add()
    old = lab.state_root
    claims = {
        "parent-sessions/registry.json": {
            "version": 1,
            "parents": {
                "o/r#1": {
                    "session": "codex:retired",
                    "status": "active",
                    "generation": 1,
                    "owner_runtime": {"cwd": str(path)},
                    "tasks": {"2": {"delegated": True, "worktree": str(path)}},
                    "reviews": [],
                }
            },
        },
        "parent-sessions/worker-runs/delegation/turn/result.json": {
            "result": "running",
            "contract": {"cwd": str(path)},
        },
        "lead/o__r/issue-1/workers/alpha/worker.json": {"worktree": str(path)},
        "dispatcher/workers/assignment/job/runtime/result.json": {
            "result": "running",
            "contract": {"cwd": str(path)},
        },
    }
    for name, value in claims.items():
        (old / name).parent.mkdir(parents=True, exist_ok=True)
        (old / name).write_text(json.dumps(value))
    saved = {f: f.read_bytes() for f in old.rglob("*.json")}
    lab.now += LIFETIME
    report = lab.run(cleanup=True)
    assert report["results"][0]["deleted"] is True and not path.exists()
    assert {f: f.read_bytes() for f in saved} == saved


@pytest.mark.parametrize("running", [False, True])
def test_queue_references_are_cancelled_before_deletion(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, running: bool
) -> None:
    path = lab.add("task", path=lab.repo / ".claude/worktrees/task with spaces")
    queue = lab.repo / ".training_queue"
    directory = queue / ("running" if running else "jobs")
    directory.mkdir(parents=True)
    name = "1_task.job"
    (directory / name).write_text(
        "cd " + str(path).replace(" ", "\\ ") + "\npython train.py\n"
    )
    if running:
        fake = lab.repo.parent / "fake-queue.sh"
        fake.write_text("""#!/bin/bash
set -eu
[[ "$1" == cancel ]]
job="$2"
mkdir -p "$TRAINING_QUEUE_DIR/cancelled" "$TRAINING_QUEUE_DIR/control/completions"
mv "$TRAINING_QUEUE_DIR/running/$job" "$TRAINING_QUEUE_DIR/cancelled/$job"
printf '{"version":1,"job":"%s","state":"cancelled","time_source":"recorded","finished_at_ns":123,"retention_started_at_ns":123}' "$job" > "$TRAINING_QUEUE_DIR/control/completions/${job%.job}.json"
""")
        monkeypatch.setattr(lab.lifecycle, "QUEUE", fake)
    lab.now += LIFETIME
    lab.run(cleanup=True)
    assert (queue / "cancelled" / name).is_file()
    assert not (queue / "jobs" / name).exists()
    assert not (queue / "running" / name).exists()
    assert not path.exists()


def test_queue_stop_failure_never_deletes_or_claims_success(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = lab.add()
    queue = lab.repo / ".training_queue/running"
    queue.mkdir(parents=True)
    (queue / "1_task.job").write_text(f"cd {path}\npython train.py\n")
    fake = lab.repo.parent / "fake-queue.sh"
    fake.write_text("exit 17\n")
    monkeypatch.setattr(lab.lifecycle, "QUEUE", fake)
    lab.now += LIFETIME
    code, report = lab.cleaner().run(cleanup=True)
    assert code == 1
    assert report["results"][0]["deleted"] is False
    assert "queue cancellation failed" in report["results"][0]["error"]
    assert path.exists()


def test_missing_registered_worktree_is_unregistered_at_expiry(lab: Lab) -> None:
    path = lab.add()
    shutil.rmtree(path)
    lab.now += LIFETIME
    report = lab.run(cleanup=True)
    assert report["entries"][0]["discarded_changes"] is None
    assert report["results"][0]["deleted"] is True
    assert str(path) not in lab.git("worktree", "list", "--porcelain")


def test_symlink_inserted_after_stop_does_not_redirect_removal(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = lab.add()
    outside = tmp_path / "shared"
    (outside / "task").mkdir(parents=True)
    (outside / "task/keep").write_text("shared data")

    def redirect(stopper: Any, root: Path) -> None:
        if not path.parent.is_symlink():
            path.parent.rename(tmp_path / "old-worktrees")
            path.parent.symlink_to(outside, target_is_directory=True)

    monkeypatch.setattr(lab.lifecycle.Stopper, "stop", redirect)
    lab.now += LIFETIME
    code, report = lab.cleaner().run(cleanup=True)
    assert code == 1
    assert report["results"][0]["deleted"] is False
    assert (outside / "task/keep").read_text() == "shared data"
    assert (tmp_path / "old-worktrees/task/tracked").read_text() == "original\n"


class NativeForest:
    def __init__(
        self, lab: Lab, monkeypatch: pytest.MonkeyPatch, *, newborn: str | None = None
    ) -> None:
        self.proc = lab.lifecycle.processes
        self.nodes: dict[int, Any] = {}
        self.signals: list[tuple[int, int]] = []
        self.frozen: set[int] = set()
        self.now = 0.0
        self.calls = 0
        self.newborn = newborn
        for pid, parent in ((1, 0), (101, 1), (102, 101), (900, 1)):
            self.add(pid, parent)
        monkeypatch.setattr(self.proc, "snapshot", self.snapshot)
        monkeypatch.setattr(self.proc, "scoped_processes", lambda root, view: [])
        monkeypatch.setattr(
            self.proc,
            "process_identity",
            lambda pid: self.nodes.get(pid, {}).get("identity"),
        )
        monkeypatch.setattr(
            self.proc, "threads_stopped", lambda item: item["pid"] in self.frozen
        )
        monkeypatch.setattr(self.proc, "open_pidfd", lambda pid: pid + 1000)
        monkeypatch.setattr(self.proc, "signal_pidfd", self.signal)
        real_close = os.close
        monkeypatch.setattr(
            os, "close", lambda fd: None if fd in {1101, 1102, 1103} else real_close(fd)
        )
        monkeypatch.setattr(self.proc.time, "monotonic", lambda: self.now)
        monkeypatch.setattr(self.proc, "Event", lambda: SimpleNamespace(wait=self.wait))

    def add(self, pid: int, parent: int) -> None:
        self.nodes[pid] = {
            "identity": {"pid": pid, "boot_id": "boot", "start_ticks": str(pid)},
            "parent": parent,
        }

    def snapshot(self) -> dict[int, Any]:
        result = copy.deepcopy(self.nodes)
        self.calls += 1
        if self.calls == 1 and self.newborn:
            self.add(
                103,
                102
                if self.newborn == "child"
                else 900
                if self.newborn == "other"
                else 1,
            )
        return result

    def wait(self, duration: float) -> None:
        self.now += 1

    def signal(self, fd: int, sig: int) -> None:
        pid = fd - 1000
        self.signals.append((pid, sig))
        if sig == self.proc.signal.SIGSTOP:
            self.frozen.add(pid)
        else:
            if sig == self.proc.signal.SIGKILL:
                owned = {101, 102, 103} if self.newborn == "child" else {101, 102}
                assert all(
                    p in self.frozen
                    for p, node in self.nodes.items()
                    if p in owned and node.get("state") != "Z"
                )
            self.nodes.pop(pid, None)
            for child in self.nodes.values():
                if child["parent"] == pid:
                    child["parent"] = 1


@pytest.mark.parametrize("stage", ["post_stop", "confirm"])
@pytest.mark.parametrize("failure", ["survives", "opaque"])
def test_late_reference_observations_remain_stop_obligations_on_retry(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, stage: str, failure: str
) -> None:
    lab.add()
    forest = NativeForest(lab, monkeypatch)
    parent = dict(forest.nodes[101]["identity"])
    child = dict(forest.nodes[102]["identity"])
    monkeypatch.setattr(forest.proc, "agents", lambda root: [])
    scans = []
    opaque: list[bool] = []
    original_identity = forest.proc.process_identity
    original_signal = forest.signal
    refuse = [True]

    def identity(pid: int) -> Any:
        if pid == 102 and opaque and refuse[0] and failure == "opaque":
            raise PermissionError("late observed child became opaque")
        return original_identity(pid)

    def signal(fd: int, sig: int) -> None:
        if fd == 1102 and sig == forest.proc.signal.SIGKILL and refuse[0]:
            forest.signals.append((102, sig))
            return
        original_signal(fd, sig)

    def scan(root: Path, **kwargs: Any) -> dict[str, Any]:
        related = list(kwargs.get("related") or [])
        references = []
        if root.name.startswith(".expired-"):
            scans.append(True)
            if len(scans) == (2 if stage == "post_stop" else 3):
                references = [
                    {
                        "identity": parent,
                        "comm": "parent",
                        "references": [{"item": "fd/3", "path": str(root / "held")}],
                    }
                ]
                related.extend([parent, child])
                forest.nodes.pop(101)
                forest.nodes[102]["parent"] = 900
                opaque.append(True)
        associated = child in related
        unreadable = (
            [
                {
                    "identity": child,
                    "pid": 102,
                    "comm": "child",
                    "items": [{"item": "fd", "error": "PermissionError"}],
                    "related": associated,
                }
            ]
            if opaque and refuse[0] and failure == "opaque"
            else []
        )
        return {
            "path": str(root),
            "references": references,
            "related": related,
            "uninspectable": unreadable,
            "errors": ["related late child is opaque"]
            if unreadable and associated
            else [],
        }

    monkeypatch.setattr(forest.proc, "process_identity", identity)
    monkeypatch.setattr(forest.proc, "signal_pidfd", signal)
    monkeypatch.setattr(lab.references, "scan", scan)
    lab.now += LIFETIME
    for _ in range(2):
        code, report = lab.cleaner().run(cleanup=True)
        assert code == 1 and report["results"][0]["deleted"] is False
        row = next(
            row for row in lab.records().values() if row["phase"] == "quarantined"
        )
        quarantine = Path(row["quarantine"])
        assert quarantine.is_dir() and 102 in forest.nodes
        proof = lab.cleaner().stopper.native_proof(quarantine)
        saved = lab.storage.read_json(proof)
        assert child in saved["tracked"]
    refuse[0] = False
    lab.run(cleanup=True)
    assert 102 not in forest.nodes and not quarantine.exists()
    assert not proof.exists()


def test_native_stop_pins_children_and_parent_without_pid_reuse(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    forest = NativeForest(lab, monkeypatch)
    parent = dict(forest.nodes[101]["identity"])
    forest.proc.stop_tree(parent)
    assert set(forest.nodes) == {1, 900}
    signals = list(forest.signals)
    forest.add(101, 1)
    forest.nodes[101]["identity"]["start_ticks"] = "reused"
    forest.proc.stop_tree(parent)
    assert forest.signals == signals


def test_native_stop_finds_child_born_after_snapshot_and_reparented_during_kill(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    forest = NativeForest(lab, monkeypatch, newborn="child")
    forest.proc.stop_tree(forest.nodes[101]["identity"])
    assert set(forest.nodes) == {1, 900}
    assert (103, forest.proc.signal.SIGKILL) in forest.signals
    assert all(sig != forest.proc.signal.SIGTERM for _, sig in forest.signals)


def test_native_stop_preserves_new_child_of_an_existing_other_process(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    forest = NativeForest(lab, monkeypatch, newborn="other")
    forest.proc.stop_tree(forest.nodes[101]["identity"])
    assert set(forest.nodes) == {1, 900, 103}
    assert not any(pid in {900, 103} for pid, _ in forest.signals)


def test_unobserved_orphan_without_worktree_references_does_not_gate_deletion(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = lab.add()
    forest = NativeForest(lab, monkeypatch, newborn="orphan")
    parent = dict(forest.nodes[101]["identity"])
    monkeypatch.setattr(
        forest.proc,
        "agents",
        lambda root: [{"identity": parent}] if 101 in forest.nodes else [],
    )
    lab.now += LIFETIME
    lab.run(cleanup=True)
    assert not path.exists()
    assert 103 in forest.nodes and not any(pid == 103 for pid, _ in forest.signals)
    assert {101, 102}.isdisjoint(forest.nodes)


def test_unrelated_process_exits_after_snapshot_without_poisoning_scope(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = lab.add()
    scope = lab.lifecycle.processes.scoped_processes
    forest = NativeForest(lab, monkeypatch)
    for node in forest.nodes.values():
        node.update(uid=os.getuid(), cwd=str(lab.repo / "other"))
    monkeypatch.setattr(forest.proc, "scoped_processes", scope)

    def unrelated_exit(root: Path) -> list[dict[str, Any]]:
        if 101 in forest.nodes:
            forest.nodes.pop(101)
            forest.nodes[102]["parent"] = 900
            forest.add(103, 900)
        return []

    monkeypatch.setattr(forest.proc, "agents", unrelated_exit)
    lab.now += LIFETIME
    lab.run(cleanup=True)
    assert not path.exists()
    assert {102, 103} <= forest.nodes.keys() and not forest.signals


@pytest.mark.parametrize("version", [1, 2, 3, "corrupt"])
def test_legacy_orphan_proofs_do_not_gate_new_reference_policy(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, version: int | str
) -> None:
    path = lab.add()
    forest = NativeForest(lab, monkeypatch)
    monkeypatch.setattr(forest.proc, "agents", lambda root: [])
    proof = lab.cleaner().stopper.legacy_native_proof(path)
    original = {
        "schema_version": version,
        "tracked": [],
        "unconfirmed": [forest.nodes[101]["identity"], forest.nodes[102]["identity"]],
        "capture_complete": False,
    }
    proof.parent.mkdir(parents=True)
    contents = "broken JSON" if version == "corrupt" else json.dumps(original)
    proof.write_text(contents)
    lab.now += LIFETIME
    report = lab.run(cleanup=True, dry_run=True)
    assert report["stop_preflight"][0]["ignored_legacy_proof"] == str(proof)
    assert proof.read_text() == contents
    lab.run(cleanup=True)
    assert not path.exists() and not forest.signals
    assert {101, 102} <= forest.nodes.keys()
    assert proof.read_text() == contents


def test_legacy_observed_identities_still_authorize_a_pinned_stop(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = lab.add()
    forest = NativeForest(lab, monkeypatch)
    monkeypatch.setattr(forest.proc, "agents", lambda root: [])
    proof = lab.cleaner().stopper.legacy_native_proof(path)
    lab.storage.write_json(
        proof,
        {
            "schema_version": 3,
            "tracked": [forest.nodes[101]["identity"]],
            "unconfirmed": [],
            "capture_complete": False,
        },
    )
    lab.now += LIFETIME
    lab.run(cleanup=True)
    assert not path.exists()
    assert set(forest.nodes) == {1, 900}
    assert (101, forest.proc.signal.SIGKILL) in forest.signals
    assert (102, forest.proc.signal.SIGKILL) in forest.signals
    assert proof.exists(), "legacy evidence is retained, not silently overwritten"


def test_corrupt_observed_journal_does_not_discard_known_stop_obligations(
    lab: Lab,
) -> None:
    path = lab.add()
    proof = lab.cleaner().stopper.native_proof(path)
    proof.parent.mkdir(parents=True)
    proof.write_text("broken current journal")
    lab.now += LIFETIME
    code, report = lab.cleaner().run(cleanup=True)
    assert code == 1 and report["results"][0]["deleted"] is False
    assert path.exists()
    assert proof.read_text() == "broken current journal"
    assert str(path) in lab.git("worktree", "list", "--porcelain")


@pytest.mark.parametrize("failure", ["survives", "permission"])
def test_observed_child_stop_failure_is_retried_without_any_path_references(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    path = lab.add()
    forest = NativeForest(lab, monkeypatch)
    parent = forest.nodes[101]["identity"]
    monkeypatch.setattr(
        forest.proc,
        "agents",
        lambda root: [{"identity": parent}] if 101 in forest.nodes else [],
    )
    signal = forest.signal
    forest.nodes[102]["uid"] = os.getuid() + 1

    def survives(fd: int, sig: int) -> None:
        if fd == 1102 and sig == forest.proc.signal.SIGKILL:
            if failure == "permission":
                raise PermissionError("observed child changed UID")
            return
        signal(fd, sig)

    monkeypatch.setattr(forest.proc, "signal_pidfd", survives)
    lab.now += LIFETIME
    for _ in range(2):
        code, report = lab.cleaner().run(cleanup=True)
        assert code == 1 and not report["results"][0]["deleted"]
        assert path.exists() and 102 in forest.nodes
        assert (
            "observed native processes survived"
            if failure == "survives"
            else "observed child changed UID"
        ) in report["results"][0]["error"]
    monkeypatch.setattr(forest.proc, "signal_pidfd", signal)
    lab.run(cleanup=True)
    assert not path.exists() and 102 not in forest.nodes


def test_foreign_service_is_not_a_new_orphan_of_a_known_worktree_root(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    forest = NativeForest(lab, monkeypatch, newborn="orphan")
    snapshot = forest.snapshot

    def with_service() -> dict[int, Any]:
        view = snapshot()
        if 103 in forest.nodes:
            forest.nodes[103].update(uid=os.getuid() + 1, cwd=None)
        return view

    monkeypatch.setattr(forest.proc, "snapshot", with_service)
    forest.proc.stop_tree(forest.nodes[101]["identity"])
    assert set(forest.nodes) == {1, 900, 103}
    assert not any(pid == 103 for pid, _ in forest.signals)


def test_an_unscoped_lost_pid_does_not_widen_a_known_roots_possible_reapers(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = lab.add()
    forest = NativeForest(lab, monkeypatch)
    forest.add(104, 777)  # An unrelated transient whose parent was not observed.
    parent = forest.nodes[101]["identity"]

    def discovery(root: Path) -> list[dict[str, Any]]:
        if 104 in forest.nodes:
            forest.nodes.pop(104)
            forest.add(103, 900)  # Another job under its independent baseline parent.
        return [{"identity": parent}] if 101 in forest.nodes else []

    monkeypatch.setattr(forest.proc, "agents", discovery)
    lab.now += LIFETIME
    lab.run(cleanup=True)
    assert not path.exists()
    assert set(forest.nodes) == {1, 900, 103}
    assert not any(pid in {900, 103, 104} for pid, _ in forest.signals)


def test_runner_claimed_during_rename_is_stopped_using_original_contract(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = lab.add()
    directory, calls = fake_run(lab, path, monkeypatch)
    external = lab.repo.parent / "explicit-run"
    shutil.move(str(directory), external)
    monkeypatch.setattr(
        lab.lifecycle.processes,
        "run_directories",
        lambda physical: {external} if physical.name.startswith(".expired-") else set(),
    )
    lab.now += LIFETIME
    lab.run(cleanup=True)
    assert str(external) in calls.read_text()
    assert (
        json.loads((external / "result.json").read_text())["cleanup_complete"] is True
    )
    assert not path.exists()


def test_completed_fallback_record_does_not_expire_recycled_admin_inode(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = lab.inventory.opened_identity
    monkeypatch.setattr(
        lab.inventory,
        "opened_identity",
        lambda path, *, birth=False: (
            {**real(path), "inode": 123, "birth_time_ns": None}
            if "/.git/worktrees/" in os.readlink(f"/proc/self/fd/{path}")
            else real(path)
        ),
    )
    path = lab.add()
    first = lab.run()["entries"][0]
    lab.now += LIFETIME
    lab.run(cleanup=True)
    lab.git("worktree", "prune", "--expire=now")
    lab.add("replacement", path=path)
    report = lab.run(cleanup=True)
    current = report["entries"][0]
    assert current["id"] != first["id"]
    assert current["source"] == "first_observed"
    assert current["created_at"] == lab.storage.utc(lab.now)
    assert current["selected"] is False
    assert path.exists()


def test_worktree_move_preserves_original_creation_and_deadline(lab: Lab) -> None:
    path = lab.add()
    before = lab.run()["entries"][0]
    moved = path.with_name("moved")
    lab.git("worktree", "move", str(path), str(moved))
    lab.now += LIFETIME
    report = lab.run(cleanup=True)
    after = report["entries"][0]
    assert after["id"] == before["id"]
    assert after["deadline"] == before["deadline"]
    assert not moved.exists()


def test_explicit_runner_directory_is_discovered_for_deleted_cwd(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = lab.add()
    external = lab.repo.parent / "explicit-run"
    real_iter, real_stat, real_bytes = Path.iterdir, Path.stat, Path.read_bytes
    entry = Path("/proc/777")
    monkeypatch.setattr(
        Path,
        "iterdir",
        lambda directory: (
            iter([entry]) if directory == Path("/proc") else real_iter(directory)
        ),
    )
    monkeypatch.setattr(
        Path,
        "stat",
        lambda candidate, *a, **kw: (
            SimpleNamespace(st_uid=os.getuid())
            if candidate == entry
            else real_stat(candidate, *a, **kw)
        ),
    )
    monkeypatch.setattr(
        Path,
        "read_bytes",
        lambda candidate: (
            os.fsencode(f"AGENT_RUNTIME_RUN_DIR={external}\0")
            if candidate == entry / "environ"
            else real_bytes(candidate)
        ),
    )
    monkeypatch.setattr(os, "readlink", lambda candidate: str(path) + " (deleted)")
    assert lab.lifecycle.processes.run_directories(path) == {external}


@pytest.mark.parametrize("point", ["before_pin", "after_pin"])
def test_unregistration_keeps_replacement_created_in_the_last_gap(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, point: str
) -> None:
    path = lab.add()
    original_admin = Path(lab.git("rev-parse", "--absolute-git-dir", cwd=path))
    fired: list[bool] = []

    def replace() -> None:
        if fired:
            return
        fired.append(True)
        lab.git("worktree", "add", "--force", "-qb", "replacement", str(path))
        (path / "new-work").write_text("keep this replacement")
        monkeypatch.setattr(
            lab.inventory,
            "birth_time",
            lambda fd: (
                BORN
                if os.readlink(f"/proc/self/fd/{fd}") == str(original_admin)
                or ".expired-" in os.readlink(f"/proc/self/fd/{fd}")
                else lab.now
            ),
        )

    if point == "before_pin":
        real_save = lab.storage.State.save
        saves = []

        def save(state: Any) -> None:
            real_save(state)
            if any(r["phase"] == "quarantined" for r in state.records.values()):
                saves.append(True)
                if len(saves) == 2:
                    replace()

        monkeypatch.setattr(lab.storage.State, "save", save)
    else:
        old = original_admin.stat()
        real_scandir = os.scandir

        def scandir(fd: Any) -> Any:
            if isinstance(fd, int):
                st = os.fstat(fd)
                if (st.st_dev, st.st_ino) == (old.st_dev, old.st_ino):
                    replace()
            return real_scandir(fd)

        monkeypatch.setattr(os, "scandir", scandir)
    lab.now += LIFETIME
    lab.run(cleanup=True)
    assert fired
    assert path.is_dir(), "replacement worktree was removed"
    assert (path / "new-work").read_text() == "keep this replacement"
    assert lab.git("branch", "--show-current", cwd=path) == "replacement"
    assert str(path) in lab.git("worktree", "list", "--porcelain")


@pytest.mark.parametrize("observe_missing", [False, True])
def test_external_removal_observation_retires_fallback_identity(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, observe_missing: bool
) -> None:
    real = lab.inventory.opened_identity
    monkeypatch.setattr(
        lab.inventory,
        "opened_identity",
        lambda path, *, birth=False: (
            {**real(path), "inode": 123, "birth_time_ns": None}
            if "/.git/worktrees/" in os.readlink(f"/proc/self/fd/{path}")
            else real(path)
        ),
    )
    path = lab.add()
    first = lab.run()["entries"][0]
    lab.git("worktree", "remove", str(path))
    if observe_missing:
        assert lab.run()["entries"] == []
    lab.now += LIFETIME
    lab.add("replacement", path=path)
    report = lab.run(cleanup=True)
    current = report["entries"][0]
    assert path.is_dir(), "reused administration inode inherited the old deadline"
    assert lab.records()[first["id"]]["phase"] == "absent"
    assert current["id"] != first["id"]
    assert current["created_at"] == lab.storage.utc(lab.now)
    assert current["source"] == "first_observed"
    assert current["selected"] is False
    assert path.exists()


def test_observed_registration_loss_does_not_rebind_pending_deletion_to_reused_inode(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = lab.inventory.opened_identity
    monkeypatch.setattr(
        lab.inventory,
        "opened_identity",
        lambda fd, *, birth=False: (
            {**real(fd), "inode": 123, "birth_time_ns": None}
            if "/.git/worktrees/" in os.readlink(f"/proc/self/fd/{fd}")
            else real(fd)
        ),
    )
    path = lab.add()
    lab.run()
    lab.now += LIFETIME
    with monkeypatch.context() as patch:
        patch.setattr(
            lab.inventory,
            "remove_tree",
            lambda *a: (_ for _ in ()).throw(OSError("interrupt")),
        )
        assert lab.cleaner().run(cleanup=True)[0] == 1
    lab.run()
    lab.git("worktree", "prune", "--expire=now")
    lab.add("replacement", path=path)
    (path / "new-work").write_text("keep")
    lab.run(cleanup=True)
    assert (path / "new-work").read_text() == "keep"
    assert lab.git("branch", "--show-current", cwd=path) == "replacement"


def test_new_assignment_after_scan_blocks_stop(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = lab.add()
    lab.now += LIFETIME
    cleaner = lab.cleaner()
    scans = iter([set(), {path}])
    monkeypatch.setattr(lab.module, "assigned_roots", lambda: next(scans))
    monkeypatch.setattr(
        cleaner.stopper, "stop", lambda *_: pytest.fail("stopped assigned worktree")
    )
    code, report = cleaner.run(cleanup=True)
    assert code == 1 and "agent-workflows" in report["results"][0]["error"]
    assert path.exists()
