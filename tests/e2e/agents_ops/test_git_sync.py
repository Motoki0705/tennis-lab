"""Pinned fast-forwards of the main checkout in disposable Git/systemd worlds.

Operational code runs from runtime generations, so git-sync never waits for,
stops or resumes jobs and services; it skips only for the checkout's own state.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from tests.e2e.agents_ops.test_ops_control import (
    SUPERVISOR,
    ControlEnv,
)
from tests.e2e.agents_ops.test_ops_control import (
    control as control,
)
from tests.e2e.agents_ops.test_ops_control import (
    control_factory as control_factory,
)
from tests.support.agents_ops.runtime_dev import dev_command


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


@dataclass
class SyncEnv:
    control: ControlEnv
    origin: Path
    producer: Path

    @property
    def repo(self) -> Path:
        return Path(self.control.repo)

    @property
    def directory(self) -> Path:
        return (
            Path(self.control.environment["XDG_STATE_HOME"])
            / "tennis-lab-agents/git-sync"
        )

    def publish(self, changes: dict[str, str]) -> str:
        for name, content in changes.items():
            path = self.producer / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        git(self.producer, "add", "-A")
        if changes:
            git(self.producer, "add", "-f", "--", *changes)
        git(self.producer, "commit", "-qm", "upstream update")
        git(self.producer, "push", "-q", "origin", "main")
        return git(self.producer, "rev-parse", "HEAD")

    def start(self) -> subprocess.Popen[str]:
        return subprocess.Popen(
            dev_command("git-sync", "--repo", str(self.repo)),
            env=self.control.environment,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    def run(self, reason: str, code: int = 0) -> dict[str, Any]:
        with self.start() as process:
            stdout, stderr = process.communicate(timeout=20)
        assert process.returncode == code, stdout + stderr
        result: dict[str, Any] = json.loads(stdout)
        assert result["reason"] == reason, result
        assert result == json.loads((self.directory / "status.json").read_text())
        log = [
            json.loads(row)
            for row in (self.directory / "runs.jsonl").read_text().splitlines()
        ]
        assert log[-1]["status"] == result
        assert reason in stderr
        return result


@pytest.fixture
def sync(control: ControlEnv) -> Iterator[SyncEnv]:
    repo = control.repo
    git(repo, "checkout", "-qb", "main")
    for root in (repo,):
        git(root, "config", "user.name", "Git Sync Test")
        git(root, "config", "user.email", "sync@example.invalid")
    (repo / "app.py").write_text("old\n")
    (repo / ".gitignore").write_text("data/\n.venv\n.claude/worktrees/\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "baseline")
    origin, producer = repo.parent / "origin.git", repo.parent / "producer"
    subprocess.run(["git", "clone", "--bare", "-q", str(repo), str(origin)], check=True)
    git(repo, "remote", "add", "origin", str(origin))
    subprocess.run(["git", "clone", "-q", str(origin), str(producer)], check=True)
    git(producer, "config", "user.name", "Git Sync Test")
    git(producer, "config", "user.email", "sync@example.invalid")
    yield SyncEnv(control, origin, producer)


def test_fast_forward_keeps_local_data_venv_and_worktree_and_reports_dependencies(
    sync: SyncEnv,
) -> None:
    shared = sync.repo.parent / "shared-venv"
    shared.mkdir()
    (shared / "sentinel").write_text("shared")
    (sync.repo / ".venv").symlink_to(shared, target_is_directory=True)
    (sync.repo / "data").mkdir()
    (sync.repo / "data/keep").write_text("local data")
    work = sync.repo / ".claude/worktrees/feature"
    git(sync.repo, "worktree", "add", "-qb", "feature", str(work))
    old = git(work, "rev-parse", "HEAD")
    (work / "app.py").write_text("worker edits\n")
    target = sync.publish({"app.py": "new\n", "uv.lock": "new lock\n"})
    result = sync.run("fast_forwarded")
    assert result["outcome"] == "updated"
    assert result["fetched_commit"] == target == git(sync.repo, "rev-parse", "HEAD")
    assert result["dependency_changes"] == ["uv.lock"]
    assert result["submodule_changes"] == []
    assert git(work, "rev-parse", "HEAD") == old
    assert (work / "app.py").read_text() == "worker edits\n"
    assert (shared / "sentinel").read_text() == "shared"
    assert (sync.repo / ".venv").is_symlink()
    assert (sync.repo / "data/keep").read_text() == "local data"
    status = json.loads(sync.control.run("status", "git-sync").stdout)
    assert status["targets"][0]["last_run"] == result
    sync.run("already_current")
    assert not git(sync.repo, "for-each-ref", "refs/tennis-lab/git-sync")


@pytest.mark.parametrize("staged", [False, True])
def test_tracked_changes_are_never_stashed_or_overwritten(
    sync: SyncEnv, staged: bool
) -> None:
    head = git(sync.repo, "rev-parse", "HEAD")
    sync.publish({"app.py": "upstream\n"})
    (sync.repo / "app.py").write_text("my work\n")
    if staged:
        git(sync.repo, "add", "app.py")
    sync.run("tracked_changes", 75)
    assert git(sync.repo, "rev-parse", "HEAD") == head
    assert (sync.repo / "app.py").read_text() == "my work\n"
    assert git(sync.repo, "stash", "list") == ""


@pytest.mark.parametrize(
    "marker",
    [
        "MERGE_HEAD",
        "CHERRY_PICK_HEAD",
        "REVERT_HEAD",
        "rebase-merge",
        "rebase-apply",
        "sequencer",
        "BISECT_LOG",
        "index.lock",
    ],
)
def test_in_progress_git_operations_are_distinguished(
    sync: SyncEnv, marker: str
) -> None:
    sync.publish({"app.py": "new\n"})
    head = git(sync.repo, "rev-parse", "HEAD")
    path = sync.repo / ".git" / marker
    if marker in {"rebase-merge", "rebase-apply", "sequencer"}:
        path.mkdir()
    else:
        path.write_text(head + "\n")
    result = sync.run("git_operation_in_progress", 75)
    assert marker in result["operations"]
    assert git(sync.repo, "rev-parse", "HEAD") == head
    assert path.exists()


@pytest.mark.parametrize("branch", ["feature", "detached"])
def test_only_main_in_primary_checkout_is_updated(sync: SyncEnv, branch: str) -> None:
    sync.publish({"app.py": "new\n"})
    git(
        sync.repo,
        "checkout",
        "--detach" if branch == "detached" else "-b",
        *([] if branch == "detached" else [branch]),
    )
    result = sync.run("non_main_branch", 75)
    assert result["branch"] == ("HEAD" if branch == "detached" else branch)
    assert result["fetched_commit"] is None


@pytest.mark.parametrize("diverged", [False, True])
def test_local_commits_are_not_rebased_or_reset(sync: SyncEnv, diverged: bool) -> None:
    if diverged:
        sync.publish({"upstream": "remote"})
    (sync.repo / "local").write_text("unpublished")
    git(sync.repo, "add", "local")
    git(sync.repo, "commit", "-qm", "local commit")
    before = git(sync.repo, "rev-parse", "HEAD")
    sync.run("diverged" if diverged else "local_ahead", 75)
    assert git(sync.repo, "rev-parse", "HEAD") == before


@pytest.mark.parametrize(
    "kind", ["untracked", "ignored", "symlink_parent", "directory"]
)
def test_untracked_and_ignored_collisions_preserve_local_contents(
    sync: SyncEnv, kind: str
) -> None:
    if kind == "ignored":
        path = sync.repo / "data/file"
        path.parent.mkdir()
        changes = {"data/file": "remote"}
    elif kind == "symlink_parent":
        outside = sync.repo.parent / "outside"
        outside.mkdir()
        (outside / "sentinel").write_text("external")
        path = sync.repo / "new-dir"
        path.symlink_to(outside, target_is_directory=True)
        changes = {"new-dir/file": "remote"}
    elif kind == "directory":
        path = sync.repo / "new-file"
        path.mkdir()
        (path / "inside").write_text("local")
        changes = {"new-file": "remote"}
    else:
        path = sync.repo / "new-file"
        changes = {"new-file": "remote"}
    if kind not in {"symlink_parent", "directory"}:
        path.write_text("local")
    target = sync.publish(changes)
    result = sync.run("untracked_collision", 75)
    assert result["fetched_commit"] == target
    assert path.exists()
    if kind == "symlink_parent":
        assert path.is_symlink()
        assert (path / "sentinel").read_text() == "external"
        assert not (path / "file").exists()
    elif kind == "directory":
        assert (path / "inside").read_text() == "local"
    else:
        assert path.read_text() == "local"


def test_new_tracked_data_can_coexist_with_unrelated_ignored_data(
    sync: SyncEnv,
) -> None:
    (sync.repo / "data").mkdir()
    (sync.repo / "data/local").write_text("local")
    # The upstream intentionally tracks this ignored directory's other file.
    (sync.producer / "data").mkdir()
    (sync.producer / "data/remote").write_text("remote")
    git(sync.producer, "add", "-f", "data/remote")
    sync.publish({})
    sync.run("fast_forwarded")
    assert (sync.repo / "data/local").read_text() == "local"
    assert (sync.repo / "data/remote").read_text() == "remote"


def test_submodule_pointer_changes_leave_its_checkout_untouched(sync: SyncEnv) -> None:
    source = sync.repo.parent / "submodule-source"
    source.mkdir()
    git(source, "init", "-q", "-b", "main")
    git(source, "config", "user.name", "Submodule Test")
    git(source, "config", "user.email", "submodule@example.invalid")
    (source / "model").write_text("v1")
    git(source, "add", "model")
    git(source, "commit", "-qm", "model v1")
    first = git(source, "rev-parse", "HEAD")
    git(
        sync.repo,
        "-c",
        "protocol.file.allow=always",
        "submodule",
        "add",
        "-q",
        str(source),
        "third_party/model",
    )
    git(sync.repo, "commit", "-qm", "pin model")
    git(sync.repo, "push", "-q", "origin", "main")
    git(sync.producer, "pull", "-q", "--ff-only")
    (source / "model").write_text("v2")
    git(source, "commit", "-qam", "model v2")
    second = git(source, "rev-parse", "HEAD")
    git(
        sync.producer,
        "update-index",
        "--cacheinfo",
        f"160000,{second},third_party/model",
    )
    git(sync.producer, "commit", "-qm", "advance model pin")
    git(sync.producer, "push", "-q", "origin", "main")
    module = sync.repo / "third_party/model"
    (module / "local-note").write_text("keep")
    # Even a configured recursive merge must not update the module.
    git(sync.repo, "config", "submodule.recurse", "true")
    result = sync.run("fast_forwarded")
    assert result["submodule_changes"] == [
        {"path": "third_party/model", "before": first, "after": second}
    ]
    assert git(module, "rev-parse", "HEAD") == first
    assert (module / "model").read_text() == "v1"
    assert (module / "local-note").read_text() == "keep"
    # An intentionally lagging module does not block the next main-only update.
    sync.publish({"app.py": "next\n"})
    sync.run("fast_forwarded")
    assert git(module, "rev-parse", "HEAD") == first


def test_linked_checkout_is_rejected_before_fetch(sync: SyncEnv) -> None:
    work = sync.repo.parent / "worker"
    git(sync.repo, "worktree", "add", "-qb", "worker", str(work))
    old = git(sync.repo, "rev-parse", "HEAD")
    sync.publish({"app.py": "new\n"})
    process = subprocess.run(
        dev_command("git-sync", "--repo", str(work)),
        env=sync.control.environment,
        text=True,
        capture_output=True,
        check=False,
        timeout=10,
    )
    assert process.returncode == 75
    assert json.loads(process.stdout)["reason"] == "not_main_checkout"
    assert git(sync.repo, "rev-parse", "HEAD") == old == git(work, "rev-parse", "HEAD")


def test_shared_venv_path_change_is_refused(sync: SyncEnv) -> None:
    target = sync.publish({".venv/version": "unsafe"})
    result = sync.run("protected_path_change", 75)
    assert result["paths"] == [".venv/version"]
    assert git(sync.repo, "rev-parse", "HEAD") != target


def install_git_hook(sync: SyncEnv, source: str) -> None:
    path = Path(sync.control.environment["PATH"].split(os.pathsep)[0]) / "git"
    real = shutil.which("git")
    path.write_text(
        f"#!{sys.executable}\nimport os, subprocess, sys, time\nfrom pathlib import Path\nreal = {real!r}\nargs = sys.argv[1:]\n"
        + source
    )
    path.chmod(0o700)


def test_local_git_hooks_cannot_run_dependency_or_submodule_updates(
    sync: SyncEnv,
) -> None:
    sync.publish({"app.py": "new\n"})
    marker = sync.repo.parent / "hook-ran"
    for name in ("post-merge", "reference-transaction"):
        hook = sync.repo / ".git/hooks" / name
        hook.write_text(
            f"#!{sys.executable}\nfrom pathlib import Path\nPath({str(marker)!r}).touch()\n"
        )
        hook.chmod(0o700)
    sync.run("fast_forwarded")
    assert not marker.exists()


def test_fetched_sha_survives_fetch_head_and_tracking_ref_replacement(
    sync: SyncEnv,
) -> None:
    old = git(sync.repo, "rev-parse", "HEAD")
    target = sync.publish({"app.py": "pinned\n"})
    install_git_hook(
        sync,
        f"""
code = subprocess.call([real, *args])
if 'fetch' in args and code == 0:
    subprocess.check_call([real, 'update-ref', 'refs/remotes/origin/main', {old!r}])
    Path('.git/FETCH_HEAD').write_text({old!r} + '\\n')
sys.exit(code)
""",
    )
    result = sync.run("fast_forwarded")
    assert result["fetched_commit"] == target == git(sync.repo, "rev-parse", "HEAD")
    assert git(sync.repo, "rev-parse", "origin/main") == old


@pytest.mark.parametrize("flag", ["--assume-unchanged", "--skip-worktree"])
def test_index_flags_cannot_hide_tracked_changes(sync: SyncEnv, flag: str) -> None:
    sync.publish({"app.py": "remote\n"})
    git(sync.repo, "update-index", flag, "app.py")
    (sync.repo / "app.py").write_text("hidden local edit\n")
    sync.run("index_flags", 75)
    assert (sync.repo / "app.py").read_text() == "hidden local edit\n"


def test_fetch_error_is_not_reported_as_a_skip_or_success(sync: SyncEnv) -> None:
    git(
        sync.repo,
        "remote",
        "set-url",
        "origin",
        str(sync.repo.parent / "missing-origin"),
    )
    result = sync.run("operation_failed", 2)
    assert result["outcome"] == "failed"
    assert "does not appear to be a git repository" in result["stderr"]


def test_running_jobs_and_services_neither_defer_nor_stop_the_update(
    sync: SyncEnv,
) -> None:
    state = sync.control.read()
    for unit in (
        SUPERVISOR,
        "tennis-lab-board-web.service",
        "tennis-lab-cleanup.service",
        "tennis-lab-worktree-cleanup.service",
        "tennis-lab-dispatch-judgement.service",
    ):
        state["units"][unit].update(ActiveState="active", SubState="running")
    state["dispatcher"].update(
        enabled=True,
        active_judgement={"job_id": "j1"},
        parents=[{"jobs": [{"phase": "running"}]}],
    )
    sync.control.write(state)
    target = sync.publish({"app.py": "new\n"})
    result = sync.run("fast_forwarded")
    assert result["head_after"] == target == git(sync.repo, "rev-parse", "HEAD")
    assert sync.control.calls() == []
    assert sync.control.read()["units"][SUPERVISOR]["ActiveState"] == "active"
    assert not (sync.directory / "resume.json").exists()
    assert not (sync.repo / ".git/ops-code.blocked").exists()


def test_interrupted_merge_is_a_failure_and_the_next_run_reports_the_checkout(
    sync: SyncEnv,
) -> None:
    before = git(sync.repo, "rev-parse", "HEAD")
    target = sync.publish({"app.py": "new\n"})
    install_git_hook(
        sync,
        """
if 'merge' in args:
    Path('app.py').write_text('partial checkout\\n')
    sys.exit(11)
sys.exit(subprocess.call([real, *args]))
""",
    )
    result = sync.run("operation_failed", 2)
    assert result["head_before"] == before == git(sync.repo, "rev-parse", "HEAD")
    assert sync.control.calls() == []
    (Path(sync.control.environment["PATH"].split(os.pathsep)[0]) / "git").unlink()
    sync.run("tracked_changes", 75)
    assert (sync.repo / "app.py").read_text() == "partial checkout\n"
    # A human repair, then the next run updates without any resume step.
    (sync.repo / "app.py").write_text("old\n")
    assert sync.run("fast_forwarded")["head_after"] == target
