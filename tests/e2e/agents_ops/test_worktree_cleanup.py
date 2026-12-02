"""Expiry contracts using real throwaway Git worktrees and injected time/stops."""

from __future__ import annotations

import copy
import fcntl
import importlib
import json
import os
import shutil
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.support.agents_ops.runtime_dev import dev_command, path_launcher

ROOT = Path(__file__).resolve().parents[3]
BORN = 1_790_000_000_123_456_789
LIFETIME = 336 * 3600 * 10**9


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
def test_exact_336_hour_boundary_for_dirty_locked_unmerged_worktree(
    lab: Lab, offset: int, removed: bool
) -> None:
    path = lab.add()
    (path / "local-commit").write_text("unmerged and unpushed")
    lab.git("add", "local-commit", cwd=path)
    lab.git("commit", "-qm", "local work", cwd=path)
    head = lab.git("rev-parse", "HEAD", cwd=path)
    (path / "tracked").write_text("dirty")
    (path / "untracked").write_text("discard me")
    (path / "ignored").mkdir()
    (path / "ignored/checkpoint").write_text("discard me too")
    admin = Path(lab.git("rev-parse", "--absolute-git-dir", cwd=path))
    (admin / "index.lock").write_text("Git operation in progress")
    (admin / "MERGE_HEAD").write_text(head)
    lab.git("worktree", "lock", str(path))
    lab.now = BORN + LIFETIME + offset
    report = lab.run(cleanup=True)
    assert report["entries"][0]["selected"] is removed
    assert report["entries"][0]["discarded_changes"] is True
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


def test_migrates_existing_birth_and_never_uses_mtime_or_commits(lab: Lab) -> None:
    path = lab.add()
    lab.now = BORN + LIFETIME - 1
    for candidate in (path, lab.repo / ".git/worktrees/task"):
        os.utime(candidate, (1, 1))
    first = lab.run()["entries"][0]
    assert first["created_at"] == "2026-09-21T14:13:20.123456789Z"
    assert first["source"] == "birth_time"
    assert first["expired"] is False
    assert first["deadline"] == "2026-10-05T14:13:20.123456789Z"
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
    (path / "outside-link").symlink_to(external, target_is_directory=True)
    (path / "ignored").mkdir()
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
                timeout=10,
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
            timeout=15,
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


def save_registry(lab: Lab, row: dict[str, Any]) -> Path:
    directory = lab.state_root / "parent-sessions"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "registry.json"
    path.write_text(json.dumps({"version": 1, "parents": {"o/r#1": row}}))
    return path


def parent_row() -> dict[str, Any]:
    return {
        "session": "codex:test-parent",
        "status": "active",
        "generation": 1,
        "tasks": {},
        "reviews": [],
    }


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
                "contract": {"cwd": str(path), "task_id": "a" * 32},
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
def test_manual_worker_stop_requires_runner_cleanup_proof(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, unconfirmed: bool
) -> None:
    path = lab.add()
    directory, calls = fake_run(lab, path, monkeypatch)
    row = parent_row()
    row["tasks"]["2"] = {
        "delegated": True,
        "delegation_id": "a" * 32,
        "worktree": str(path),
        "worker_runs": [
            {
                "delegation_id": "a" * 32,
                "run_dir": str(directory),
                "kind": "initial",
                "recorded_at": "2026-09-21T00:00:00Z",
            }
        ],
    }
    registry = save_registry(lab, row)
    if unconfirmed:
        monkeypatch.setenv("EXPIRY_UNCONFIRMED", "1")
    cleaner = lab.cleaner()
    cleaner.stopper.timeout = 0
    lab.now += LIFETIME
    code, report = cleaner.run(cleanup=True)
    task = json.loads(registry.read_text())["parents"]["o/r#1"]["tasks"]["2"]
    assert task["stopped"] is True
    assert calls.exists()
    assert code == int(unconfirmed)
    assert path.exists() is unconfirmed
    assert ("worker_ended" in task) is not unconfirmed
    if unconfirmed:
        assert report["results"][0]["deleted"] is False
        assert "unconfirmed" in report["results"][0]["error"]
    else:
        assert task["worker_ended"]["delegation_id"] == "a" * 32


def test_unrelated_broken_fixture_does_not_block_expired_worktree(lab: Lab) -> None:
    path = lab.add()
    fixture = lab.state_root / "parent-other-tmp/pytest-1/runner/result.json"
    fixture.parent.mkdir(parents=True)
    fixture.write_text('{"contract": {}, "contract": {}}')
    lab.now += LIFETIME
    lab.run(cleanup=True)
    assert not path.exists()
    assert fixture.read_text() == '{"contract": {}, "contract": {}}'


@pytest.mark.parametrize(
    "location",
    [
        "parent-sessions/worker-runs/delegation/turn",
        "parent-sessions/reviews/review/agent-runtime",
        "review/runs/review/agent-runtime",
    ],
)
def test_unregistered_runner_in_canonical_location_is_stopped(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, location: str
) -> None:
    path = lab.add()
    original, calls = fake_run(lab, path, monkeypatch)
    directory = lab.state_root / location
    directory.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(original), directory)
    lab.now += LIFETIME
    lab.run(cleanup=True)
    assert str(directory) in calls.read_text().splitlines()
    assert not path.exists()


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


def test_registered_external_corruption_only_blocks_its_worktree(lab: Lab) -> None:
    damaged, healthy = lab.add("damaged"), lab.add("healthy")
    directory = lab.repo.parent / "external-run"
    directory.mkdir()
    (directory / "result.json").write_text('{"result": 1, "result": 2}')
    row = parent_row()
    row["tasks"]["2"] = {
        "delegated": True,
        "delegation_id": "a" * 32,
        "worktree": str(damaged),
        "worker_runs": [
            {
                "delegation_id": "a" * 32,
                "run_dir": str(directory),
                "kind": "registered",
                "recorded_at": "2026-09-21T00:00:00Z",
            }
        ],
    }
    save_registry(lab, row)
    lab.now += LIFETIME
    code, report = lab.cleaner().run(cleanup=True)
    assert code == 1
    assert damaged.exists() and not healthy.exists()
    assert {r["path"]: r["deleted"] for r in report["results"]} == {
        str(damaged): False,
        str(healthy): True,
    }


@pytest.mark.parametrize("local_record", [False, True])
def test_superseded_run_uses_its_own_contract_and_missing_reservation_is_reported(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, local_record: bool
) -> None:
    path = lab.add()
    directory = lab.repo.parent / "old-run"
    calls = None
    if local_record:
        original, calls = fake_run(lab, path, monkeypatch)
        shutil.move(str(original), directory)
    row = parent_row()
    row["tasks"]["2"] = {
        "delegated": True,
        "delegation_id": "b" * 32,
        "worktree": str(lab.repo / "new-worktree"),
        "worker_runs": [
            {
                "delegation_id": "a" * 32,
                "run_dir": str(directory),
                "kind": "initial",
                "recorded_at": "2026-09-21T00:00:00Z",
            }
        ],
    }
    save_registry(lab, row)
    lab.now += LIFETIME
    report = lab.run(cleanup=True)
    assert not path.exists()
    if local_record:
        assert calls is not None and str(directory) in calls.read_text().splitlines()
    else:
        assert any(
            d["relation"] == "retired_reference" for d in report["stop_diagnostics"]
        )


@pytest.mark.parametrize("point", ["initial", "quarantine"])
def test_legacy_delegation_waits_for_process_confirmation_and_retries(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, point: str
) -> None:
    path = lab.add()
    row = parent_row()
    row["tasks"]["2"] = {
        "delegated": True,
        "delegation_id": "a" * 32,
        "worktree": str(path),
    }
    registry = save_registry(lab, row)
    cleaner = lab.cleaner()
    lab.now += LIFETIME
    with monkeypatch.context() as patch:

        def failed(*args: Any) -> None:
            raise lab.storage.CleanupError("native process still live")

        patch.setattr(
            cleaner.stopper,
            "stop_native" if point == "initial" else "stop_moved",
            failed,
        )
        code, report = cleaner.run(cleanup=True)
    assert code == 1 and not report["results"][0]["deleted"]
    task = json.loads(registry.read_text())["parents"]["o/r#1"]["tasks"]["2"]
    assert task["stopped"] and "worker_ended" not in task
    assert next(iter(lab.records().values()))["phase"] == (
        "stopping" if point == "initial" else "quarantined"
    )
    assert path.exists() is (point == "initial")
    lab.run(cleanup=True)
    task = json.loads(registry.read_text())["parents"]["o/r#1"]["tasks"]["2"]
    assert task["worker_ended"]["delegation_id"] == "a" * 32
    assert task["worktree_expiry"]["termination"]["source"] == "local_process_absence"
    assert "runner" in task["worker_ended"]["evidence"]
    assert not path.exists()


def test_dry_run_reports_related_corruption_without_stopping_or_repairing(
    lab: Lab,
) -> None:
    path = lab.add()
    directory = lab.state_root / "parent-sessions/worker-runs/delegation/run"
    directory.mkdir(parents=True)
    (directory / "result.json").write_text('{"contract": 1, "contract": 2}')
    (directory / "invocation.json").write_text(
        json.dumps({"contract": {"cwd": str(path)}})
    )
    row = parent_row()
    row["tasks"]["2"] = {"delegated": True, "worktree": str(path)}
    registry = save_registry(lab, row)
    original = registry.read_bytes()
    lab.now += LIFETIME
    code, report = lab.cleaner().run(cleanup=True, dry_run=True)
    assert code == 1 and report["results"] == [] and path.exists()
    assert registry.read_bytes() == original
    assert "related runner record" in report["stop_preflight"][0]["errors"][0]
    assert report["stop_preflight"][0]["legacy_delegations"] == ["2"]
    assert "duplicate keys" in report["errors"][0]


@pytest.mark.parametrize("multiple", [False, True])
def test_parent_ownership_is_released_and_native_process_is_stopped(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, multiple: bool
) -> None:
    path = lab.add()
    row = parent_row()
    ident = {"pid": 123456, "boot_id": "fake", "start_ticks": "1"}
    row["owner_runtime"] = {
        "cwd": str(path),
        "process": ident,
        "session": row["session"],
        "generation": row["generation"],
    }
    registry = save_registry(lab, row)
    expected = [{"repo": "o/r", "parent": 1}]
    if multiple:
        # Only the first assignment has native provenance. Other assignments
        # in that exact session still share the expiring process.
        sibling = {**parent_row(), "status": "handoff_pending", "generation": 4}
        unrelated = {**parent_row(), "session": "codex:unrelated-parent"}
        confirm = importlib.import_module("parent.state").confirm_owner_mode
        for entry in (row, sibling):
            confirm(entry, "manual")
        registry.write_text(
            json.dumps(
                {
                    "version": 1,
                    "parents": {"o/r#22": sibling, "o/r#1": row, "o/r#99": unrelated},
                }
            )
        )
        expected.append({"repo": "o/r", "parent": 22})
    stopped = []
    running = [{"identity": ident, "sessions": []}]
    monkeypatch.setattr(
        lab.lifecycle.processes,
        "agents",
        lambda root: list(running) if root == path else [],
    )

    def stop(identity: Any, **kwargs: Any) -> None:
        stopped.extend([identity] if identity else [])
        running.clear()
        lab.real_stop_tree(identity, **kwargs)

    monkeypatch.setattr(
        lab.lifecycle.processes,
        "stop_tree",
        stop,
    )
    lab.now += LIFETIME
    report = lab.run(cleanup=True)
    assert report["results"][0]["released_parents"] == expected
    records = [
        json.loads(line)
        for line in (lab.state / "results.jsonl").read_text().splitlines()
    ]
    assert records[-1]["released_parents"] == expected
    assert "test-parent" not in json.dumps(report)
    parents = json.loads(registry.read_text())["parents"]
    current = parents["o/r#1"]
    assert stopped and all(item == ident for item in stopped)
    assert current["status"] == "released"
    assert current["worktree_expiry"]["result"] == "stopped"
    if multiple:
        assert parents["o/r#22"]["status"] == "released"
        assert parents["o/r#99"]["status"] == "active"
    assert not path.exists()


def test_fd_only_native_agent_releases_manual_parent_ownership(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = lab.add()
    forest = NativeForest(lab, monkeypatch)
    row = parent_row()
    registry = save_registry(lab, row)
    monkeypatch.setattr(forest.proc, "agents", lambda root: [])
    monkeypatch.setattr(
        forest.proc,
        "agent_metadata",
        lambda ident: {"identity": ident, "sessions": [row["session"]]},
    )

    def scan(root: Path, **kwargs: Any) -> dict[str, Any]:
        found = [forest.nodes[101]["identity"]] if 101 in forest.nodes else []
        return {
            "path": str(root),
            "references": [
                {
                    "identity": ident,
                    "comm": "codex",
                    "references": [{"item": "fd/3", "path": str(root / "file")}],
                }
                for ident in found
            ],
            "uninspectable": [],
            "errors": [],
            "related": [*(kwargs.get("related") or []), *found],
        }

    monkeypatch.setattr(lab.references, "scan", scan)
    lab.now += LIFETIME
    lab.run(cleanup=True)
    current = json.loads(registry.read_text())["parents"]["o/r#1"]
    assert current["status"] == "released"
    assert not path.exists() and {101, 102}.isdisjoint(forest.nodes)


@pytest.mark.parametrize("phase", ["reserved", "starting"])
def test_dispatcher_jobs_finish_and_free_child_reservations(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    path = lab.add()
    row = parent_row()
    directory, _ = fake_run(lab, path, monkeypatch)
    if phase == "reserved":
        runtime_dir = lab.repo.parent / "not-launched"
    else:
        runtime_dir = directory.parent / "dispatch"
        runtime_dir.mkdir()
        shutil.move(str(directory), str(runtime_dir / "runtime"))
    row["tasks"]["2"] = {
        "delegated": True,
        "delegation_id": "a" * 32,
        "worktree": str(path),
    }
    job = {
        "id": "job",
        "phase": phase,
        "role": "implementation",
        "child": 2,
        "delegation_id": "a" * 32,
        "directory": str(runtime_dir),
        "task_id": "a" * 32,
        "cwd": str(path),
        "runner": str(lab.repo.parent / "fake-runner"),
        "worker": None,
        "runner_exit": None,
    }
    row["dispatch"] = {"jobs": {"job": job}, "phase": "waiting", "events": []}
    registry = save_registry(lab, row)
    monkeypatch.setattr(
        lab.lifecycle, "managed", lambda current: current.get("dispatch")
    )
    waited = []
    if phase == "starting":
        attempts = []

        @contextmanager
        def delayed_launcher(lock: Path) -> Any:
            attempts.append(lock)
            if len(attempts) == 1:
                # The launcher records its exit after the runner has stopped,
                # while cleanup is outside the shared registry lock.
                data = json.loads(registry.read_text())
                data["parents"]["o/r#1"]["dispatch"]["jobs"]["job"]["runner_exit"] = 143
                registry.write_text(json.dumps(data))
                yield None
            else:
                yield 1

        monkeypatch.setattr(lab.lifecycle, "gate", delayed_launcher)
        monkeypatch.setattr(
            lab.lifecycle,
            "Event",
            lambda: SimpleNamespace(wait=lambda duration: waited.append(duration)),
        )
    lab.now += LIFETIME
    lab.run(cleanup=True)
    current = json.loads(registry.read_text())["parents"]["o/r#1"]
    assert current["tasks"]["2"]["stopped"] is True
    assert current["tasks"]["2"]["worker_ended"]["delegation_id"] == "a" * 32
    assert current["dispatch"]["jobs"]["job"]["phase"] == "ended"
    if phase == "starting":
        assert waited
        assert current["dispatch"]["jobs"]["job"]["runner_exit"] == 143
    assert not path.exists()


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

    def redirect(stopper: Any, root: Path, stamp: str, *, expiry_id: str) -> None:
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
        lambda root: (
            [{"identity": parent, "sessions": []}] if 101 in forest.nodes else []
        ),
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
        lambda root: (
            [{"identity": parent, "sessions": []}] if 101 in forest.nodes else []
        ),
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
        return [{"identity": parent, "sessions": []}] if 101 in forest.nodes else []

    monkeypatch.setattr(forest.proc, "agents", discovery)
    lab.now += LIFETIME
    lab.run(cleanup=True)
    assert not path.exists()
    assert set(forest.nodes) == {1, 900, 103}
    assert not any(pid in {900, 103, 104} for pid, _ in forest.signals)


def test_legacy_parent_session_is_linked_by_existing_herdr_process_stamp(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib

    path = lab.add()
    row = parent_row()
    registry = save_registry(lab, row)
    directory = lab.state_root / "herdr-labels/panes"
    directory.mkdir(parents=True)
    (directory / "pane.json").write_text(
        json.dumps(
            {
                "version": 1,
                "owner": hashlib.sha256(row["session"].encode()).hexdigest(),
                "processes": [{"pid": 123, "start": "456"}],
                "state": "active",
            }
        )
    )
    remaining = [
        {
            "identity": {"pid": 123, "start_ticks": "456", "boot_id": "fake"},
            "sessions": [],
        }
    ]
    monkeypatch.setattr(
        lab.lifecycle.processes,
        "agents",
        lambda root: list(remaining) if root == path else [],
    )

    def stop(identity: Any, **kwargs: Any) -> None:
        remaining.clear()
        lab.real_stop_tree(identity, **kwargs)

    monkeypatch.setattr(
        lab.lifecycle.processes,
        "stop_tree",
        stop,
    )
    lab.now += LIFETIME
    lab.run(cleanup=True)
    assert json.loads(registry.read_text())["parents"]["o/r#1"]["status"] == "released"


def test_split_registry_interruption_is_replayed_before_reading_ownership(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = lab.add()
    row = parent_row()
    row["owner_runtime"] = {
        "cwd": str(path),
        "process": {"pid": 123, "boot_id": "fake", "start_ticks": "1"},
        "session": row["session"],
        "generation": row["generation"],
    }
    registry = save_registry(lab, row)
    state = importlib.import_module("parent.state")
    sibling = parent_row() | {"generation": 7, "status": "handoff_pending"}
    for manual in (row, sibling):
        state.confirm_owner_mode(manual, "manual")
    registry.write_text(
        json.dumps({"version": 1, "parents": {"o/r#1": row, "o/r#2": sibling}})
    )
    Store = state.Store
    store = Store(registry.parent)
    with store.locked():
        store.migrate()
    running = [{"identity": row["owner_runtime"]["process"], "sessions": []}]
    monkeypatch.setattr(
        lab.lifecycle.processes,
        "agents",
        lambda root: list(running) if root == path else [],
    )

    def stop(*args: Any, **kwargs: Any) -> None:
        running.clear()
        lab.real_stop_tree(*args, **kwargs)

    monkeypatch.setattr(lab.lifecycle.processes, "stop_tree", stop)
    native = importlib.import_module("parent.registry_native").NativeRegistry
    original = native.request
    journal = registry.with_name("worktree-expiry-transaction.json")

    class Crash(BaseException):
        pass

    def interrupt(client: Any, op: str, **fields: Any) -> Any:
        if client.path == registry and op == "publish":
            staged = next(registry.parent.glob(f".{journal.name}.*.tmp"))
            staged.replace(journal)
            first, second = (
                change
                for change in json.loads(journal.read_text())["changes"]
                if change["path"] != registry.name
            )
            assert first["after"]["generation"] == 1
            assert second["after"]["generation"] == 7
            path = registry.parent / first["path"]
            pending = next(
                entry
                for entry in path.parent.glob(f".{path.name}.*.tmp")
                if json.loads(entry.read_text()) == first["after"]
            )
            pending.replace(path)
            assert json.loads(path.read_text())["status"] == "released"
            assert (
                json.loads((registry.parent / second["path"]).read_text())["status"]
                == "handoff_pending"
            )
            raise Crash()
        return original(client, op, **fields)

    lab.now += LIFETIME
    with monkeypatch.context() as patch:
        patch.setattr(native, "request", interrupt)
        with pytest.raises(Crash):
            lab.cleaner().run(cleanup=True)
    assert json.loads(registry.read_text())["parents"]["o/r#1"]["status"] == "active"
    with pytest.raises(state.RegistryStateError) as mismatch:
        store.read_record("o/r#1")
    assert mismatch.value.reason == "registry_mismatch"

    records = sorted((registry.parent / "parents").glob("*.json"))
    assert len(records) == 2
    before = {path: path.read_bytes() for path in (registry, *records, journal)}
    peer = parent_row() | {"session": "codex:other-parent"}
    with (
        pytest.raises(state.RegistryStateError) as caught,
        Store(registry.parent).locked() as writer,
    ):
        writer.parents["o/r#3"] = peer
        writer.save()
    assert caught.value.reason == "registry_expiry_journal"
    assert before == {path: path.read_bytes() for path in before}
    assert sorted((registry.parent / "parents").glob("*.json")) == records

    report = lab.run(cleanup=True)
    assert report["results"][0]["deleted"] is True
    expected = [{"repo": "o/r", "parent": 1}, {"repo": "o/r", "parent": 2}]
    assert report["results"][0]["released_parents"] == expected
    assert lab.run(cleanup=True)["results"] == []
    released = store.read_data()["parents"]
    assert all(row["status"] == "released" for row in released.values())
    assert not journal.exists()
    with Store(registry.parent).locked() as writer:
        writer.parents["o/r#3"] = peer
        writer.save()
    assert store.read_data()["parents"] == {**released, "o/r#3": peer}


@pytest.mark.parametrize("reassigned", [1, 2, 0])
def test_expiry_reports_every_release_after_reassignment(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, reassigned: int
) -> None:
    path = lab.add()
    row = parent_row()
    registry = save_registry(lab, row)
    state = importlib.import_module("parent.state")
    store = state.Store(registry.parent)
    with store.locked():
        sibling = {**parent_row(), "generation": 2}
        for entry in (store.parents["o/r#1"], sibling):
            state.confirm_owner_mode(entry, "manual")
        store.parents["o/r#2"] = sibling
        store.save()
        store.migrate()

    agent = {
        "identity": {"pid": 123456, "boot_id": "fake", "start_ticks": "1"},
        "sessions": [row["session"]],
    }
    save = lab.storage.State.save

    class Interrupted(BaseException):
        pass

    def interrupt(saved: Any) -> None:
        if any(entry.get("released_parents") for entry in saved.records.values()):
            raise Interrupted
        save(saved)

    def stop(*args: Any, **kwargs: Any) -> None:
        remaining.clear()
        lab.real_stop_tree(*args, **kwargs)

    remaining = [agent]
    monkeypatch.setattr(
        lab.lifecycle.processes,
        "agents",
        lambda root: list(remaining) if root == path else [],
    )
    monkeypatch.setattr(lab.lifecycle.processes, "stop_tree", stop)
    lab.now += LIFETIME
    with monkeypatch.context() as patch:
        patch.setattr(lab.storage.State, "save", interrupt)
        with pytest.raises(Interrupted):
            lab.run(cleanup=True)

    assert all(
        entry["status"] == "released" for entry in store.read_data()["parents"].values()
    )
    with store.locked():
        for number in range(1, reassigned + 1):
            key = f"o/r#{number}"
            old = store.parents[key]
            store.parents[key] = state.start_fresh_assignment(
                old,
                f"codex:replacement-{number}",
                old["generation"] + 1,
                origin="register",
                owner_mode="manual",
            )
        store.save()

    before = store.read_data()["parents"]
    report = lab.run(cleanup=True)
    expected = [{"repo": "o/r", "parent": 1}, {"repo": "o/r", "parent": 2}]
    assert report["results"][0]["released_parents"] == expected
    log = (lab.state / "results.jsonl").read_text().splitlines()
    assert json.loads(log[-1])["released_parents"] == expected
    assert "replacement-" not in json.dumps(report) + log[-1]
    after = store.read_data()["parents"]
    for number in range(1, reassigned + 1):
        key = f"o/r#{number}"
        assert after[key] == before[key]
    assert lab.run(cleanup=True)["results"] == []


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


@pytest.mark.parametrize(
    "binding", ["old_session", "old_generation", "unbound", "old_dispatch"]
)
def test_stale_parent_runtime_does_not_release_new_owner_or_children(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, binding: str
) -> None:
    old = lab.add()
    row = parent_row()
    row["generation"] = 2
    saved = {
        "cwd": str(old),
        "process": {"pid": 123, "boot_id": "fake", "start_ticks": "1"},
        "session": row["session"],
        "generation": row["generation"],
    }
    if binding == "old_session":
        saved["session"] = "codex:old-owner"
    elif binding == "old_generation":
        saved["generation"] = 1
    elif binding == "unbound":
        saved.pop("session")
        saved.pop("generation")
    else:
        saved["cwd"] = str(lab.repo / ".claude/worktrees/new-owner")
        row["dispatch"] = {
            "session": row["session"],
            "jobs": {
                "old": {
                    "role": "parent",
                    "cwd": str(old),
                    "authorization": {"generation": 1},
                    "phase": "ended",
                }
            },
        }
        monkeypatch.setattr(
            lab.lifecycle, "managed", lambda current: current.get("dispatch")
        )
    row["owner_runtime"] = saved
    row["tasks"]["2"] = {
        "worktree": str(lab.repo / ".claude/worktrees/other"),
        "stopped": False,
    }
    registry = save_registry(lab, row)
    monkeypatch.setattr(lab.lifecycle.processes, "agents", lambda root: [])
    stopped = []

    def stop(identity: Any, **kwargs: Any) -> None:
        stopped.extend([identity] if identity else [])
        lab.real_stop_tree(identity, **kwargs)

    monkeypatch.setattr(
        lab.lifecycle.processes,
        "stop_tree",
        stop,
    )
    lab.now += LIFETIME
    lab.run(cleanup=True)
    current = json.loads(registry.read_text())["parents"]["o/r#1"]
    assert current["status"] == "active"
    assert current["tasks"]["2"]["stopped"] is False
    assert not stopped


@pytest.mark.parametrize("location", ["moved-single", "moved-shared", "unverified"])
def test_expiry_preserves_assignments_with_only_stale_worktree_provenance(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, location: str
) -> None:
    expired = lab.add()
    owner = parent_row()
    ident = {"pid": 123456, "boot_id": "fake", "start_ticks": "1"}
    owner["owner_runtime"] = {
        "cwd": str(expired),
        "process": ident,
        "session": owner["session"],
        "generation": owner["generation"],
    }
    owner["tasks"]["50"] = {"worktree": str(lab.repo), "stopped": False}
    registry = save_registry(lab, owner)
    state = importlib.import_module("parent.state")
    store = state.Store(registry.parent)
    if location == "moved-shared":
        with store.locked():
            sibling = parent_row() | {
                "generation": 2,
                "tasks": {"51": {"worktree": str(lab.repo), "stopped": False}},
                "owner_runtime": {
                    **owner["owner_runtime"],
                    "generation": 2,
                    "cwd": str(lab.repo),
                },
            }
            for entry in (store.parents["o/r#1"], sibling):
                state.confirm_owner_mode(entry, "manual")
            store.parents["o/r#2"] = sibling
            store.save()
            store.migrate()
    before = store.read_data()
    moved = {
        ident["pid"]: {
            "identity": ident,
            "uid": os.getuid(),
            "parent": 1,
            "cwd": str(lab.repo),
            "identity_lost": False,
            "scope_uncertain": False,
        }
    }
    monkeypatch.setattr(
        lab.lifecycle.processes,
        "snapshot",
        lambda: moved if location != "unverified" else {},
    )
    monkeypatch.setattr(lab.lifecycle.processes, "agents", lambda root: [])
    stopped = []

    def stop(identity: Any, **kwargs: Any) -> None:
        if identity is not None:
            stopped.append(identity)
        lab.real_stop_tree(identity, **kwargs)

    monkeypatch.setattr(lab.lifecycle.processes, "stop_tree", stop)
    lab.now += LIFETIME
    report = lab.run(cleanup=True)
    assert report["results"][0]["deleted"] is True
    assert not report["results"][0].get("released_parents")
    assert store.read_data() == before
    assert not stopped
    assert report["stop_diagnostics"] == [
        {"repo": "o/r", "parent": 1, "reason": "owner_scope_unverified"}
    ]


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
