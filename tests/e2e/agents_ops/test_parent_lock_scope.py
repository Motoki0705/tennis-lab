"""Registry lock boundaries with delayed fake GitHub and disposable state."""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from tests.e2e.agents_ops.test_parent_session import ParentEnv
from tests.e2e.agents_ops.test_parent_session import parent_env as parent_env
from tests.e2e.agents_ops.test_project_progress import ProjectEnv
from tests.e2e.agents_ops.test_project_progress import project_env as project_env

# Instrument the real lock in the parent process without adding production
# logging. Times bracket acquired intervals, excluding time spent waiting.
TRACE_PARENT = r"""
import fcntl, json, os, sys, time
from contextlib import contextmanager
from parent.state import Store
from parent.cli_impl import main
original_flock, original_locked = fcntl.flock, Store.locked
active = False
def event(kind, mode=None):
    with open(os.environ["PARENT_LOCK_TRACE"], "a") as stream:
        stream.write(json.dumps({"pid": os.getpid(), "event": kind, "mode": mode, "time": time.monotonic()}) + "\n")
def flock(file, operation):
    global active
    registry = str(getattr(file, "name", "")).endswith("/registry.lock")
    if registry and operation == fcntl.LOCK_UN:
        event("released")
        active = False
    result = original_flock(file, operation)
    if registry and operation in (fcntl.LOCK_EX, fcntl.LOCK_SH):
        event("acquired", "exclusive" if operation == fcntl.LOCK_EX else "shared")
        active = True
    return result
@contextmanager
def locked(self):
    global active
    with original_locked(self) as store:
        try:
            yield store
        finally:
            if active:
                event("released")
                active = False
fcntl.flock, Store.locked = flock, locked
sys.exit(main())
"""

TRACE_GH = r"""
import fcntl, json, os, pathlib, sys, time
args = sys.argv[1:]
if "--method" in args and args[args.index("--method") + 1] == "GET":
    endpoint = next(a for a in args if a == "user" or a.startswith("repos/"))
    lock_path = pathlib.Path(os.environ["XDG_STATE_HOME"]) / "tennis-lab-agents/parent-sessions/registry.lock"
    held = False
    if lock_path.exists():
        with lock_path.open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                held = True
    started = time.monotonic()
    time.sleep(float(os.environ.get("PARENT_GET_DELAY", "0")))
    if endpoint == os.environ.get("PARENT_GATE_ENDPOINT"):
        gate = pathlib.Path(os.environ["PARENT_GATE"])
        (gate / os.environ["PARENT_GATE_TAG"]).touch()
        deadline = time.monotonic() + 10
        while not (gate / "release").exists():
            if time.monotonic() > deadline:
                raise RuntimeError("test GitHub gate timed out")
            time.sleep(0.01)
    with open(os.environ["PARENT_GET_TRACE"], "a") as stream:
        stream.write(json.dumps({"owner": os.getppid(), "endpoint": endpoint, "held": held, "start": started, "end": time.monotonic()}) + "\n")
"""


def instrument(p: ParentEnv) -> None:
    gh = p.root / "bin/gh"
    shebang, body = gh.read_text().split("\n", 1)
    gh.write_text(shebang + "\n" + TRACE_GH + body)
    p.env.update(
        PARENT_GET_TRACE=str(p.root / "get-trace.jsonl"),
        PARENT_LOCK_TRACE=str(p.root / "lock-trace.jsonl"),
    )


def traced_cli(
    p: ParentEnv,
    *args: str,
    parent: str = "1",
    extra: dict[str, str] | None = None,
) -> tuple[subprocess.CompletedProcess[str], float]:
    started = time.monotonic()
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            TRACE_PARENT,
            "--repo",
            "o/r",
            "--parent",
            parent,
            *args,
        ],
        cwd=p.repo,
        env={**p.env, **(extra or {})},
        text=True,
        capture_output=True,
        timeout=45,
        check=False,
    )
    return result, time.monotonic() - started


def rows(path: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def intervals(
    p: ParentEnv, pid: int | None = None, *, mode: str | None = None
) -> list[tuple[float, float]]:
    active = {}
    result = []
    for row in rows(p.env["PARENT_LOCK_TRACE"]):
        if pid is not None and row["pid"] != pid:
            continue
        owner = row["pid"]
        if row["event"] == "acquired":
            assert owner not in active
            active[owner] = row
        else:
            acquired = active.pop(owner)
            if mode is None or acquired["mode"] == mode:
                result.append((acquired["time"], row["time"]))
    assert not active
    return sorted(result)


def wait_for(path: Path) -> None:
    deadline = time.monotonic() + 8
    while not path.exists():
        assert time.monotonic() < deadline, "parent did not reach the fake GitHub gate"
        time.sleep(0.01)


@pytest.mark.parametrize("command", ["register", "reconcile", "repair-progress", "status"])
def test_github_reads_do_not_hold_registry_lock(
    parent_env: ParentEnv, command: str
) -> None:
    p = parent_env
    if command != "register":
        p.cli("register")
    instrument(p)
    args = {
        "register": ("register", "--summary", "ロック検査の担当"),
        "repair-progress": ("reconcile", "--repair-progress"),
    }.get(command, (command,))
    result, elapsed = traced_cli(p, *args, extra={"PARENT_GET_DELAY": "0.05"})
    assert result.returncode == 0, result.stderr + result.stdout
    spans = [] if command == "status" else intervals(p)
    if command == "status":
        assert not Path(p.env["PARENT_LOCK_TRACE"]).exists()
    held_seconds = sum(end - start for start, end in spans)
    gets = rows(p.env["PARENT_GET_TRACE"])
    (p.root / "measurement.json").write_text(
        json.dumps({"command": command, "elapsed": elapsed, "held": held_seconds})
    )
    print(
        f"{command}: elapsed={elapsed:.3f}s, registry-held={held_seconds:.3f}s, "
        f"GETs={len(gets)}, GETs-under-lock={sum(row['held'] for row in gets)}"
    )
    assert gets
    assert not any(row["held"] for row in gets)
    for get in gets:
        assert all(end <= get["start"] or start >= get["end"] for start, end in spans)


def test_two_reconciles_fetch_concurrently_and_serialize_local_checks(
    parent_env: ParentEnv,
) -> None:
    p = parent_env
    p.cli("register")
    peer = {"CLAUDE_CODE_SESSION_ID": "test-peer"}
    p.cli("register", parent="2", extra=peer)
    instrument(p)
    gate = p.root / "gate"
    gate.mkdir()
    shared = {
        "PARENT_GATE_ENDPOINT": "user",
        "PARENT_GATE": str(gate),
        "PARENT_GET_DELAY": "0.05",
    }
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(
            traced_cli, p, "reconcile", extra={**shared, "PARENT_GATE_TAG": "first"}
        )
        second = pool.submit(
            traced_cli,
            p,
            "reconcile",
            parent="2",
            extra={**shared, **peer, "PARENT_GATE_TAG": "second"},
        )
        try:
            wait_for(gate / "first")
            wait_for(gate / "second")
        finally:
            (gate / "release").touch()
        results = [first.result(), second.result()]
    assert all(r.returncode == 0 for r, _ in results), [r.stderr for r, _ in results]
    assert len({row["pid"] for row in rows(p.env["PARENT_LOCK_TRACE"])}) == 2
    exclusive = intervals(p, mode="exclusive")
    shared_locks = intervals(p, mode="shared")
    # Read snapshots can overlap. Exclusive registry checks must not overlap
    # any other hold, and no process may hold either mode during its own GET.
    assert exclusive
    assert all(
        end <= next_start
        for (_, end), (next_start, _) in zip(exclusive, exclusive[1:], strict=False)
    )
    assert all(
        end <= shared_start or shared_end <= start
        for start, end in exclusive
        for shared_start, shared_end in shared_locks
    )
    gets = rows(p.env["PARENT_GET_TRACE"])
    for get in gets:
        assert all(
            end <= get["start"] or start >= get["end"]
            for start, end in intervals(p, get["owner"])
        )
    elapsed = max(elapsed for _, elapsed in results)
    get_seconds = sum(row["end"] - row["start"] for row in gets)
    print(f"two reconciles: elapsed={elapsed:.3f}s, total GET time={get_seconds:.3f}s")
    # Both operations spend the injected delay concurrently, not in a serial queue.
    assert any(
        a["owner"] != b["owner"]
        and max(a["start"], b["start"]) < min(a["end"], b["end"])
        for a in gets
        for b in gets
    )


@pytest.mark.parametrize(
    "change",
    ["session", "generation", "status", "tasks", "reviews", "extension"],
)
def test_delegation_revalidates_after_a_registry_change(
    parent_env: ParentEnv, change: str
) -> None:
    p = parent_env
    p.agreed()
    p.child("lock-scope")
    worktree = p.worktree("lock-scope")
    before_github = p.state()
    instrument(p)
    gate = p.root / "gate"
    gate.mkdir()
    extra = {
        "PARENT_GATE_ENDPOINT": "repos/o/r/issues/1",
        "PARENT_GATE": str(gate),
        "PARENT_GATE_TAG": "fetching",
    }
    state = importlib.import_module("parent.state")
    directory = Path(p.env["XDG_STATE_HOME"]) / "tennis-lab-agents/parent-sessions"
    archived_review = {
        "request": {"schema_version": 1, "review_run_id": "fixture-archived-review"},
        "state": "completed",
    }
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(
            traced_cli,
            p,
            "delegate",
            "--reserve-only",
            "--child",
            "10",
            "--agent",
            "codex",
            "--branch",
            "codex/lock-scope",
            "--worktree",
            str(worktree),
            extra=extra,
        )
        try:
            wait_for(gate / "fetching")
            # A concurrent writer must be able to enter while GET is pending.
            with (directory / "registry.lock").open("a") as probe:
                state.fcntl.flock(probe, state.fcntl.LOCK_EX | state.fcntl.LOCK_NB)
            with state.Store(directory).locked() as store:
                row = store.parents["o/r#1"]
                if change == "session":
                    row["session"] = "claude:test-new-owner"
                elif change == "generation":
                    row["generation"] += 1
                elif change == "status":
                    row["status"] = "released"
                elif change == "tasks":
                    row["tasks"]["10"] = {"delegated": True, "delegation_id": "peer"}
                elif change == "reviews":
                    row["reviews"].append(archived_review)
                elif change == "extension":
                    row["extra_evidence"] = "recorded concurrently"
                else:
                    store.parents["o/r#2"] = {**row, "session": "claude:test-peer"}
                store.save()
                expected = store.path.read_bytes()
        finally:
            (gate / "release").touch()
        result, _ = pending.result()
    if change in {"reviews", "extension"}:
        assert result.returncode == 0, result.stderr + result.stdout
        value = json.loads(result.stdout)
        assert value["child"] == 10 and value["assignment"]["worktree"] == str(worktree)
        current = state.Store(directory).read_record("o/r#1")
        assert current["tasks"]["10"]["delegation_id"] == value["assignment"]["delegation_id"]
        if change == "reviews":
            assert current["reviews"] == [archived_review]
        else:
            assert current["extra_evidence"] == "recorded concurrently"
        after_github = p.state()
        assert after_github["parents"] == before_github["parents"]
        child = dict(after_github["issues"]["10"])
        body, sep, metadata = child["body"].partition("\n## 成果物・関連PR\n")
        assert sep and "branch: `codex/lock-scope`" in metadata
        child["body"] = body.rstrip()
        original = before_github["issues"]["10"]
        assert child == {**original, "body": original["body"].rstrip()}
    else:
        assert result.returncode == 2, result.stderr + result.stdout
        error = json.loads(result.stderr)
        assert error["applied"] == "none"
        if change == "tasks":
            assert "already delegated" in error["reason"]
        else:
            assert error["error"] == "assignment_changed"
        assert (directory / "registry.json").read_bytes() == expected
        assert p.state() == before_github
    assert p.env["CLAUDE_CODE_SESSION_ID"] not in result.stderr
    assert str(directory) not in result.stderr


def test_failed_get_reacquires_and_releases_the_registry_lock(
    parent_env: ParentEnv,
) -> None:
    p = parent_env
    p.cli("register")
    instrument(p)
    result, _ = traced_cli(
        p,
        "reconcile",
        extra={"PARENT_FAIL_GET_PATH": "repos/o/r/issues/1"},
    )
    assert result.returncode == 2
    spans = intervals(p)
    assert len(spans) > 1
    assert not any(get["held"] for get in rows(p.env["PARENT_GET_TRACE"]))
    state = importlib.import_module("parent.state")
    directory = Path(p.env["XDG_STATE_HOME"]) / "tennis-lab-agents/parent-sessions"
    with (directory / "registry.lock").open("a") as probe:
        state.fcntl.flock(probe, state.fcntl.LOCK_EX | state.fcntl.LOCK_NB)
    p.cli("reconcile")


PROJECT_GH_LOCK_CHECK = r"""
import fcntl, io, json, os, pathlib, re, sys
operation = None
if sys.argv[1:3] == ["api", "graphql"]:
    payload = sys.stdin.read()
    sys.stdin = io.StringIO(payload)
    query = json.loads(payload)["query"]
    reading = query.lstrip().startswith("query ")
    operation = "query" if reading else re.search(r"\{ (\w+)\(input", query)[1]
elif "--method" in sys.argv and sys.argv[sys.argv.index("--method") + 1] == "POST":
    operation = "createProjectView"
if operation:
    directory = pathlib.Path(os.environ["XDG_STATE_HOME"]) / "tennis-lab-agents/parent-sessions"
    with (directory / "registry.lock").open("a") as probe:
        held = False
        try:
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            held = True
        assert not held, "registry lock held during Project I/O"
        if os.environ.get("PARENT_TEST_CHANGE_REGISTRY") == operation:
            path = directory / "registry.json"
            state = json.loads(path.read_text())
            row = state["parents"]["o/r#1204"]
            if os.environ.get("PARENT_TEST_KEEP_OWNER"):
                if "project_test_update" not in row:
                    row["project_test_update"] = True
                    path.write_text(json.dumps(state))
            else:
                row["generation"] += 1
                path.write_text(json.dumps(state))
"""


@pytest.mark.parametrize("change_registry", [False, True])
def test_project_query_lock_boundary_and_stale_write_rejection(
    project_env: ProjectEnv, change_registry: bool
) -> None:
    p = project_env
    fake = p.tmp / "bin/gh"
    shebang, body = fake.read_text().split("\n", 1)
    fake.write_text(shebang + "\n" + PROJECT_GH_LOCK_CHECK + body)
    before = p.state()
    result = p.run(
        "project-setup",
        "--apply",
        ok=not change_registry,
        **({"PARENT_TEST_CHANGE_REGISTRY": "query"} if change_registry else {}),
    )
    if change_registry:
        failure = json.loads(result.stderr)
        assert failure["error"] == "assignment_changed"
        assert failure["applied"] == "none"
        assert not p.mutations() and p.state() == before
    else:
        assert p.mutations()
        assert any(
            call["payload"] and call["payload"]["query"].startswith("query ")
            for call in p.calls()
            if call["args"][:2] == ["api", "graphql"]
        )


PROJECT_WRITES = [
    ("project-setup", "createProjectV2Field"),
    ("project-setup", "createProjectView"),
    ("project-sync", "addProjectV2ItemById"),
]


def project_event(p: ProjectEnv, command: str) -> tuple[str, ...]:
    if command == "project-sync":
        p.run("project-setup", "--apply")
        return "--event", "initial", "--spec", p.spec(p.initial())
    return ()


@pytest.mark.parametrize(("command", "operation"), PROJECT_WRITES)
def test_project_write_owner_conflict_preserves_applied_write_and_recovers(
    project_env: ProjectEnv, command: str, operation: str
) -> None:
    p = project_env
    event = project_event(p, command)
    before = len(p.mutations())
    fake = p.tmp / "bin/gh"
    shebang, body = fake.read_text().split("\n", 1)
    fake.write_text(shebang + "\n" + PROJECT_GH_LOCK_CHECK + body)
    result = p.run(
        command,
        *event,
        "--apply",
        ok=False,
        PARENT_TEST_CHANGE_REGISTRY=operation,
    )
    failure = json.loads(result.stderr)
    assert failure["error"] == "assignment_changed"
    assert {"kind": "github_write", "state": "confirmed", "operation": operation} in failure["applied"]
    assert failure["next_actions"][0]["command"] == command
    assert "--dry-run" in failure["next_actions"][0]["shell"]
    if command == "project-sync":
        assert "--event initial" in failure["next_actions"][0]["shell"]
        assert event[-1] in failure["next_actions"][0]["shell"]
        assert len(p.mutations()) == before + 1
    else:
        assert len(p.state()["fields"]) > 7
    p.run(command, *event, "--apply")
    assert json.loads(p.run(command, *event, "--dry-run").stdout)["plan"] == []


@pytest.mark.parametrize(("command", "operation"), PROJECT_WRITES)
def test_project_reconciles_confirmed_write_after_same_owner_conflict(
    project_env: ProjectEnv, command: str, operation: str
) -> None:
    p = project_env
    event = project_event(p, command)
    fake = p.tmp / "bin/gh"
    shebang, body = fake.read_text().split("\n", 1)
    fake.write_text(shebang + "\n" + PROJECT_GH_LOCK_CHECK + body)

    p.run(
        command, *event, "--apply",
        PARENT_TEST_CHANGE_REGISTRY=operation,
        PARENT_TEST_KEEP_OWNER="1",
    )
    path = Path(p.env["XDG_STATE_HOME"]) / "tennis-lab-agents/parent-sessions/registry.json"
    assert json.loads(path.read_text())["parents"]["o/r#1204"]["project_test_update"]
    writes = p.mutations()
    assert len(writes) == len({json.dumps(write, sort_keys=True) for write in writes})
    assert json.loads(p.run(command, *event, "--dry-run").stdout)["plan"] == []
    if command == "project-sync":
        assert p.item(1204)["values"]["親の受入状態"] == "未確認"
    else:
        assert len(p.state()["fields"]) == 11 and len(p.state()["views"]) == 4


@pytest.mark.parametrize("command", ["workflow-report", "record-cancellation"])
def test_workflow_mutations_release_registry_during_github_reads(
    parent_env: ParentEnv, command: str
) -> None:
    p = parent_env
    p.agreed()
    if command == "record-cancellation":
        p.child("old-plan")
        state = p.state()
        state["issues"]["10"].update(state="closed", state_reason="not_planned")
        p.save(state)
        spec = {
            "schema_version": 1,
            "reason": "対象外へ整理した。",
            "handoff": "残作業は既存issueへ移した。",
            "evidence": "親が範囲と残作業を確認した。",
        }
        args = ["record-cancellation", "--child", "10", "--spec", p.spec(spec)]
    else:
        spec = {
            "schema_version": 1,
            "state": "waiting",
            "reason": "情報待ち。",
            "resume_condition": "情報の到着後に明示再開。",
            "evidence": "不足を確認した。",
        }
        args = ["workflow-report", "--spec", p.spec(spec)]
    instrument(p)
    result, _ = traced_cli(p, *args)
    assert result.returncode == 0, result.stderr + result.stdout
    assert rows(p.env["PARENT_GET_TRACE"])
    assert not any(get["held"] for get in rows(p.env["PARENT_GET_TRACE"]))
