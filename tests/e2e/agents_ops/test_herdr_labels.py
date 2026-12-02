"""Exercise visible labels through fake Herdr/GitHub, never the host UI."""

from __future__ import annotations

import fcntl
import hashlib
import importlib
import json
import os
import subprocess
import sys
import time
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path
from typing import Any

import pytest

from tests.e2e.agents_ops.test_parent_session import ParentEnv, evidence_number
from tests.e2e.agents_ops.test_parent_session import parent_env as parent_env
from tests.support.agents_ops.hook_process import hook_command

ROOT = Path(__file__).resolve().parents[3]
OPS = ROOT / ".agents/ops"

FAKE_HERDR = r"""
import fcntl, json, os, sys
from pathlib import Path
args = sys.argv[1:]
path = Path(os.environ['LABEL_FAKE_STATE'])
original_args = args
session = 'default'
if args[:1] == ['--session']: session, args = args[1], args[2:]
if args == ['agent', 'list'] and os.environ.get('LABEL_PREPARE_ENTERED'):
    # The coordination test needs other CLI calls to progress during this gate.
    import time
    Path(os.environ['LABEL_PREPARE_ENTERED']).touch()
    deadline = time.monotonic() + 10
    while not Path(os.environ['LABEL_PREPARE_RELEASE']).exists():
        if time.monotonic() > deadline: raise SystemExit('test release timed out')
        time.sleep(.01)
# Concurrent requests share the mock's state and append to the same call log.
guard = path.with_suffix('.lock').open('a')
fcntl.flock(guard, fcntl.LOCK_EX)
state = json.loads(path.read_text())
state['calls'].append(original_args)
if args == ['agent', 'list']:
    if os.environ.get('LABEL_PREPARE_RACE') == 'process': state['pid'] = os.getppid()
    elif os.environ.get('LABEL_PREPARE_RACE'):
        state['panes']['w1:p1'].update(display_agent='#99 · 親', tokens={'tl_owner': 'new-owner'})
    if os.environ.get('LABEL_REGISTRY_RACE'):
        p = Path(os.environ['XDG_STATE_HOME'])/'tennis-lab-agents/parent-sessions/registry.json'
        data = json.loads(p.read_text()); data['parents']['o/r#42']['status'] = 'ended'; p.write_text(json.dumps(data))
command = ' '.join(args[:2])
if state.get('fail_call') == command:
    if state.get('fail_stderr'): print(state['fail_stderr'], file=sys.stderr)
    path.write_text(json.dumps(state)); sys.exit(3)
pane_id = os.environ.get('HERDR_PANE_ID', 'w1:p1')
if args[:2] == ['pane', 'get']: pane_id = args[2]
if args[:2] == ['pane', 'report-metadata']: pane_id = args[2]
if args[:2] == ['pane', 'process-info']: pane_id = args[args.index('--pane')+1]
pane = state['panes'][pane_id]
result = {'pane': pane}
if args[:2] == ['pane', 'report-metadata']:
    if state.get('reject'):
        path.write_text(json.dumps(state)); sys.exit(1)
    if not state.get('drop_write'):
        if '--display-agent' in args: pane['display_agent'] = args[args.index('--display-agent')+1]
        if '--clear-display-agent' in args: pane.pop('display_agent', None)
        tokens = pane.setdefault('tokens', {})
        for i,a in enumerate(args):
            if a == '--token':
                k,v = args[i+1].split('=',1); tokens[k] = v
            if a == '--clear-token': tokens.pop(args[i+1],None)
    result = None
elif args[:2] == ['pane', 'process-info']:
    pid = state.get('pane_pids', {}).get(pane_id, state['pid'])
    result = {'process_info':{'foreground_processes':[{'pid':pid, 'name':pane['agent']}]}}
elif args == ['agent', 'list']:
    ids = state.get('server_panes', {}).get(session, state['panes'])
    result = {'agents':[state['panes'][key] for key in ids]}
elif args == ['session','list','--json']:
    result = {'sessions':state.get('sessions', [{'name':'default','default':True,'running':True,'socket_path':'/fake/herdr.sock'}])}
elif args[:2] not in (['pane','get'], ['pane','current']):
    raise SystemExit('unexpected Herdr command')
result = state.get('responses', {}).get(command, result)
path.write_text(json.dumps(state))
if os.environ.get('LABEL_WAITING_MARKER') and args[:2] == ['pane','process-info']:
    Path(os.environ['LABEL_WAITING_MARKER']).touch()
if result is not None: print(json.dumps({'result':result}))
"""

FAKE_GH = r"""
import json,sys
if '--include' in sys.argv: print('HTTP/1.1 200 OK\n')
print(json.dumps({'number':42,'repository_url':'https://api.github.com/repos/o/r','title':'[表示設定] 親担当の表示','state':'open'}))
"""


@dataclass
class Labels:
    root: Path
    env: dict[str, str]
    state: Path
    registry: Path

    def read(self) -> dict[str, Any]:
        with self.state.with_suffix(".lock").open("a") as guard:
            fcntl.flock(guard, fcntl.LOCK_SH)
            return json.loads(self.state.read_text())  # type: ignore[no-any-return]

    def write(self, state: dict[str, Any]) -> None:
        with self.state.with_suffix(".lock").open("a") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX)
            self.state.write_text(json.dumps(state))

    def set_registry(self, parents: dict[str, Any]) -> None:
        self.registry.parent.mkdir(parents=True, exist_ok=True)
        self.registry.write_text(json.dumps({"version": 1, "parents": parents}))

    def owner(
        self, status: str = "active", identity: str = "claude:test-owner"
    ) -> dict[str, Any]:
        return {
            "session": identity,
            "status": status,
            "generation": 1,
            "tasks": {},
            "reviews": [],
            "display_summary": "表示の要約",
        }

    def save_session_summary(self, identity: str, title: str) -> None:
        state = importlib.import_module("parent.state")
        records = importlib.import_module("parent.session_records")
        store = state.Store(self.registry.parent)
        with (
            store.locked(),
            records.save_session(store, identity, "manual", title) as saved,
        ):
            for key in records.session_assignments(store, identity):
                records.project_summary(store.parents[key], saved)
            store.save()

    def run(
        self, *args: str, env: dict[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "herdr_labels", *args],
            env=env or self.env,
            cwd=self.root,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )

    def mutations(self) -> list[list[str]]:
        return [x for x in self.read()["calls"] if "report-metadata" in x]

    def hook(
        self, event: str, identity: str = "test-owner", **fields: str
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            hook_command("-m:herdr_labels.claude_hook"),
            input=json.dumps(
                {"hook_event_name": event, "session_id": identity, **fields}
            ),
            text=True,
            capture_output=True,
            env=self.env,
            timeout=20,
            check=False,
        )


@pytest.fixture
def labels(tmp_path: Path) -> Labels:
    tmp_path = tmp_path / "labels"
    tmp_path.mkdir()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, script in [("herdr", FAKE_HERDR), ("gh", FAKE_GH)]:
        path = bin_dir / name
        path.write_text(f"#!{sys.executable}\n{script}")
        path.chmod(0o755)
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("HERDR_", "CODEX_", "CLAUDE_"))
    }
    state = tmp_path / "herdr.json"
    env.update(
        PATH=str(bin_dir) + os.pathsep + env["PATH"],
        PYTHONPATH=str(OPS),
        XDG_STATE_HOME=str(tmp_path / "state"),
        CLAUDE_CODE_SESSION_ID="test-owner",
        HERDR_ENV="1",
        HERDR_PANE_ID="w1:p1",
        HERDR_SOCKET_PATH="/fake/herdr.sock",
        LABEL_FAKE_STATE=str(state),
    )
    value = Labels(
        tmp_path,
        env,
        state,
        tmp_path / "state/tennis-lab-agents/parent-sessions/registry.json",
    )
    value.write(
        {
            "calls": [],
            "pid": os.getpid(),
            "panes": {
                "w1:p1": {
                    "pane_id": "w1:p1",
                    "terminal_id": "term-a",
                    "agent": "claude",
                    "tokens": {"other": "keep"},
                },
                "w1:p2": {
                    "pane_id": "w1:p2",
                    "terminal_id": "term-b",
                    "agent": "codex",
                    "focused": True,
                },
            },
        }
    )
    value.set_registry({"o/r#42": value.owner()})
    # Model a parent whose pane was confirmed during register/initial migration.
    owners = tmp_path / "state/tennis-lab-agents/herdr-labels/owners"
    owners.mkdir(parents=True)
    (owners / (hashlib.sha256(b"claude:test-owner").hexdigest() + ".json")).write_text(
        json.dumps(
            {
                "version": 1,
                "scope": hashlib.sha256(b"/fake/herdr.sock").hexdigest(),
                "terminal_id": "term-a",
            }
        )
    )
    return value


@pytest.fixture
def named_labels(labels: Labels, monkeypatch: pytest.MonkeyPatch) -> Labels:
    monkeypatch.syspath_prepend(str(OPS))
    storage = importlib.import_module("board.storage")
    names = importlib.import_module("board.names")
    with storage.Store(storage.directory(labels.env)).transaction() as connection:
        names.ensure_name(
            connection,
            "o/r",
            42,
            "表示設定",
            now=datetime(2026, 10, 22, tzinfo=UTC),
            catalog=["Alice"],
        )
    return labels


@pytest.fixture
def resuming_labels(named_labels: Labels, monkeypatch: pytest.MonkeyPatch) -> Labels:
    """A confirmed parent resumes on a second server; no display token is needed."""
    labels = named_labels
    # Keep the real hook payload, CLI adapters and durable state, but execute
    # fake CLI scripts inline to keep these lifecycle cases below one second.
    original_run = subprocess.run

    def fake_run(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        script = {"herdr": FAKE_HERDR, "gh": FAKE_GH}.get(args[0])
        if script is None:
            return original_run(args, **kwargs)
        out, err = StringIO(), StringIO()
        code = 0
        with monkeypatch.context() as patch, redirect_stdout(out), redirect_stderr(err):
            patch.setattr(sys, "argv", args)
            patch.setattr(os, "environ", dict(kwargs.get("env", os.environ)))
            try:
                exec(compile(script, args[0], "exec"), {"__name__": "__main__"})
            except SystemExit as exc:
                code = int(exc.code or 0)
        return subprocess.CompletedProcess(args, code, out.getvalue(), err.getvalue())

    monkeypatch.setattr(subprocess, "run", fake_run)
    hook_module = importlib.import_module("herdr_labels.claude_hook")

    def hook(
        event: str, identity: str = "test-owner", **fields: str
    ) -> subprocess.CompletedProcess[str]:
        out, err = StringIO(), StringIO()
        payload = {"hook_event_name": event, "session_id": identity, **fields}
        with monkeypatch.context() as patch, redirect_stdout(out), redirect_stderr(err):
            patch.setattr(sys, "stdin", StringIO(json.dumps(payload)))
            patch.setattr(sys, "argv", ["herdr-claude-hook"])
            patch.setattr(os, "environ", labels.env)
            code = hook_module.main()
        return subprocess.CompletedProcess(
            "claude_hook", code, out.getvalue(), err.getvalue()
        )

    monkeypatch.setattr(labels, "hook", hook)
    coordination = importlib.import_module("herdr_labels.coordination")
    state = labels.read()
    state["sessions"] = [
        {"name": "default", "running": True, "socket_path": "/fake/herdr.sock"},
        {"name": "previous", "running": True, "socket_path": "/fake/old.sock"},
    ]
    state["panes"]["w1:p3"] = {
        "pane_id": "w1:p3",
        "terminal_id": "term-new",
        "agent": "claude",
        "agent_status": "idle",
        "agent_session": {"kind": "id", "agent": "claude", "value": "test-owner"},
        "tokens": {"other": "keep"},
    }
    state["panes"]["w1:p1"]["display_agent"] = "#42 · 親"
    state["server_panes"] = {
        "default": ["w1:p2", "w1:p3"],
        "previous": ["w1:p1"],
    }
    labels.write(state)
    labels.env["HERDR_PANE_ID"] = "w1:p3"
    root = labels.registry.parents[1] / "herdr-labels"
    scope = coordination.owner_token("/fake/old.sock")
    owner = coordination.owner_token("claude:test-owner")
    destination = {"version": 1, "scope": scope, "terminal_id": "term-a"}
    (root / "owners" / f"{owner}.json").write_text(json.dumps(destination))
    runtime = {
        "version": 1,
        "owner": owner,
        "state": "active",
        "processes": coordination.process_stamp(
            coordination.Herdr(labels.env, "previous"), state["panes"]["w1:p1"]
        ),
    }
    panes = root / "panes"
    panes.mkdir()
    key = coordination.owner_token(scope + ":term-a")
    (panes / f"{key}.json").write_text(json.dumps(runtime))
    return labels


def assert_start_failure(result: subprocess.CompletedProcess[str], reason: str) -> None:
    """Exit zero delivers a failure notice to Claude as well as the human."""
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data["herdr_label"]["status"] == "error"
    assert reason in data["herdr_label"]["reason"]
    specific = data["hookSpecificOutput"]
    assert specific["hookEventName"] == "SessionStart"
    for message in (specific["additionalContext"], data["systemMessage"]):
        assert reason in message
        assert "失敗" in message
        assert ".agents/skills/parent-session/references/display.md" in message


@pytest.mark.parametrize("vacancy", ["missing", "replaced", "server_stopped"])
def test_session_start_moves_only_a_vacated_confirmed_destination(
    resuming_labels: Labels, vacancy: str
) -> None:
    labels = resuming_labels
    root = labels.registry.parents[1] / "herdr-labels"
    owner_path = next((root / "owners").glob("*.json"))
    previous = owner_path.read_bytes()
    state = labels.read()
    if vacancy == "missing":
        del state["panes"]["w1:p1"]
        state["server_panes"]["previous"] = []
    elif vacancy == "replaced":
        # An old active record alone cannot keep a replaced process alive.
        runtime_path = next((root / "panes").glob("*.json"))
        runtime = json.loads(runtime_path.read_text())
        runtime["processes"][0]["start"] = "previous-process-start"
        runtime_path.write_text(json.dumps(runtime))
        state["panes"]["w1:p1"]["agent_session"] = {
            "kind": "id",
            "agent": "claude",
            "value": "replacement",
        }
    else:
        state["sessions"][1]["running"] = False
    labels.write(state)
    registry = labels.registry.read_bytes()
    result = labels.hook(
        "SessionStart", source="resume" if vacancy == "replaced" else "startup"
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["herdr_label"]["status"] == "updated", (
        result.stdout
    )
    assert owner_path.read_bytes() != previous
    owner = json.loads(owner_path.read_text())
    assert owner["scope"] == hashlib.sha256(b"/fake/herdr.sock").hexdigest()
    assert owner["terminal_id"] == "term-new"
    after = labels.read()
    assert after["panes"]["w1:p3"]["display_agent"] == "Alice · 表示の要約"
    assert after["panes"]["w1:p3"]["tokens"]["other"] == "keep"
    assert all(call[2] == "w1:p3" for call in labels.mutations())
    assert labels.registry.read_bytes() == registry
    if vacancy == "missing":
        service = importlib.import_module("board.service")
        roster = service.agents(labels.env)
        assert [
            (row["name"], row["parent"], row["state"]) for row in roster["agents"]
        ] == [("Alice", 42, "idle")]
    else:
        assert after["panes"]["w1:p1"] == state["panes"]["w1:p1"]
    old_queries = [
        call
        for call in after["calls"]
        if call[:4] == ["--session", "previous", "agent", "list"]
    ]
    assert bool(old_queries) == (vacancy != "server_stopped")


def test_session_start_preserves_a_live_owner_without_display_token(
    resuming_labels: Labels,
) -> None:
    labels = resuming_labels
    owner = next((labels.registry.parents[1] / "herdr-labels/owners").glob("*.json"))
    before = owner.read_bytes()
    panes = labels.read()["panes"]
    result = labels.hook("SessionStart", source="resume")
    assert_start_failure(result, "another live pane")
    assert owner.read_bytes() == before
    assert labels.read()["panes"] == panes
    assert not labels.mutations()


@pytest.mark.parametrize("failure", ["unavailable", "invalid"])
def test_session_start_refuses_an_unverifiable_old_destination(
    resuming_labels: Labels, failure: str
) -> None:
    labels = resuming_labels
    state = labels.read()
    if failure == "unavailable":
        state["fail_call"] = "session list"
        reason = "Herdr session list failed"
    else:
        state["responses"] = {"session list": {"sessions": [{"running": True}]}}
        reason = "invalid Herdr server"
    labels.write(state)
    owner = next((labels.registry.parents[1] / "herdr-labels/owners").glob("*.json"))
    before = owner.read_bytes()
    result = labels.hook("SessionStart", source="resume")
    assert_start_failure(result, reason)
    assert owner.read_bytes() == before
    assert labels.read()["panes"] == state["panes"]
    assert not labels.mutations()


def test_session_start_does_not_notify_when_registry_is_unverifiable(
    resuming_labels: Labels,
) -> None:
    labels = resuming_labels
    labels.registry.write_text('{"version": 999}')
    owner = next((labels.registry.parents[1] / "herdr-labels/owners").glob("*.json"))
    before = owner.read_bytes()
    panes = labels.read()["panes"]
    result = labels.hook("SessionStart", source="resume")
    assert result.returncode == 1
    assert result.stdout == ""
    assert "cannot verify active assignments" in result.stderr
    assert "registry_format" in result.stderr
    assert owner.read_bytes() == before
    assert labels.read()["panes"] == panes
    assert not labels.mutations()


@pytest.mark.parametrize("failure", ["pane current", "pane process-info", "env_file"])
def test_session_start_does_not_notify_before_native_verification(
    resuming_labels: Labels, failure: str
) -> None:
    labels = resuming_labels
    state = labels.read()
    if failure == "env_file":
        # A directory forces the env-file write to fail before sync.
        labels.env["CLAUDE_ENV_FILE"] = str(labels.root)
        reason = "could not write Claude session environment"
    else:
        state["fail_call"] = failure
        labels.write(state)
        reason = f"Herdr {failure} failed"
    owner = next((labels.registry.parents[1] / "herdr-labels/owners").glob("*.json"))
    before = owner.read_bytes()
    # Reusing an active parent's session ID is not evidence of a native caller.
    result = labels.hook("SessionStart", source="resume")
    assert result.returncode == 1
    assert result.stdout == ""
    assert reason in result.stderr
    assert str(labels.root) not in result.stderr
    assert owner.read_bytes() == before
    assert labels.read()["panes"] == state["panes"]
    assert not labels.mutations()


def test_session_start_outside_herdr_without_binding_is_not_configured(
    resuming_labels: Labels,
) -> None:
    labels = resuming_labels
    for key in list(labels.env):
        if key.startswith("HERDR_"):
            labels.env.pop(key)
    root = labels.registry.parents[1] / "herdr-labels"
    assert not list((root / "bindings").glob("*.json"))
    owner = next((root / "owners").glob("*.json"))
    before = owner.read_bytes()
    state = labels.read()
    result = labels.hook("SessionStart", source="startup")
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    data = json.loads(result.stdout)
    assert data["herdr_label"]["status"] == "not_configured"
    assert "hookSpecificOutput" not in data
    assert "systemMessage" not in data
    assert owner.read_bytes() == before
    assert labels.read() == state  # No Herdr calls or display changes.
    assert not labels.mutations()


def test_named_sync_preserves_unread_and_does_not_write_board_or_registry(
    named_labels: Labels,
) -> None:
    labels = named_labels
    state = labels.read()
    state["panes"]["w1:p1"]["tokens"].update(tl_inbox="3", tl_inbox_label="未読:3")
    labels.write(state)
    storage = importlib.import_module("board.storage")
    store = storage.Store(storage.directory(labels.env))
    with store.read() as connection:
        before = list(connection.iterdump())
    registry = labels.registry.read_bytes()
    result = labels.run("sync")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["name"] == "Alice"
    assert json.loads(result.stdout)["name_status"] == "assigned"
    pane = labels.read()["panes"]["w1:p1"]
    assert pane["display_agent"] == "Alice · 表示の要約"
    assert pane["tokens"]["tl_name"] == "Alice"
    assert pane["tokens"]["tl_inbox"] == "3"
    assert pane["tokens"]["tl_inbox_label"] == "未読:3"
    assert pane["tokens"]["other"] == "keep"
    assert labels.run("sync").returncode == 0
    assert len(labels.mutations()) == 1
    call = labels.mutations()[0]
    assert call[call.index("--source") + 1] == "tennis-parent"
    assert not any("tl_inbox" in arg for arg in call)
    with store.read() as connection:
        assert list(connection.iterdump()) == before
    assert labels.registry.read_bytes() == registry


@pytest.mark.parametrize("operator", ["human", "peer", "self"])
def test_board_rename_refreshes_only_the_confirmed_parent_display(
    named_labels: Labels, operator: str
) -> None:
    from tests.e2e.agents_ops.test_board import private_output_absent, run_board

    labels = named_labels
    assert labels.run("sync").returncode == 0
    state = labels.read()
    state["panes"]["w1:p1"]["tokens"].update(tl_inbox="3", tl_inbox_label="未読:3")
    labels.write(state)
    registry = labels.registry.read_bytes()
    env = (
        dict(labels.env)
        if operator == "self"
        else {
            key: value
            for key, value in labels.env.items()
            if not key.startswith(("HERDR_", "CLAUDE_", "CODEX_"))
        }
    )
    if operator == "peer":
        env.update(
            CODEX_SESSION_ID="peer-parent",
            CODEX_THREAD_ID="peer-parent",
            HERDR_ENV="1",
            HERDR_PANE_ID="w1:p2",
        )
    result = run_board(env, "rename", "--parent", "42", "--name", "bARRY")
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert (data["old_name"], data["new_name"]) == ("Alice", "Barry")
    assert data["display_sync"]["status"] == "updated"
    after = labels.read()["panes"]["w1:p1"]
    assert after["display_agent"] == "Barry · 表示の要約"
    assert after["tokens"] == {**state["panes"]["w1:p1"]["tokens"], "tl_name": "Barry"}
    assert labels.read()["panes"]["w1:p2"] == state["panes"]["w1:p2"]
    assert labels.registry.read_bytes() == registry
    private_output_absent(result.stdout + result.stderr, labels.env)
    mutations = len(labels.mutations())
    repeated = run_board(env, "rename", "--parent", "42", "--name", "Barry")
    assert repeated.returncode == 0, repeated.stderr
    assert json.loads(repeated.stdout)["status"] == "unchanged"
    assert json.loads(repeated.stdout)["display_sync"]["status"] == "unchanged"
    assert len(labels.mutations()) == mutations


@pytest.mark.parametrize(
    "condition",
    [
        "reject",
        "drop_write",
        "owner_changed",
        "native_changed",
        "missing_summary",
        "legacy_title",
        "stale_summary",
        "legacy_issue",
        "other_issue",
        "missing_owner",
    ],
)
def test_board_rename_reports_projection_failure_without_undoing_the_rename(
    named_labels: Labels, condition: str
) -> None:
    from tests.e2e.agents_ops.test_board import private_output_absent, run_board

    labels = named_labels
    assert labels.run("sync").returncode == 0
    state = labels.read()
    if condition in {"reject", "drop_write"}:
        state[condition] = True
    elif condition == "owner_changed":
        state["panes"]["w1:p1"]["tokens"]["tl_owner"] = "different-owner"
    elif condition == "native_changed":
        state["panes"]["w1:p1"]["agent_session"] = {
            "kind": "id",
            "agent": "claude",
            "value": "different-conversation",
        }
    elif condition == "missing_summary":
        # Renaming must not invent the label text it no longer finds.
        state["panes"]["w1:p1"]["tokens"].pop("tl_topic")
    elif condition == "legacy_title":
        # A parent running since the title-based label keeps its old tl_topic
        # but has never registered a summary; the old title must not survive.
        state["panes"]["w1:p1"]["tokens"]["tl_topic"] = "旧Issueタイトル"
        owner = labels.owner()
        del owner["display_summary"]
        labels.set_registry({"o/r#42": owner})
    elif condition == "stale_summary":
        # The record changed after the last sync; renaming must not keep the
        # superseded token as if it were the current summary.
        labels.set_registry(
            {"o/r#42": {**labels.owner(), "display_summary": "新しい要約"}}
        )
    elif condition == "legacy_issue":
        # A label synchronized before tl_issue existed has no number to keep.
        state["panes"]["w1:p1"]["tokens"].pop("tl_issue")
    elif condition == "other_issue":
        state["panes"]["w1:p1"]["tokens"]["tl_issue"] = "#99"
    else:
        for path in (labels.registry.parent.parent / "herdr-labels/owners").glob(
            "*.json"
        ):
            path.unlink()
    labels.write(state)
    env = {
        key: value
        for key, value in labels.env.items()
        if not key.startswith(("HERDR_", "CLAUDE_", "CODEX_"))
    }
    result = run_board(env, "rename", "--parent", "42")
    assert result.returncode == (0 if condition == "missing_owner" else 1), (
        result.stderr
    )
    data = json.loads(result.stdout)
    assert (data["old_name"], data["new_name"]) == ("Alice", "Barry")
    assert data["display_sync"]["status"] == (
        "not_configured" if condition == "missing_owner" else "error"
    )
    storage = importlib.import_module("board.storage")
    with storage.Store(storage.directory(labels.env)).read() as connection:
        assert (
            connection.execute("SELECT name FROM name_assignments").fetchone()[0]
            == "Barry"
        )
        assert connection.execute(
            "SELECT old_name,new_name FROM name_renames"
        ).fetchall() == [("Alice", "Barry")]
    assert labels.read()["panes"] == state["panes"]
    private_output_absent(result.stdout + result.stderr, labels.env)
    if condition in {"reject", "drop_write"}:
        repaired = labels.read()
        repaired.pop(condition)
        labels.write(repaired)
        retry = run_board(env, "rename", "--parent", "42", "--name", data["new_name"])
        assert retry.returncode == 0, retry.stderr
        assert json.loads(retry.stdout)["display_sync"]["status"] == "updated"
        with storage.Store(storage.directory(labels.env)).read() as connection:
            assert (
                connection.execute("SELECT COUNT(*) FROM name_renames").fetchone()[0]
                == 1
            )
    if condition in {"legacy_issue", "other_issue"}:
        # The ordinary parent sync repairs the number from the registry key.
        assert labels.run("sync").returncode == 0
        repaired = labels.read()["panes"]["w1:p1"]
        assert repaired["display_agent"] == "Barry · 表示の要約"
        assert repaired["tokens"]["tl_issue"] == "#42"


@pytest.mark.parametrize("condition", ["missing", "other_parent", "retired"])
def test_unassigned_names_keep_number_display_without_guessing(
    named_labels: Labels,
    condition: str,
) -> None:
    labels = named_labels
    storage = importlib.import_module("board.storage")
    store = storage.Store(storage.directory(labels.env))
    if condition == "missing":
        store.path.unlink()
    else:
        with store.transaction() as connection:
            if condition == "other_parent":
                connection.execute("UPDATE name_assignments SET parent=99")
            else:
                connection.execute("UPDATE name_assignments SET retired_at=assigned_at")
    state = labels.read()
    state["panes"]["w1:p1"]["tokens"]["tl_name"] = "Invented"
    labels.write(state)
    result = labels.run("sync")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["name_status"] == "unassigned"
    assert json.loads(result.stdout)["name"] is None
    pane = labels.read()["panes"]["w1:p1"]
    assert pane["display_agent"] == "表示の要約"
    assert "tl_name" not in pane["tokens"]
    if condition == "missing":
        assert not store.path.exists()


@pytest.mark.parametrize("condition", ["corrupt", "future_schema", "invalid_name"])
def test_name_lookup_errors_do_not_become_unassigned(
    named_labels: Labels,
    condition: str,
) -> None:
    labels = named_labels
    storage = importlib.import_module("board.storage")
    store = storage.Store(storage.directory(labels.env))
    if condition == "corrupt":
        store.path.write_bytes(b"corrupt database")
    else:
        with store.transaction() as connection:
            if condition == "future_schema":
                connection.execute("PRAGMA user_version=999")
            else:
                connection.execute("UPDATE name_assignments SET name='UnknownName'")
    assert labels.run("sync").returncode == 2
    assert labels.mutations() == []


@pytest.mark.parametrize("event", ["clear", "end", "replace", "resume", "compact"])
def test_hooks_integrate_name_and_unread_lifecycle(
    named_labels: Labels, event: str
) -> None:
    labels = named_labels
    assert labels.run("sync").returncode == 0
    state = labels.read()
    state["panes"]["w1:p1"]["tokens"].update(tl_inbox="2", tl_inbox_label="未読:2")
    labels.write(state)
    registry = labels.registry.read_bytes()
    result = labels.hook(
        "SessionEnd" if event == "end" else "SessionStart",
        "new-conversation" if event == "replace" else "test-owner",
        **(
            {}
            if event == "end"
            else {"source": "startup" if event == "replace" else event}
        ),
    )
    assert result.returncode == 0, result.stderr
    pane = labels.read()["panes"]["w1:p1"]
    if event in {"resume", "compact"}:
        assert pane["display_agent"] == "Alice · 表示の要約"
        assert pane["tokens"]["tl_name"] == "Alice"
        if event == "resume":
            assert pane["tokens"]["tl_inbox"] == "0"
            assert "tl_inbox_label" not in pane["tokens"]
        else:
            assert pane["tokens"]["tl_inbox_label"] == "未読:2"
    else:
        assert "display_agent" not in pane
        assert pane["tokens"] == {"other": "keep"}
        call = next(c for c in labels.mutations() if "tl_inbox" in c)
        assert call[call.index("--source") + 1] == "tennis-board"
        assert "--display-agent" not in call and "--clear-display-agent" not in call
    assert labels.registry.read_bytes() == registry
    assert labels.read()["panes"]["w1:p2"] == state["panes"]["w1:p2"]


def test_clear_board_badge_preserves_unmanaged_display(labels: Labels) -> None:
    state = labels.read()
    state["panes"]["w1:p1"].update(display_agent="custom display")
    state["panes"]["w1:p1"]["tokens"].update(tl_inbox="0")
    labels.write(state)
    result = labels.run("clear")
    assert result.returncode == 0, result.stderr
    pane = labels.read()["panes"]["w1:p1"]
    assert pane["display_agent"] == "custom display"
    assert pane["tokens"] == {"other": "keep"}


@pytest.mark.parametrize("engine", ["claude", "codex"])
def test_parent_cli_name_and_unread_follow_handoff_and_ended(
    parent_env: ParentEnv,
    labels: Labels,
    engine: str,
) -> None:
    p = parent_env
    target = Path(p.env["PATH"].split(os.pathsep)[0]) / "herdr"
    target.write_text(f"#!{sys.executable}\n{FAKE_HERDR}")
    target.chmod(0o755)
    state = labels.read()
    for pane in state["panes"].values():
        pane["agent"] = engine
    labels.write(state)
    extra = {
        "HERDR_ENV": "1",
        "HERDR_PANE_ID": "w1:p1",
        "LABEL_FAKE_STATE": str(labels.state),
        "CLAUDE_CODE_SESSION_ID": "old-parent" if engine == "claude" else "",
        "CODEX_SESSION_ID": "old-parent" if engine == "codex" else "",
        "CODEX_THREAD_ID": "old-parent" if engine == "codex" else "",
    }
    data = json.loads(p.cli("register", "--summary", "親の要約", extra=extra).stdout)
    name = data["board_sync"]["name"]
    assert data["display_sync"]["name"] == name
    assert data["display_summary"] == "親の要約"
    assert labels.read()["panes"]["w1:p1"]["display_agent"] == f"{name} · 親の要約"
    p.cli("register", parent="2", extra={"CLAUDE_CODE_SESSION_ID": "peer-parent"})
    messages = importlib.import_module("board.messages")
    delivery = importlib.import_module("board.delivery")
    fake = delivery.FakeNotifier()
    post = messages.post(
        {
            **p.env,
            "CLAUDE_CODE_SESSION_ID": "peer-parent",
            "LABEL_FAKE_STATE": str(labels.state),
        },
        to=[name],
        kind="question",
        subject="依存の確認",
        body="確認をお願いします。",
        notifiers={engine: fake},
    )["post"]
    assert labels.read()["panes"]["w1:p1"]["tokens"]["tl_inbox_label"] == "未読:1"
    p.cli("sync", extra=extra)
    assert labels.read()["panes"]["w1:p1"]["tokens"]["tl_inbox_label"] == "未読:1"
    p.cli("handoff", "--note-file", p.note(), extra=extra)
    assert labels.read()["panes"]["w1:p1"]["tokens"] == {"other": "keep"}
    new_extra = {
        **extra,
        "HERDR_PANE_ID": "w1:p2",
        "CLAUDE_CODE_SESSION_ID": "new-parent" if engine == "claude" else "",
        "CODEX_SESSION_ID": "new-parent" if engine == "codex" else "",
        "CODEX_THREAD_ID": "new-parent" if engine == "codex" else "",
    }
    accepted = json.loads(
        p.cli(
            "handoff",
            "--accept",
            "--note-file",
            p.note(),
            "--summary",
            "受領者の要約",
            extra=new_extra,
        ).stdout
    )
    assert accepted["board_sync"]["name"] == name
    pane = labels.read()["panes"]["w1:p2"]
    assert pane["display_agent"] == f"{name} · 受領者の要約"
    assert pane["tokens"]["tl_topic"] == "受領者の要約"
    assert pane["tokens"]["tl_name"] == name
    assert pane["tokens"]["tl_inbox_label"] == "未読:1"
    inbox = messages.inbox({**p.env, **new_extra}, unread=True)["posts"]
    assert [row["id"] for row in inbox] == [post["id"]]
    ended = json.loads(
        p.cli("release", "--ended", "--note-file", p.note(), extra=new_extra).stdout
    )
    assert ended["board_sync"]["status"] == "retired"
    pane = labels.read()["panes"]["w1:p2"]
    assert "display_agent" not in pane and pane["tokens"] == {}


@pytest.mark.parametrize(
    "operation", ["release", "handoff", "recover", "release-display-failure"]
)
def test_parent_display_retains_other_assignment_and_inbox(
    parent_env: ParentEnv,
    labels: Labels,
    parent_display: dict[str, str],
    parent_store: Any,
    operation: str,
) -> None:
    p, store = parent_env, parent_store
    owner = "claude:private-session-a-unique"
    fake = labels.read()
    fake["panes"]["w1:p2"]["agent"] = "claude"
    labels.write(fake)
    peer = {"CLAUDE_CODE_SESSION_ID": "private-board-peer"}
    p.cli("register", parent="2", extra=peer)
    assigned = json.loads(p.cli("register", extra=parent_display).stdout)
    name = assigned["board_sync"]["name"]
    storage = importlib.import_module("board.storage")
    board = storage.Store(storage.directory(p.env))
    access = importlib.import_module("board.access")
    board.migrate_sessions(access.registry(p.env))
    with board.transaction() as connection:
        connection.execute(
            "INSERT INTO parent_identifiers VALUES (?, ?, ?)", ("o/r", 22, "残る担当")
        )
    records = importlib.import_module("parent.session_records")
    state = importlib.import_module("parent.state")
    with store.locked():
        second = {**labels.owner(identity=owner), "generation": 4}
        state.confirm_owner_mode(second, "manual")
        records.project_summary(second, records.read_session(store, owner))
        store.parents["o/r#22"] = second
        store.save()
        store.migrate()
    p.cli("summary", "--text", "二つの担当", parent=None, extra=parent_display)
    messages = importlib.import_module("board.messages")
    posted = messages.post(
        {**p.env, **peer, "LABEL_FAKE_STATE": str(labels.state)},
        to=[name],
        kind="info",
        subject="確認",
        body="未読を保持。",
    )
    assert any(
        item["name"] == name and item["status"] == "updated"
        for item in posted["inbox_display"]
    )
    env = {**p.env, **parent_display}
    matched = labels.run("sync", "--parent", "22", env=env)
    assert matched.returncode == 0, matched.stderr
    assert labels.run("sync", "--parent", "99", env=env).returncode == 2
    old_tokens = labels.read()["panes"]["w1:p1"]["tokens"]
    assert old_tokens["tl_parent"] == "o/r#1 o/r#22"
    assert old_tokens["tl_issue"] == "#1 #22"
    assert old_tokens["tl_name"] == name
    assert old_tokens["tl_topic"] == "二つの担当"
    assert old_tokens["tl_inbox_label"] == "未読:1"

    note = p.note("親担当を引き継ぐ。")
    if operation == "release-display-failure":
        runtime = labels.read()
        runtime["reject"] = True
        labels.write(runtime)
        failed = p.cli("release", "--note-file", note, extra=parent_display, ok=None)
        assert failed.returncode == 1, failed.stderr
        applied = json.loads(failed.stdout)
        assert applied["parent_action_applied"] is True
        assert applied["display_sync"]["status"] == "error"
        assert "tl parent display sync" in applied["display_sync"]["repair"]
        with store.snapshot():
            assert store.parents["o/r#1"]["status"] == "released"
            assert store.parents["o/r#22"]["status"] == "active"
        runtime = labels.read()
        assert runtime["panes"]["w1:p1"]["tokens"] == old_tokens
        del runtime["reject"]
        labels.write(runtime)
        repaired = labels.run("sync", "--parent", "22", env=env)
        assert repaired.returncode == 0, repaired.stderr
    elif operation in {"release", "handoff"}:
        p.cli(operation, "--note-file", note, extra=parent_display)
        assert labels.read()["panes"]["w1:p1"]["tokens"]["tl_issue"] == "#22"
    if operation in {"handoff", "recover"}:
        receiver = {
            **parent_display,
            "HERDR_PANE_ID": "w1:p2",
            "CLAUDE_CODE_SESSION_ID": "private-next-owner",
        }
        options = ("--recover",) if operation == "recover" else ()
        for _ in range(2):  # A retry must retain the original predecessor.
            accepted = p.cli(
                "handoff",
                "--accept",
                *options,
                "--note-file",
                note,
                "--summary",
                "受領側の要約",
                extra=receiver,
            )
            data = json.loads(accepted.stdout)
            assert data["previous_display_sync"]["parent"] == 22
            assert (
                owner not in accepted.stdout
                and "private-next-owner" not in accepted.stdout
            )
        new = labels.read()["panes"]["w1:p2"]
        assert new["tokens"]["tl_issue"] == "#1"
        assert new["tokens"]["tl_topic"] == "受領側の要約"
        assert new["tokens"]["tl_name"] != name
        assert "tl_inbox_label" not in new["tokens"]

    old = labels.read()["panes"]["w1:p1"]
    assert old["display_agent"] == f"{name} · 二つの担当"
    assert old["tokens"] == {**old_tokens, "tl_parent": "o/r#22", "tl_issue": "#22"}
    with store.snapshot():
        assert store.parents["o/r#22"]["status"] == "active"


def test_multiple_assignments_require_a_verified_session_summary(
    labels: Labels, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(OPS))
    state = importlib.import_module("parent.state")
    rows = {"o/r#42": labels.owner(), "o/r#43": labels.owner()}
    for row in rows.values():
        state.confirm_owner_mode(row, "manual")
    labels.set_registry(rows)
    missing = labels.run("sync")
    assert missing.returncode == 2
    assert "session_summary_missing" in missing.stderr
    labels.save_session_summary("claude:test-owner", "全担当の要約")
    stored = json.loads(labels.registry.read_text())["parents"]
    stored["o/r#43"]["display_summary"] = "衝突した旧要約"
    labels.set_registry(stored)
    conflict = labels.run("sync")
    assert conflict.returncode == 2
    assert "session_summaries_disagree" in conflict.stderr
    assert not labels.mutations()


@pytest.mark.parametrize(
    "private", ["test-owner", "/private/badge", "board-session-" + "a" * 64]
)
def test_display_rejects_private_summary_without_projecting_or_printing_it(
    labels: Labels, private: str
) -> None:
    labels.set_registry({"o/r#42": {**labels.owner(), "display_summary": private}})
    refused = labels.run("sync")
    assert refused.returncode == 2
    assert private not in refused.stdout + refused.stderr
    assert not labels.mutations()


@pytest.mark.parametrize(
    ("agent", "ending"),
    [("claude", "clear"), ("claude", "SessionEnd"), ("codex", "clear")],
)
def test_issue_number_cell_follows_the_parent_lifecycle(
    labels: Labels, agent: str, ending: str
) -> None:
    env = labels.env
    if agent == "codex":
        env = {k: v for k, v in labels.env.items() if not k.startswith("CLAUDE_")}
        env.update(CODEX_SESSION_ID="test-owner", CODEX_THREAD_ID="test-owner")
        state = labels.read()
        state["panes"]["w1:p1"]["agent"] = "codex"
        labels.write(state)
        labels.set_registry({"o/r#42": labels.owner(identity="codex:test-owner")})
        bound = labels.run(
            "bind",
            "--herdr-session",
            "default",
            "--pane",
            "w1:p1",
            "--terminal",
            "term-a",
            env=env,
        )
        assert bound.returncode == 0, bound.stderr
    result = labels.run("sync", env=env)
    assert result.returncode == 0, result.stderr
    pane = labels.read()["panes"]["w1:p1"]
    # The sidebar row ["$tl_engine", "$tl_issue"] renders "<engine> · #42";
    # tl_parent keeps the full registry key and the summary stays in the name.
    assert pane["tokens"]["tl_engine"] == agent
    assert pane["tokens"]["tl_issue"] == "#42"
    assert pane["tokens"]["tl_parent"] == "o/r#42"
    assert pane["display_agent"] == "表示の要約"
    if ending == "SessionEnd":
        result = labels.hook("SessionEnd")
    else:
        result = labels.run("clear", env=env)
    assert result.returncode == 0, result.stderr
    pane = labels.read()["panes"]["w1:p1"]
    assert "display_agent" not in pane
    assert pane["tokens"] == {"other": "keep"}


def test_sync_uses_caller_not_focus_and_is_idempotent(labels: Labels) -> None:
    result = labels.run("sync")
    assert result.returncode == 0, result.stderr
    state = labels.read()
    pane = state["panes"]["w1:p1"]
    assert pane["display_agent"] == "表示の要約"
    assert pane["tokens"]["tl_topic"] == "表示の要約"
    assert pane["tokens"]["tl_engine"] == "claude"
    assert pane["tokens"]["other"] == "keep"
    assert "display_agent" not in state["panes"]["w1:p2"]
    assert "test-owner" not in result.stdout
    assert labels.run("sync").returncode == 0
    assert len(labels.mutations()) == 1


def test_missing_summary_fails_without_guessing_a_label(labels: Labels) -> None:
    owner = labels.owner()
    del owner["display_summary"]
    labels.set_registry({"o/r#42": owner})
    result = labels.run("sync")
    assert result.returncode == 2
    assert "no sidebar summary" in result.stderr
    assert "summary --text" in result.stderr
    assert not labels.mutations()


def test_migrated_missing_summary_displays_name_issue_and_unread(
    named_labels: Labels, monkeypatch: pytest.MonkeyPatch
) -> None:
    labels = named_labels
    owner = labels.owner()
    del owner["display_summary"]
    labels.set_registry({"o/r#42": owner})
    monkeypatch.setenv("XDG_STATE_HOME", labels.env["XDG_STATE_HOME"])
    messages = importlib.import_module("board.messages")
    messages.post(
        labels.env,
        to=["Alice"],
        kind="info",
        subject="確認",
        body="未読の投稿。",
        human=True,
    )
    storage = importlib.import_module("board.storage")
    state = importlib.import_module("parent.state")
    update = importlib.import_module("runtime.state_contract")
    registry = state.Store(labels.registry.parent)
    with registry.ownership(), registry.locked():
        report = update._migrate_sessions(
            registry, storage.Store(storage.directory(labels.env))
        )
    assert report["missing_legacy"] == report["unread"] == 1

    result = labels.run("sync")
    assert result.returncode == 0, result.stderr
    status = json.loads(result.stdout)
    assert status["summary"] is None and status["summary_reason"] == "missing_legacy"
    pane = labels.read()["panes"]["w1:p1"]
    assert pane["display_agent"] == "Alice"
    assert pane["tokens"]["tl_name"] == "Alice"
    assert pane["tokens"]["tl_issue"] == "#42"
    assert pane["tokens"]["tl_inbox_label"] == "未読:1"
    assert "tl_topic" not in pane["tokens"]


def test_migration_preserves_newer_legacy_summary_in_session_record(
    named_labels: Labels, monkeypatch: pytest.MonkeyPatch
) -> None:
    labels = named_labels
    monkeypatch.setenv("XDG_STATE_HOME", labels.env["XDG_STATE_HOME"])
    identity = "claude:test-owner"
    labels.save_session_summary(identity, "従来の要約")
    storage = importlib.import_module("board.storage")
    state = importlib.import_module("parent.state")
    records = importlib.import_module("parent.session_records")
    update = importlib.import_module("runtime.state_contract")
    registry = state.Store(labels.registry.parent)
    with registry.ownership(), registry.locked():
        row = registry.parents["o/r#42"]
        row["display_summary"] = "新しい要約"
        registry.save()
        legacy_row = row.copy()
        assert records.summary_for(registry, row).text == "新しい要約"
        report = update._migrate_sessions(
            registry, storage.Store(storage.directory(labels.env))
        )
        assert report["session_records_created"] == 0
        assert report["session_records_updated"] == 1
        assert records.read_session(registry, identity).display_summary == "新しい要約"
        assert registry.read_data()["parents"]["o/r#42"] == legacy_row


@pytest.mark.parametrize(
    ("summary", "accepted"),
    [
        ("一二三四五六七八九十一二", True),  # 24 columns
        ("一二三四五六七八九十一二三", False),  # 26 columns
        ("a" * 24, True),
        ("a" * 25, False),
        ("", False),
        (" 前後に空白", False),
        ("改行\nを含む", False),
    ],
)
def test_summary_width_is_validated_not_truncated(
    labels: Labels, summary: str, accepted: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(OPS))
    service = importlib.import_module("herdr_labels.service")
    if accepted:
        assert service.validate_summary(summary) == summary
    else:
        with pytest.raises(ValueError):
            service.validate_summary(summary)
    labels.set_registry({"o/r#42": {**labels.owner(), "display_summary": summary}})
    result = labels.run("sync")
    assert result.returncode == (0 if accepted else 2), result.stderr
    pane = labels.read()["panes"]["w1:p1"]
    if accepted:
        assert pane["display_agent"] == summary
        assert pane["tokens"]["tl_topic"] == summary
    else:
        assert not labels.mutations()


def _write_v2_registry(
    labels: Labels, record: dict[str, Any], index: dict[str, Any]
) -> None:
    digest = importlib.import_module("parent.policy").digest
    parents = labels.registry.parent / "parents"
    parents.mkdir(parents=True, exist_ok=True)
    (parents / f"{digest('o/r#42')}.json").write_text(json.dumps(record))
    labels.registry.write_text(json.dumps({"version": 2, "parents": {"o/r#42": index}}))


def test_summary_is_read_from_the_matching_v2_parent_record(
    labels: Labels, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(OPS))
    record = {**labels.owner(), "display_summary": "分割記録の要約"}
    index = {key: record[key] for key in ("session", "status", "generation")}
    _write_v2_registry(labels, record, index)
    result = labels.run("sync")
    assert result.returncode == 0, result.stderr
    assert labels.read()["panes"]["w1:p1"]["display_agent"] == "分割記録の要約"

    # A record from another generation is not this owner's summary.
    _write_v2_registry(labels, {**record, "generation": 2}, index)
    result = labels.run("sync")
    assert result.returncode == 2
    assert "registry_mismatch" in result.stderr


@pytest.fixture
def parent_store(parent_env: ParentEnv) -> Any:
    state = importlib.import_module("parent.state")
    return state.Store(
        Path(parent_env.env["XDG_STATE_HOME"]) / "tennis-lab-agents/parent-sessions"
    )


@pytest.fixture
def parent_display(parent_env: ParentEnv, labels: Labels) -> dict[str, str]:
    target = Path(parent_env.env["PATH"].split(os.pathsep)[0]) / "herdr"
    target.write_text(f"#!{sys.executable}\n{FAKE_HERDR}")
    target.chmod(0o755)
    return {
        "HERDR_ENV": "1",
        "HERDR_PANE_ID": "w1:p1",
        "LABEL_FAKE_STATE": str(labels.state),
    }


@pytest.mark.parametrize("configured", [False, True])
def test_new_parent_requires_summary_without_creating_a_registry(
    parent_env: ParentEnv,
    labels: Labels,
    parent_display: dict[str, str],
    configured: bool,
) -> None:
    p = parent_env
    registry = (
        Path(p.env["XDG_STATE_HOME"])
        / "tennis-lab-agents/parent-sessions/registry.json"
    )
    github, display = p.state(), labels.read()
    rejected = p.cli(
        "register", summary=None, ok=None, extra=parent_display if configured else None
    )
    assert rejected.returncode == 2, rejected.stdout + rejected.stderr
    assert "--summary" in rejected.stderr
    assert not rejected.stdout
    assert not registry.exists()
    assert p.state() == github
    assert labels.read() == display


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("transition", ["register", "accept", "recover", "retry"])
def test_parent_assignment_requires_summary_before_writes(
    parent_env: ParentEnv,
    labels: Labels,
    parent_display: dict[str, str],
    parent_store: Any,
    version: int,
    transition: str,
) -> None:
    p = parent_env
    store = parent_store
    note = p.note("引継ぎの内容を確認した。")
    command = (
        ("register",)
        if transition == "register"
        else ("handoff", "--accept", "--note-file", note)
    )
    if transition == "recover":
        command = (*command, "--recover")
    row: dict[str, Any] = {
        "session": "claude:private-session-a-unique"
        if transition == "register"
        else "claude:old-parent",
        "status": "released" if transition == "register" else "handoff_pending",
        "generation": 3,
        "tasks": {},
        "reviews": [],
    }
    if transition in {"recover", "retry"}:
        row["status"] = "active"
    if transition == "retry":
        row.update(
            session="claude:private-session-a-unique",
            handoff_note_sha256=importlib.import_module("parent.policy").digest(
                Path(note).read_text()
            ),
        )
    with store.locked():
        store.parents["o/r#1"] = row
        store.save()
        if version == 2:
            store.migrate()

    def snapshot() -> dict[Path, bytes]:
        paths = [
            *store.directory.glob("*.json"),
            *(store.directory / "parents").glob("*.json"),
        ]
        return {path: path.read_bytes() for path in paths}

    saved, github, display = snapshot(), p.state(), labels.read()
    before_calls = len(p.calls())
    for suffix in [(), ("--summary", "改行\nを含む")]:
        rejected = p.cli(*command, *suffix, summary=None, ok=None, extra=parent_display)
        assert rejected.returncode == 2, rejected.stdout + rejected.stderr
        assert ("--summary" if not suffix else "control characters") in rejected.stderr
        assert not rejected.stdout
        assert snapshot() == saved
        assert p.state() == github
        assert labels.read() == display
    assert not any(
        method in call
        for call in p.calls()[before_calls:]
        for method in ("POST", "PATCH")
    )

    accepted = p.cli(*command, "--summary", "担当と表示の確認", extra=parent_display)
    response = json.loads(accepted.stdout)
    assert response["parent_action_applied"] is True
    assert response["display_sync"]["status"] == "updated"
    with store.locked():
        assert store.version == version
        assert store.parents["o/r#1"]["status"] == "active"
        assert store.parents["o/r#1"]["session"] == "claude:private-session-a-unique"
        assert store.parents["o/r#1"]["display_summary"] == "担当と表示の確認"
    assert labels.read()["panes"]["w1:p1"]["display_agent"].endswith(
        " · 担当と表示の確認"
    )


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("transition", ["register", "accept"])
def test_parent_assignment_reuses_saved_summary(
    parent_env: ParentEnv,
    labels: Labels,
    parent_display: dict[str, str],
    parent_store: Any,
    version: int,
    transition: str,
) -> None:
    p, store = parent_env, parent_store
    receiver = "claude:private-session-a-unique"
    with store.locked():
        store.parents["o/r#1"] = {
            "session": receiver if transition == "register" else "claude:old-parent",
            "status": "released" if transition == "register" else "handoff_pending",
            "generation": 3,
            "tasks": {},
            "reviews": [],
            "display_summary": "保存済みの要約"
            if transition == "register"
            else "前任の要約",
        }
        if transition == "accept":
            key = hashlib.sha256(json.dumps(receiver).encode()).hexdigest()
            store.write_json(
                store.directory / "sessions" / f"{key}.json",
                {
                    "version": 1,
                    "mode": "manual",
                    "display_summary": "保存済みの要約",
                    "updated_at": "2026-11-30T04:05:06Z",
                },
            )
        store.save()
        if version == 2:
            store.migrate()
    command = (
        ("register",)
        if transition == "register"
        else ("handoff", "--accept", "--note-file", p.note())
    )
    result = p.cli(*command, summary=None, extra=parent_display)
    assert json.loads(result.stdout)["display_sync"]["status"] == "updated"
    row = store.read_data()["parents"]["o/r#1"]
    assert row["status"] == "active"
    assert row["session"] == "claude:private-session-a-unique"
    assert row["display_summary"] == "保存済みの要約"
    assert labels.read()["panes"]["w1:p1"]["display_agent"].endswith(
        " · 保存済みの要約"
    )


def test_handoff_summary_requires_accept_before_writes(
    parent_env: ParentEnv, parent_store: Any
) -> None:
    p, store = parent_env, parent_store
    p.cli("register")
    registry, github = store.path.read_bytes(), p.state()
    result = p.cli(
        "handoff", "--summary", "引継ぎ後の要約", "--note-file", p.note(), ok=None
    )
    assert result.returncode == 2
    assert "--accept" in result.stderr
    assert store.path.read_bytes() == registry
    assert p.state() == github


def test_parent_summary_command_updates_status_and_display(
    parent_env: ParentEnv, labels: Labels, parent_display: dict[str, str]
) -> None:
    extra = parent_display
    parent_env.cli("register", "--summary", "最初の要約", extra=extra)

    too_long = parent_env.cli(
        "summary", "--text", "一二三四五六七八九十一二三", ok=None, extra=extra
    )
    assert too_long.returncode == 2
    assert "display columns" in too_long.stderr
    status = json.loads(parent_env.cli("status").stdout)
    assert status["display_summary"] == "最初の要約"

    updated = json.loads(
        parent_env.cli("summary", "--text", "要約の表示", extra=extra).stdout
    )
    assert updated["display_summary"] == "要約の表示"
    assert updated["display_sync"]["status"] == "updated"
    assert labels.read()["panes"]["w1:p1"]["display_agent"].endswith(" · 要約の表示")
    assert (
        json.loads(parent_env.cli("status").stdout)["display_summary"] == "要約の表示"
    )

    rejected = parent_env.cli(
        "register", "--summary", "改行\nを含む", ok=None, extra=extra
    )
    assert rejected.returncode == 2
    assert (
        json.loads(parent_env.cli("status").stdout)["display_summary"] == "要約の表示"
    )


@pytest.mark.parametrize("entry", ["summary", "scoped-summary", "register", "accept"])
def test_cli_rejects_private_summary_before_writing(
    parent_env: ParentEnv, parent_store: Any, entry: str
) -> None:
    p, store = parent_env, parent_store
    private = "/private/summary"
    command: tuple[str, ...]
    if entry == "accept":
        row = {
            "session": "claude:old-owner",
            "generation": 1,
            "status": "handoff_pending",
            "tasks": {},
            "reviews": [],
        }
        with store.locked():
            store.parents["o/r#1"] = row
            store.save()
            store.migrate()
        command = ("handoff", "--accept", "--note-file", p.note(), "--summary", private)
    elif entry == "register":
        command = ("register", "--summary", private)
    else:
        p.cli("register")
        command = ("summary", "--text", private)

    def snapshot() -> dict[Path, bytes]:
        paths = [
            *store.directory.glob("*.json"),
            *(store.directory / "parents").glob("*.json"),
            *(store.directory / "sessions").glob("*.json"),
        ]
        return {path: path.read_bytes() for path in paths}

    saved, github = snapshot(), p.state()
    rejected = p.cli(*command, parent=None if entry == "summary" else "1", ok=None)
    assert rejected.returncode == 2, rejected.stdout + rejected.stderr
    assert "private" in rejected.stderr
    assert private not in rejected.stdout + rejected.stderr
    assert snapshot() == saved
    assert all(
        private not in path.read_text() for path in store.directory.rglob("*.json")
    )
    assert p.state() == github


@pytest.mark.parametrize("legacy_source", ["parent", "session"])
def test_parent_status_omits_private_legacy_summary(
    parent_env: ParentEnv, parent_store: Any, legacy_source: str
) -> None:
    p, store = parent_env, parent_store
    p.cli("register")
    private = "/private/summary"
    (session_file,) = (store.directory / "sessions").glob("*.json")
    with store.locked():
        row = store.parents["o/r#1"]
        row["display_summary"] = private
        if legacy_source == "parent":
            session_file.unlink()
            row.pop("display_summary_projection")
        else:
            saved = json.loads(session_file.read_text())
            saved["display_summary"] = private
            store.write_json(session_file, saved)
        store.save()
        store.migrate()

    result = p.cli("status")
    assert private not in result.stdout + result.stderr
    assert json.loads(result.stdout)["display_summary"] is None
    assert json.loads(result.stdout)["display_summary_reason"]
    assert store.read_record("o/r#1")["display_summary"] == private
    updated = p.cli("summary", "--text", "公開用の要約", parent=None)
    assert json.loads(updated.stdout)["display_summary"] == "公開用の要約"


@pytest.mark.parametrize("status", ["ended", "released", "handoff_pending"])
def test_ended_or_handoff_clears_only_owned_metadata(
    labels: Labels, status: str
) -> None:
    assert labels.run("sync").returncode == 0
    labels.set_registry({"o/r#42": labels.owner(status)})
    result = labels.run("sync")
    assert result.returncode == 0, result.stderr
    pane = labels.read()["panes"]["w1:p1"]
    assert "display_agent" not in pane
    assert pane["tokens"] == {"other": "keep"}
    assert labels.run("clear").returncode == 0
    assert len(labels.mutations()) == 2


def test_wrong_parent_or_ambiguous_owner_never_updates(labels: Labels) -> None:
    assert labels.run("sync", "--parent", "99").returncode == 2
    labels.set_registry({"o/r#42": labels.owner(), "o/r#43": labels.owner()})
    assert labels.run("sync").returncode == 2
    assert not labels.mutations()


@pytest.mark.parametrize("event", ["sync", "start"])
def test_duplicate_claude_session_cannot_turn_helper_into_parent(
    labels: Labels, event: str
) -> None:
    state = labels.read()
    state["panes"]["w1:p1"].update(display_agent="#42 · 関連")
    state["panes"]["w1:p2"].update(
        agent="claude",
        display_agent="#42 · 親",
        tokens={"tl_owner": hashlib.sha256(b"claude:test-owner").hexdigest()},
    )
    labels.write(state)
    if event == "sync":
        result = labels.run("sync")
        assert result.returncode != 0
        assert "another live pane" in result.stderr
    else:
        result = subprocess.run(
            hook_command("-m:herdr_labels.claude_hook"),
            input=json.dumps(
                {"hook_event_name": "SessionStart", "session_id": "test-owner"}
            ),
            text=True,
            capture_output=True,
            env=labels.env,
            timeout=20,
            check=False,
        )
        assert_start_failure(result, "another live pane")
    assert not labels.mutations()
    assert labels.read()["panes"]["w1:p1"]["display_agent"] == "#42 · 関連"


@pytest.mark.parametrize(
    "updates",
    [
        {"CLAUDE_CODE_SESSION_ID": ""},
        {"CODEX_SESSION_ID": "another-root"},
        {"HERDR_PANE_ID": ""},
        {"HERDR_PANE_ID": "w1:p2"},
    ],
)
def test_invalid_identity_and_context_never_updates(
    labels: Labels, updates: dict[str, str]
) -> None:
    result = labels.run("sync", env={**labels.env, **updates})
    assert result.returncode == 2
    assert not labels.mutations()


def test_no_herdr_context_is_explicit_and_codex_child_is_rejected(
    labels: Labels,
) -> None:
    env = {k: v for k, v in labels.env.items() if not k.startswith("HERDR_")}
    result = labels.run("sync", env=env)
    assert result.returncode == 1
    assert json.loads(result.stdout)["status"] == "not_configured"
    env.pop("CLAUDE_CODE_SESSION_ID")
    env.update(CODEX_SESSION_ID="root", CODEX_THREAD_ID="child")
    assert labels.run("sync", env=env).returncode == 2
    assert not labels.mutations()


def test_bind_is_explicit_and_rejects_a_replaced_terminal(labels: Labels) -> None:
    env = {k: v for k, v in labels.env.items() if not k.startswith("HERDR_")}
    result = labels.run(
        "bind",
        "--herdr-session",
        "default",
        "--pane",
        "w1:p1",
        "--terminal",
        "term-a",
        env=env,
    )
    assert result.returncode == 0, result.stderr
    assert labels.run("sync", env=env).returncode == 0
    state = labels.read()
    state["panes"]["w1:p1"]["terminal_id"] = "replacement"
    labels.write(state)
    assert labels.run("sync", env=env).returncode == 2
    assert len(labels.mutations()) == 1


def test_bind_rejects_pid_reuse_or_agent_replacement(labels: Labels) -> None:
    env = {k: v for k, v in labels.env.items() if not k.startswith("HERDR_")}
    result = labels.run(
        "bind",
        "--herdr-session",
        "default",
        "--pane",
        "w1:p1",
        "--terminal",
        "term-a",
        env=env,
    )
    assert result.returncode == 0, result.stderr
    state = labels.read()
    state["pid"] = os.getppid()
    labels.write(state)
    assert labels.run("sync", env=env).returncode == 2
    assert not labels.mutations()


@pytest.mark.parametrize("failure", ["drop_write", "reject"])
def test_failure_or_readback_mismatch_is_not_success(
    labels: Labels, failure: str
) -> None:
    state = labels.read()
    state[failure] = True
    labels.write(state)
    assert labels.run("sync").returncode == 2


def test_registry_change_during_title_lookup_is_rejected(labels: Labels) -> None:
    result = labels.run("sync", env={**labels.env, "LABEL_REGISTRY_RACE": "1"})
    assert result.returncode == 2
    assert not labels.mutations()


@pytest.mark.parametrize("command", ["sync", "clear"])
def test_ordinary_commands_refuse_another_sessions_label(
    labels: Labels, command: str
) -> None:
    state = labels.read()
    state["panes"]["w1:p1"]["tokens"]["tl_owner"] = "someone-else"
    labels.write(state)
    assert labels.run(command).returncode == 2
    assert not labels.mutations()


@pytest.mark.parametrize("assigned", [False, True])
def test_claude_start_replaces_stale_predecessor_in_current_pane(
    labels: Labels, assigned: bool
) -> None:
    state = labels.read()
    pane = state["panes"]["w1:p1"]
    pane["display_agent"] = "#99 · 親"
    pane["tokens"].update(tl_owner="old-session", tl_parent="o/r#99", tl_topic="old")
    labels.write(state)
    if not assigned:
        labels.set_registry({})
    before = labels.registry.read_bytes()
    result = subprocess.run(
        hook_command("-m:herdr_labels.claude_hook"),
        input=json.dumps(
            {"hook_event_name": "SessionStart", "session_id": "test-owner"}
        ),
        text=True,
        capture_output=True,
        env=labels.env,
        timeout=20,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    after = labels.read()["panes"]["w1:p1"]
    assert after.get("display_agent") == ("表示の要約" if assigned else None)
    assert after["tokens"]["other"] == "keep"
    assert labels.registry.read_bytes() == before
    assert "display_agent" not in labels.read()["panes"]["w1:p2"]


def test_claude_hooks_use_real_payload_and_never_release_registry(
    labels: Labels,
) -> None:
    export = labels.root / "env.sh"
    original = labels.registry.read_bytes()
    env = {k: v for k, v in labels.env.items() if k != "CLAUDE_CODE_SESSION_ID"}
    env["CLAUDE_ENV_FILE"] = str(export)
    for event in ("SessionStart", "SessionEnd"):
        result = subprocess.run(
            hook_command("-m:herdr_labels.claude_hook"),
            input=json.dumps({"hook_event_name": event, "session_id": "test-owner"}),
            text=True,
            capture_output=True,
            env=env,
            timeout=20,
            check=False,
        )
        assert result.returncode == 0, result.stderr
    assert "export CLAUDE_CODE_SESSION_ID=test-owner" in export.read_text()
    assert labels.registry.read_bytes() == original
    assert "display_agent" not in labels.read()["panes"]["w1:p1"]


@pytest.mark.parametrize("identity", ["test-owner", "new-session"])
@pytest.mark.parametrize("end_first", [False, True])
def test_clear_start_never_restores_registered_parent(
    labels: Labels, identity: str, end_first: bool
) -> None:
    assert labels.run("sync").returncode == 0
    original = labels.registry.read_bytes()
    if end_first:
        assert labels.hook("SessionEnd", reason="clear").returncode == 0
    result = labels.hook("SessionStart", identity, source="clear")
    assert result.returncode == 0, result.stderr
    pane = labels.read()["panes"]["w1:p1"]
    assert "display_agent" not in pane
    assert pane["tokens"] == {"other": "keep"}
    assert labels.registry.read_bytes() == original


@pytest.mark.parametrize("display", ["#42 · 関連", "親未登録"])
@pytest.mark.parametrize(
    "agent,event",
    [
        ("claude", "clear"),
        ("claude", "SessionEnd"),
        ("claude", "SessionStart"),
        ("codex", "clear"),
    ],
)
def test_clear_removes_initial_migration_label(
    labels: Labels, display: str, agent: str, event: str
) -> None:
    if agent == "codex":
        labels.env.pop("CLAUDE_CODE_SESSION_ID")
        labels.env.update(CODEX_SESSION_ID="test-owner", CODEX_THREAD_ID="test-owner")
        labels.set_registry({"o/r#42": labels.owner(identity="codex:test-owner")})
    state = labels.read()
    pane = state["panes"]["w1:p1"]
    pane["agent"] = agent
    pane["display_agent"] = display
    pane["tokens"].update(tl_topic="初回設定", tl_engine=agent)
    if display == "#42 · 関連":
        pane["tokens"]["tl_parent"] = "o/r#42"
    # The actual parent may share this session ID in another pane.
    state["panes"]["w1:p2"].update(
        agent=agent,
        display_agent="#42 · 親",
        tokens={"tl_owner": hashlib.sha256(f"{agent}:test-owner".encode()).hexdigest()},
    )
    labels.write(state)
    original_registry = labels.registry.read_bytes()
    original_parent = state["panes"]["w1:p2"]
    result = (
        labels.run("clear")
        if event == "clear"
        else labels.hook(
            event, **{"source" if event == "SessionStart" else "reason": "clear"}
        )
    )
    assert result.returncode == 0, result.stderr
    after = labels.read()["panes"]
    assert "display_agent" not in after["w1:p1"]
    assert after["w1:p1"]["tokens"] == {"other": "keep"}
    assert after["w1:p1"]["agent"] == agent
    assert after["w1:p2"] == original_parent
    assert labels.registry.read_bytes() == original_registry


def test_clear_keeps_display_without_managed_metadata(labels: Labels) -> None:
    state = labels.read()
    state["panes"]["w1:p1"]["display_agent"] = "別の用途の表示"
    labels.write(state)
    result = labels.hook("SessionStart", "new-session", source="clear")
    assert result.returncode == 0, result.stderr
    assert labels.read()["panes"]["w1:p1"] == state["panes"]["w1:p1"]
    assert not labels.mutations()


@pytest.mark.parametrize("display", ["表示の要約", "#42 · 関連", "親未登録"])
def test_compaction_preserves_display_and_runtime(labels: Labels, display: str) -> None:
    assert labels.run("sync").returncode == 0
    state = labels.read()
    state["panes"]["w1:p1"]["display_agent"] = display
    if display != "表示の要約":
        state["panes"]["w1:p1"]["tokens"].pop("tl_owner")
        labels.set_registry({})
    labels.write(state)
    private = Path(labels.env["XDG_STATE_HOME"])
    records = {p: p.read_bytes() for p in private.rglob("*.json")}
    result = labels.hook("SessionStart", source="compact")
    assert result.returncode == 0, result.stderr
    assert labels.read() == state  # No Herdr calls, even read-only lookups.
    assert {p: p.read_bytes() for p in private.rglob("*.json")} == records
    assert json.loads(result.stdout)["herdr_label"]["status"] == "preserved"


@pytest.mark.parametrize("ending", ["clear", "SessionEnd"])
def test_clearing_parent_display_does_not_authorize_helper(
    labels: Labels, ending: str
) -> None:
    assert labels.run("sync").returncode == 0
    result = labels.run("clear") if ending == "clear" else labels.hook(ending)
    assert result.returncode == 0, result.stderr
    state = labels.read()
    state["panes"]["w1:p2"].update(agent="claude", display_agent="#42 · 関連")
    labels.write(state)
    helper_env = {**labels.env, "HERDR_PANE_ID": "w1:p2"}
    result = labels.run("sync", env=helper_env)
    assert result.returncode == 2
    assert "confirmed parent display" in result.stderr
    assert labels.read()["panes"]["w1:p2"]["display_agent"] == "#42 · 関連"


def test_unconfirmed_destination_requires_explicit_binding(labels: Labels) -> None:
    owners = labels.registry.parents[1] / "herdr-labels/owners"
    next(owners.glob("*.json")).unlink()
    assert labels.run("sync").returncode == 2
    assert_start_failure(labels.hook("SessionStart"), "unconfirmed")
    assert not labels.mutations()
    bound = labels.run(
        "bind", "--herdr-session", "default", "--pane", "w1:p1", "--terminal", "term-a"
    )
    assert bound.returncode == 0, bound.stderr
    assert labels.run("sync").returncode == 0


def test_end_fences_old_commands_and_start_restores_same_parent(labels: Labels) -> None:
    assert labels.run("sync").returncode == 0
    assert labels.hook("SessionEnd").returncode == 0
    count = len(labels.mutations())
    assert labels.run("sync").returncode == 2
    assert len(labels.mutations()) == count
    assert labels.hook("SessionStart", source="resume").returncode == 0
    assert labels.read()["panes"]["w1:p1"]["display_agent"] == "表示の要約"


def test_new_session_fences_late_commands_from_predecessor(labels: Labels) -> None:
    assert labels.run("sync").returncode == 0
    assert labels.hook("SessionStart", "new-session").returncode == 0
    count = len(labels.mutations())
    assert labels.run("sync").returncode == 2
    assert labels.hook("SessionEnd").returncode == 1
    assert len(labels.mutations()) == count
    assert "display_agent" not in labels.read()["panes"]["w1:p1"]


def test_lifecycle_hook_cannot_claim_an_unrelated_agent_process(labels: Labels) -> None:
    with subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(20)"]
    ) as sibling:
        try:
            state = labels.read()
            state["pid"] = sibling.pid
            labels.write(state)
            result = labels.hook("SessionStart")
            assert result.returncode == 1
            assert result.stdout == ""
            assert "not a descendant" in result.stderr
            assert not labels.mutations()
        finally:
            sibling.terminate()
            sibling.wait(timeout=5)


def test_headless_claude_child_cannot_clear_its_parent_pane(labels: Labels) -> None:
    assert labels.run("sync").returncode == 0
    count = len(labels.mutations())
    # A second Claude below the interactive agent owns this hook, despite
    # inheriting the parent's Herdr environment and being its descendant.
    script = """
import ctypes,json,subprocess,sys
ctypes.CDLL(None).prctl(15,b'claude',0,0,0)
r=subprocess.run(sys.argv[1:],input=json.dumps({'hook_event_name':'SessionStart','session_id':'headless-child'}),text=True)
raise SystemExit(r.returncode)
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            *hook_command("-m:herdr_labels.claude_hook"),
        ],
        env=labels.env,
        text=True,
        capture_output=True,
        check=False,
        timeout=20,
    )
    assert result.returncode == 1
    assert result.stdout == ""
    assert "nested agent" in result.stderr
    assert len(labels.mutations()) == count
    assert labels.read()["panes"]["w1:p1"]["display_agent"] == "表示の要約"


@pytest.mark.parametrize("race", ["process", "metadata"])
def test_replacement_during_label_preparation_rejects_old_write(
    labels: Labels, race: str
) -> None:
    result = labels.run("sync", env={**labels.env, "LABEL_PREPARE_RACE": race})
    assert result.returncode == 2, result.stdout
    assert not labels.mutations()


def wait_file(path: Path) -> None:
    deadline = time.monotonic() + 5
    while not path.exists():
        if time.monotonic() > deadline:
            raise AssertionError(f"test barrier timed out: {path.name}")
        time.sleep(0.01)


def test_session_start_is_serialized_after_inflight_old_sync(labels: Labels) -> None:
    entered, release, waiting = [
        labels.root / n for n in ("entered", "release", "waiting")
    ]
    old_env = {
        **labels.env,
        "LABEL_PREPARE_ENTERED": str(entered),
        "LABEL_PREPARE_RELEASE": str(release),
    }
    old = subprocess.Popen(
        [sys.executable, "-m", "herdr_labels", "sync"],
        env=old_env,
        cwd=labels.root,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    new = None
    try:
        wait_file(entered)
        new = subprocess.Popen(
            hook_command("-m:herdr_labels.claude_hook"),
            env={**labels.env, "LABEL_WAITING_MARKER": str(waiting)},
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert new.stdin is not None
        new.stdin.write(
            json.dumps({"hook_event_name": "SessionStart", "session_id": "new-session"})
        )
        new.stdin.close()
        new.stdin = None
        wait_file(waiting)
        assert new.poll() is None
        release.touch()
        old_out = old.communicate(timeout=10)
        new_out = new.communicate(timeout=10)
        assert old.returncode == 0, old_out
        assert new.returncode == 0, new_out
        assert "display_agent" not in labels.read()["panes"]["w1:p1"]
        assert labels.run("sync").returncode == 2
    finally:
        release.touch()
        for proc in (old, new):
            if proc is not None and proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)


def test_parent_fixture_blocks_inherited_host_herdr(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    marker = tmp_path / "host-herdr-called"
    host_bin = tmp_path / "host-bin"
    host_bin.mkdir()
    trap = host_bin / "herdr"
    trap.write_text(
        f"#!{sys.executable}\nfrom pathlib import Path\nPath({str(marker)!r}).touch()\nraise SystemExit(98)\n"
    )
    trap.chmod(0o755)
    monkeypatch.setenv("PATH", str(host_bin) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("HERDR_ENV", "1")
    monkeypatch.setenv("HERDR_PANE_ID", "host-pane")
    monkeypatch.setenv("HERDR_SOCKET_PATH", "/host/socket")
    parent = request.getfixturevalue("parent_env")
    assert not any(k.startswith("HERDR_") for k in parent.env)
    result = parent.cli("register")
    assert json.loads(result.stdout)["display_sync"]["status"] == "not_configured"
    failed = parent.cli(
        "register", ok=None, extra={"HERDR_ENV": "1", "HERDR_PANE_ID": "host-pane"}
    )
    assert failed.returncode == 1
    assert "exit 99" in failed.stdout
    assert not marker.exists()


@pytest.mark.parametrize("failure", ["reject", "fail_call"])
def test_parent_success_and_display_failure_are_distinguished(
    parent_env: ParentEnv,
    labels: Labels,
    parent_display: dict[str, str],
    failure: str,
) -> None:
    extra = parent_display
    state = labels.read()
    state[failure] = "pane get" if failure == "fail_call" else True
    labels.write(state)
    result = parent_env.cli("register", "--summary", "表示の要約", ok=None, extra=extra)
    assert result.returncode == 1, result.stderr
    response = json.loads(result.stdout)
    assert response["assignment"] == "active"
    assert response["parent_action_applied"] is True
    assert response["display_sync"]["status"] == "error"
    assert "tl parent display sync" in response["display_sync"]["repair"]
    assert json.loads(parent_env.cli("status").stdout)["assignment"] == "active"
    state = labels.read()
    del state[failure]
    labels.write(state)
    env = {**parent_env.env, **extra}
    if failure == "fail_call":
        # The first connection failed before a display destination was confirmed.
        assert "parent display bind" in response["display_sync"]["repair"]
        bound = labels.run(
            "bind",
            "--herdr-session",
            "default",
            "--pane",
            "w1:p1",
            "--terminal",
            "term-a",
            env=env,
        )
        assert bound.returncode == 0, bound.stderr
    result = labels.run("sync", env=env)
    assert result.returncode == 0, result.stderr
    expected_owner = hashlib.sha256(b"claude:private-session-a-unique").hexdigest()
    assert labels.read()["panes"]["w1:p1"]["tokens"]["tl_owner"] == expected_owner


@pytest.mark.parametrize("event", ["assigned", "handoff"])
def test_rejected_assignment_comment_still_syncs_and_can_be_retried(
    parent_env: ParentEnv,
    labels: Labels,
    parent_display: dict[str, str],
    event: str,
) -> None:
    p = parent_env
    extra = dict(parent_display)
    agreement = p.spec(
        {
            "purpose": "担当の証拠を照合する。",
            "scope": "親の担当開始。",
            "behavior": "欠落を回収する。",
            "acceptance": "開始記録が一件ある。",
            "human_confirmation": "この範囲で進めてください。",
        }
    )
    command: tuple[str, ...]
    if event == "handoff":
        note = p.note()
        p.cli("register", extra=extra)
        p.cli("agree", "--spec", agreement, extra=extra)
        p.cli("handoff", "--note-file", note, extra=extra)
        command = ("handoff", "--accept", "--note-file", note)
        extra.update(
            HERDR_PANE_ID="w1:p2",
            CLAUDE_CODE_SESSION_ID="",
            CODEX_SESSION_ID="new-parent",
            CODEX_THREAD_ID="new-parent",
        )
        generation = 2
    else:
        command = ("register",)
        generation = 1

    failure = p.cli(*command, ok=None, extra={**extra, "PARENT_REJECT_COMMENT": "9000"})
    assert failure.returncode == 1, failure.stderr
    receipt = json.loads(failure.stdout)
    assert receipt["assignment"] == "active"
    assert receipt["parent_action_applied"] is True
    assert "HTTP 403" in receipt["assignment_evidence"]["error"]
    retry = "register" if event == "assigned" else "handoff --accept"
    assert retry in receipt["assignment_evidence"]["retry"]
    assert receipt["board_sync"]["status"] in {"assigned", "retained"}
    name = receipt["board_sync"]["name"]
    assert receipt["display_sync"]["name"] == name

    pane = extra["HERDR_PANE_ID"]
    assert labels.read()["panes"][pane]["tokens"]["tl_name"] == name
    synced = labels.run("sync", env={**p.env, **extra})
    assert synced.returncode == 0, synced.stderr
    assert json.loads(synced.stdout)["name"] == name

    status = json.loads(p.cli("status", extra=extra).stdout)
    assert status["assignment"] == "active" and status["current_session_is_owner"]
    assert status["assignment_evidence"]["status"] == "missing"
    assert (
        "assignment record missing"
        in p.cli("agree", "--spec", agreement, ok=False, extra=extra).stderr
    )
    if event == "handoff":
        # The first owner's agreement remains in history. The successor still
        # needs the record of the current generation before it can act on it.
        blocked = p.cli("create-child", "--spec", agreement, ok=False, extra=extra)
        assert "assignment record missing" in blocked.stderr
        offset = len(p.calls())
        wrong_retry = p.cli("register", ok=False, extra=extra)
        retry_receipt = json.loads(wrong_retry.stdout)
        assert "handoff --accept" in retry_receipt["assignment_evidence"]["retry"]
        assert not any("POST" in call for call in p.calls()[offset:])

    endpoint = f"repos/o/r/issues/{evidence_number(p.state())}/comments"
    offset = len(p.calls())
    p.cli(*command, extra=extra)
    p.cli(*command, extra=extra)
    assert sum("POST" in c and endpoint in c for c in p.calls()[offset:]) == 1
    records = [
        json.loads(
            c["body"]
            .splitlines()[0]
            .removeprefix("<!-- parent-session:v1 ")
            .removesuffix(" -->")
        )
        for c in p.comments()
    ]
    assert [e["generation"] for e in records if e["event"] == event] == [generation]
    if event == "handoff":
        p.cli("register", extra=extra)
        assert sum("POST" in c and endpoint in c for c in p.calls()[offset:]) == 1
    p.cli("agree", "--spec", agreement, extra=extra)
