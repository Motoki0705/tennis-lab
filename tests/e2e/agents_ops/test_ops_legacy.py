"""``tl ops legacy`` finds ops code still running outside ``tl``, from /proc.

Real processes stand in for an old entry, a path launch, an old Claude session
and the launches that are not legacy. Other processes of the host may also be
listed, so the checks look only at the ones each test started.
"""

from __future__ import annotations

import importlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import replace
from pathlib import Path

import pytest

from tests.support.agents_ops.runtime_dev import UNMANAGED, dev_command, use_repository

OPS = Path(__file__).resolve().parents[3] / ".agents/ops"
if str(OPS) not in sys.path:
    sys.path.insert(0, str(OPS))
legacy = importlib.import_module("ops_control.legacy")

SLEEP = "import time; time.sleep(60)\n"
NEW_HOOK = '"$HOME/.local/bin/tl" board-claude-hook'
OLD_HOOK = '"$CLAUDE_PROJECT_DIR/.venv/bin/python" "$CLAUDE_PROJECT_DIR/.agents/ops/board/claude_hook.py"'


@pytest.mark.parametrize(
    ("argv", "main"),
    [
        (["python", "-m", "lead", "status"], ("module", "lead")),
        (
            ["python", "-P", "-B", "-m", "lib.agent_runtime"],
            ("module", "lib.agent_runtime"),
        ),
        (["python", "-Bm", "lead"], ("module", "lead")),
        (["python", "-mlead"], ("module", "lead")),
        (["python", "-X", "dev", "-W", "error", "-m", "board"], ("module", "board")),
        (["python", "-u", "job.py", "-m", "x"], ("script", "job.py")),
        (["python", "--", "-job.py"], ("script", "-job.py")),
        (["python", "-c", "import lead"], None),
        (["python", "-Ic", "import lead"], None),
        (["python"], None),
        (["python", "-"], None),
    ],
)
def test_python_command_lines_name_what_they_run(
    argv: list[str], main: tuple[str, str] | None
) -> None:
    assert legacy.python_main(argv) == main


def _execed(pid: int, command: list[str], name: str | None) -> bool:
    if name is not None:
        return Path(f"/proc/{pid}/comm").read_text().strip() == name
    argv = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    return argv[0] == os.fsencode(command[0])


def _ended(command: list[str], process: subprocess.Popen[bytes], when: str) -> str:
    assert process.stderr is not None
    # Not blocking: a child of the process may still hold the pipe open.
    os.set_blocking(process.stderr.fileno(), False)
    output = process.stderr.read() or b""
    return (
        f"{command[0]} ended with {process.returncode} {when}: "
        f"{output.decode(errors='replace')}"
    )


@contextmanager
def started(
    command: list[str], *, cwd: Path, env: dict[str, str], name: str | None = None
) -> Iterator[subprocess.Popen[bytes]]:
    """Run ``command`` until the block ends, once /proc shows it.

    A process that names itself (``name``, its ``comm``) is ready once it has
    that name; any other once its ``argv[0]`` is the command's.
    """
    # A session of its own, so its children end with it.
    process = subprocess.Popen(
        command,
        cwd=cwd,
        env={**env, UNMANAGED: "1"},
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        # Wait for the exec, so /proc shows the command and its environment.
        deadline = time.monotonic() + 10
        while True:
            if process.poll() is not None:
                pytest.fail(_ended(command, process, "before it ran"))
            if _execed(process.pid, command, name):
                break
            assert time.monotonic() < deadline, f"{command[0]} did not start in 10 s"
            time.sleep(0.01)
        try:
            yield process
        except BaseException as exc:
            if process.poll() is not None:
                exc.add_note(_ended(command, process, "while the test used it"))
            raise
        # The checks saw a process that was running all along.
        if process.poll() is not None:
            pytest.fail(_ended(command, process, "while the test used it"))
    finally:
        # An ended process may have left no member in its group.
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        assert process.stdin is not None and process.stderr is not None
        process.stdin.close()
        process.stderr.close()


def test_started_fails_at_once_when_the_command_ends_before_it_runs(
    tmp_path: Path,
) -> None:
    # As a multi-call binary that refuses the name it was started under.
    refusing = [
        sys.executable,
        "-c",
        "import sys; sys.stderr.write('refused'); sys.exit(3)",
    ]
    began = time.monotonic()
    with (
        pytest.raises(
            pytest.fail.Exception, match="ended with 3 before it ran: refused"
        ),
        started(refusing, cwd=tmp_path, env=dict(os.environ), name="claude"),
    ):
        pass
    assert time.monotonic() - began < 5


def _clean_env() -> dict[str, str]:
    return {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("TL_RUNTIME_")
        and name not in {"TL_REPO_ROOT", "PYTHONPATH"}
    }


def test_old_entries_are_listed_and_tl_launches_are_not(tmp_path: Path) -> None:
    old = tmp_path / "old-worktree/.agents/ops"
    generation = tmp_path / "runtime/generations/000001-0123456789ab/.agents/ops"
    for tree in (old, generation):
        (tree / "lead").mkdir(parents=True)
        (tree / "lead/__init__.py").write_text("")
        (tree / "lead/sleeper.py").write_text(SLEEP)
        (tree / "lib").mkdir()
        (tree / "lib/old_job.py").write_text(SLEEP)
        (tree / "lib/d_capacity.py").write_text(SLEEP)
    (old / "helper_only.py").write_text(SLEEP)
    env = _clean_env()
    python = sys.executable
    with (
        # The old Python entry: a module of an ops package on PYTHONPATH.
        started(
            [python, "-m", "lead.sleeper"],
            cwd=tmp_path,
            env={**env, "PYTHONPATH": str(old)},
        ) as module,
        # An old relative launch from the checkout (PYTHONPATH=.agents/ops).
        started(
            [python, "-m", "lead.sleeper"],
            cwd=old.parents[1],
            env={**env, "PYTHONPATH": ".agents/ops"},
        ) as relative,
        # A file of the old tree started by path (an old hook or service).
        started([python, str(old / "lib/old_job.py")], cwd=tmp_path, env=env) as script,
        # Not legacy: tl set TL_RUNTIME_ROOT, ...
        started(
            [python, "-m", "lead.sleeper"],
            cwd=tmp_path,
            env={**env, "PYTHONPATH": str(old), "TL_RUNTIME_ROOT": str(old.parents[1])},
        ) as launched,
        # ... frozen generation code, ...
        started(
            [python, "-m", "lead.sleeper"],
            cwd=tmp_path,
            env={**env, "PYTHONPATH": str(generation)},
        ) as frozen,
        started(
            [python, str(generation / "lib/old_job.py")], cwd=tmp_path, env=env
        ) as frozen_hook,
        # ... the training queue's helper, and a module outside the ops packages.
        started(
            [python, str(old / "lib/d_capacity.py")], cwd=tmp_path, env=env
        ) as helper,
        started(
            [python, "-m", "helper_only"],
            cwd=tmp_path,
            env={**env, "PYTHONPATH": str(old)},
        ) as other,
    ):
        found, _ = legacy.processes()
        rows = {
            row["pid"]: row
            for row in legacy.legacy_processes(
                found, tmp_path / "runtime/generations", {"lead", "lib"}
            )
        }
        assert rows[module.pid]["ops_trees"] == [str(old)]
        assert rows[relative.pid]["ops_trees"] == [str(old)]
        assert rows[script.pid]["ops_trees"] == [str(old / "lib/old_job.py")]
        for process in (launched, frozen, frozen_hook, helper, other):
            assert process.pid not in rows


def _git(*args: str | Path) -> None:
    subprocess.run(
        ["git", *map(str, args)], check=True, capture_output=True, timeout=30
    )


def _settings(tree: Path, command: str, event: str = "UserPromptSubmit") -> Path:
    path = tree / ".claude/settings.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    hook = {"type": "command", "command": command, "timeout": 30}
    path.write_text(json.dumps({"hooks": {event: [{"hooks": [hook]}]}}))
    return path


def _copy_guarded_hook(tree: Path, package: str) -> Path:
    path = tree / ".agents/ops" / package / "claude_hook.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(OPS / package / path.name, path)
    return path


@pytest.mark.parametrize("event", ["UserPromptSubmit", "SessionStart"])
def test_claude_sessions_follow_current_worktree_hooks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    event: str,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git("-C", repo, "init", "-q")
    _git(
        "-C",
        repo,
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@example.invalid",
        "commit",
        "-q",
        "--allow-empty",
        "-m",
        "base",
    )
    linked = repo / ".claude/worktrees/old-task"
    _git("-C", repo, "worktree", "add", "-q", "--detach", linked)
    idle = repo / ".claude/worktrees/idle-task"
    _git("-C", repo, "worktree", "add", "-q", "--detach", idle)
    _settings(repo, OLD_HOOK, event)
    _settings(linked, OLD_HOOK)
    _settings(idle, OLD_HOOK)
    guarded = [
        _copy_guarded_hook(repo, package) for package in ("board", "herdr_labels")
    ]
    # Claude Code is a process named claude. The kernel names a process after
    # the file it executes, so a script of that name has it. (A copy of sleep
    # does not work everywhere: a multi-call coreutils refuses the name.)
    claude = tmp_path / "bin/claude"
    claude.parent.mkdir()
    claude.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(60)\n")
    claude.chmod(0o755)
    (linked / "src").mkdir()
    cli = importlib.import_module("ops_control.__main__")
    use_repository(monkeypatch, repo)
    env = _clean_env()
    with started([str(claude)], cwd=repo, env=env, name="claude") as main_session:
        with started(
            [str(claude)], cwd=linked / "src", env=env, name="claude"
        ) as old_session:
            found, _ = legacy.processes()
            mine = [p for p in found if p.pid in {old_session.pid, main_session.pid}]
            monkeypatch.setattr(legacy, "processes", lambda: (mine, []))
            # Simulate switching the settings while both sessions are running.
            switched = _settings(repo, NEW_HOOK, event)
            later = time.time() + 1
            os.utime(switched, (later, later))

            assert cli.main(["legacy"]) == 1
            report = json.loads(capsys.readouterr().out)
            assert report["outcome"] == "legacy_found"
            assert report["sessions"] == [
                {
                    "pid": old_session.pid,
                    "cwd": str(linked / "src"),
                    "worktree": str(linked),
                    "reason": "old_hooks",
                }
            ]
            assert report["stale_worktrees"] == [str(idle)]

        # The linked Claude session exited. Its old hooks are still on disk.
        mine[:] = [p for p in mine if p.pid == main_session.pid]
        assert cli.main(["legacy"]) == 0
        report = json.loads(capsys.readouterr().out)
        assert report["outcome"] == "clean"
        assert report["sessions"] == []
        assert report["stale_worktrees"] == sorted([str(idle), str(linked)])
        assert report["hook_warnings"] == [
            {
                "pid": main_session.pid,
                "worktree": str(repo),
                "reason": "refused_by_target",
                "targets": list(map(str, guarded)),
            }
        ]


@pytest.mark.parametrize(
    ("command", "reason"),
    [
        pytest.param(
            OLD_HOOK.replace("$CLAUDE_PROJECT_DIR", "${CLAUDE_PROJECT_DIR}"),
            "old_hooks",
            id="braced",
        ),
        pytest.param(OLD_HOOK.replace('"', ""), "old_hooks", id="unquoted"),
        pytest.param(
            "python3 '@repo@/.agents/ops/board/claude_hook.py'",
            "old_hooks",
            id="absolute",
        ),
        pytest.param(
            'cd "$CLAUDE_PROJECT_DIR/.agents/ops" && python -m board.claude_hook',
            "old_hooks",
            id="cwd-module",
        ),
        pytest.param(
            'env PYTHONPATH="${CLAUDE_PROJECT_DIR}/.agents/ops" python3 -m board.claude_hook',
            "old_hooks",
            id="env-module",
        ),
        pytest.param(
            'PYTHONPATH=".agents/ops" python3 -P -m board.claude_hook',
            "old_hooks",
            id="relative-pythonpath",
        ),
        pytest.param(
            'python3 "$OTHER_TREE/.agents/ops/board/claude_hook.py"',
            "hook_command_unverified",
            id="unknown-variable",
        ),
        pytest.param(
            "sh -c 'python3 .agents/ops/board/claude_hook.py'",
            "hook_command_unverified",
            id="shell-wrapper",
        ),
        pytest.param(
            "echo ok\npython3 .agents/ops/board/claude_hook.py",
            "hook_command_unverified",
            id="compound-command",
        ),
        pytest.param(
            'echo "$(python3 .agents/ops/board/claude_hook.py)"',
            "hook_command_unverified",
            id="command-substitution",
        ),
        pytest.param(
            "echo '.agents/ops/board/claude_hook.py'",
            None,
            id="unrelated-echo",
        ),
        pytest.param(
            NEW_HOOK.replace("$HOME", "${HOME}"), None, id="installed-launcher"
        ),
    ],
)
def test_hook_command_resolution_controls_legacy_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: str,
    reason: str | None,
) -> None:
    if "@repo@" in command:
        tmp_path = tmp_path / "checkout with spaces"
        tmp_path.mkdir()
    _git("-C", tmp_path, "init", "-q")
    _settings(tmp_path, command.replace("@repo@", str(tmp_path)))
    use_repository(monkeypatch, tmp_path)
    claude = legacy.Process(
        1, 0, "claude", ["claude"], tmp_path, {}, "claude", time.time() + 1
    )
    monkeypatch.setattr(legacy, "processes", lambda: ([claude], []))
    cli = importlib.import_module("ops_control.__main__")
    assert cli.main(["legacy"]) == int(reason is not None)
    report = json.loads(capsys.readouterr().out)
    assert [row["reason"] for row in report["sessions"]] == ([reason] if reason else [])
    assert report["stale_worktrees"] == report["hook_warnings"] == []


@pytest.mark.parametrize("event", ["SessionStart", "UserPromptSubmit"])
def test_session_start_requires_refusal_in_the_sessions_worktree(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    event: str,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git("-C", repo, "init", "-q")
    _git(
        "-C",
        repo,
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@example.invalid",
        "commit",
        "-q",
        "--allow-empty",
        "-m",
        "base",
    )
    linked = repo / ".claude/worktrees/old-task"
    _git("-C", repo, "worktree", "add", "-q", "--detach", linked)
    # An edit can replace or remove the SessionStart registration.
    _settings(linked, NEW_HOOK, event)
    for package in ("board", "herdr_labels"):
        _copy_guarded_hook(repo, package)
    _copy_guarded_hook(linked, "board")
    not_refusing = _copy_guarded_hook(linked, "herdr_labels")
    not_refusing.write_text(
        "# runtime_launcher_required\nprint('old hook still works')\n"
    )

    use_repository(monkeypatch, repo)
    claude = legacy.Process(
        1, 0, "claude", ["claude"], linked, {}, "claude", time.time() - 60
    )
    monkeypatch.setattr(legacy, "processes", lambda: ([claude], []))
    cli = importlib.import_module("ops_control.__main__")
    assert cli.main(["legacy"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["sessions"] == [
        {
            "pid": claude.pid,
            "cwd": str(linked),
            "worktree": str(linked),
            "reason": "session_start_reload_unverified",
        }
    ]
    assert report["hook_warnings"] == []

    claude = replace(claude, cwd=repo, environ={"PWD": str(linked)})
    assert cli.main(["legacy"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert [row["reason"] for row in report["sessions"]] == ["hook_project_unverified"]
    assert report["hook_warnings"] == []

    claude = replace(claude, cwd=linked, environ={}, started=time.time() + 1)
    assert cli.main(["legacy"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["sessions"] == report["hook_warnings"] == []


def test_invalid_settings_block_only_an_active_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _git("-C", tmp_path, "init", "-q")
    _settings(tmp_path, NEW_HOOK).write_text("{")
    use_repository(monkeypatch, tmp_path)
    monkeypatch.setattr(legacy, "processes", lambda: ([], []))
    cli = importlib.import_module("ops_control.__main__")
    assert cli.main(["legacy"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["sessions"] == report["stale_worktrees"] == []
    assert report["hook_warnings"] == [
        {"worktree": str(tmp_path), "reason": "settings_invalid"}
    ]

    claude = legacy.Process(
        1, 0, "claude", ["claude"], tmp_path, {}, "claude", time.time()
    )
    monkeypatch.setattr(legacy, "processes", lambda: ([claude], []))
    assert cli.main(["legacy"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert [row["reason"] for row in report["sessions"]] == ["settings_invalid"]
    assert report["hook_warnings"] == []


def test_codex_sessions_with_an_old_clear_callback_are_listed_once(
    tmp_path: Path,
) -> None:
    old = tmp_path / "old-worktree/.agents/ops/herdr_labels/codex_terminal_clear.py"
    wrapper = tmp_path / "main/.agents/ops/herdr_labels/codex-terminal-clear"
    frozen = (
        tmp_path
        / "runtime/generations/000001-0123456789ab/.agents/ops"
        / "herdr_labels/codex_terminal_clear.py"
    )
    # A session and the command it runs: the child inherits the callback.
    session = [
        sys.executable,
        "-c",
        "import subprocess; subprocess.run(['sleep', '60'])",
    ]
    env = _clean_env()
    with (
        started(
            session, cwd=tmp_path, env={**env, legacy.CLEAR_CALLBACK: str(old)}
        ) as held,
        started(
            session, cwd=tmp_path, env={**env, legacy.CLEAR_CALLBACK: str(wrapper)}
        ) as current,
        started(
            session, cwd=tmp_path, env={**env, legacy.CLEAR_CALLBACK: str(frozen)}
        ) as generation,
    ):
        deadline = time.monotonic() + 10
        while True:
            found, _ = legacy.processes()
            children = [p for p in found if p.parent == held.pid]
            if children and children[0].name == "sleep":
                break
            assert time.monotonic() < deadline
            time.sleep(0.01)
        mine = {held.pid, current.pid, generation.pid, children[0].pid}
        rows = legacy.clear_callbacks(
            [p for p in found if p.pid in mine], tmp_path / "runtime/generations"
        )
    assert rows == [
        {
            "pid": held.pid,
            "cwd": str(tmp_path),
            "callback": str(old),
            "reason": "old_clear_callback",
        }
    ]


def test_cli_reports_legacy_and_exits_nonzero(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git("-C", repo, "init", "-q")
    old = tmp_path / "old/.agents/ops"
    (old / "lead").mkdir(parents=True)
    (old / "lead/__init__.py").write_text("")
    (old / "lead/sleeper.py").write_text(SLEEP)
    env = _clean_env()
    with started(
        [sys.executable, "-m", "lead.sleeper"],
        cwd=tmp_path,
        env={**env, "PYTHONPATH": str(old)},
    ) as process:
        result = subprocess.run(
            dev_command("ops", "legacy"),
            cwd=repo,
            capture_output=True,
            text=True,
            timeout=120,
        )
    assert result.returncode == 1, result.stderr
    report = json.loads(result.stdout)
    assert report["outcome"] == "legacy_found"
    assert process.pid in {row["pid"] for row in report["processes"]}
    # No Claude session runs in this repo (Codex callbacks are host-wide).
    assert [row for row in report["sessions"] if "worktree" in row] == []
    assert report["stale_worktrees"] == []
    assert isinstance(report["unreadable_processes"], list)
    refused = subprocess.run(
        dev_command("ops", "legacy", "cleanup"),
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert refused.returncode == 2 and "legacy takes no target" in refused.stderr
