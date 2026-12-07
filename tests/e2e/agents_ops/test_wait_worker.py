"""Manual launch -> read-only wait -> durable termination over public CLI.

Reuse the manual reservation seed and runner's admission assertions. The fake
launch uses real process identities and real agent_exec.sh status; socket gates
replace timing guesses. Three representative turns, plus lost-runner, missing
run and timeout cases. No real agents, GitHub writes, GPU, or fixed test sleeps.
Measure cases/setup with --durations=0; keep each case under 5s where possible.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

import pytest

from tests.e2e.agents_ops.test_manual_worker_runs import (
    ENTRY,
    latest,
    manual,
    run,
    state_dir,
    task,
)
from tests.e2e.agents_ops.test_manual_worker_runs import reserved as reserved
from tests.e2e.agents_ops.test_parent_session import ParentEnv
from tests.e2e.agents_ops.test_parent_session import parent_env as parent_env
from tests.support.agents_ops.capacity_admission import REAL_RUNNER
from tests.support.d_capacity import GIB, set_available
from tests.support.time_limit import time_limit
from tests.unit.agents_ops.test_repair_turn import report as repair_report

ROOT = Path(__file__).resolve().parents[3]


def poll_sleep_probe(module: str, function: str) -> str:
    return f"""
import os, socket, time
if os.environ.get("WAIT_PENDING_SOCKET"):
    from parent import {module}
    original_wait = {module}.{function}
    def wait(*args, **kwargs):
        def pause(seconds):
            address = os.environ.pop("WAIT_PENDING_SOCKET", None)
            if address is None:
                time.sleep(seconds)
                return
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
                connection.connect(address)
                connection.sendall(b"pending\\n")
                assert connection.recv(1) == b"C"
        return original_wait(*args, sleep=pause, **kwargs)
    {module}.{function} = wait
"""


WAIT_ENTRY = (
    """
import os, sys
if os.environ.get("WAIT_LAUNCH_GATED"):
    assert sys.stdin.buffer.read(1) == b"S"
"""
    + poll_sleep_probe("worker_wait", "wait_worker")
    + ENTRY
)


def command(runner: Path, *args: str) -> list[str]:
    return [
        sys.executable,
        "-c",
        WAIT_ENTRY,
        str(runner),
        "--repo",
        "o/r",
        "--parent",
        "1",
        *args,
    ]


@contextmanager
def listening(address: Path) -> Iterator[socket.socket]:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
        server.bind(str(address))
        server.listen(4)
        server.settimeout(15)
        yield server


@contextmanager
def connected(server: socket.socket) -> Iterator[socket.socket]:
    connection, _ = server.accept()
    with connection:
        connection.settimeout(15)
        yield connection


def message(connection: socket.socket) -> bytes:
    with connection.makefile("rb") as reader:
        return reader.readline()


@pytest.mark.parametrize("mode", ["initial", "resume", "repair", "initial-interrupted"])
def test_manual_worker_retries_same_delegation_after_runner_refusal(
    reserved: ParentEnv, fake_d_drive: Path, mode: str
) -> None:
    p = reserved
    fake = p.root / "bin/codex"
    shutil.copyfile(Path(__file__).with_name("fake_dispatch_cli.py"), fake)
    fake.chmod(0o700)
    calls = p.root / "runtime-calls.jsonl"
    p.env.update(
        CODEX_HOME=str(p.root / "codex-home"),
        FAKE_DISPATCH_CALLS=str(calls),
        FAKE_PLANNING_FINAL=(
            'PARENT_RESULT {"schema_version":1,"state":"done","wait":null}'
        ),
    )
    args: tuple[str, ...] = ("fixture-run", "--child", "10", "--prompt-file", p.note())
    delegation = task(p)["delegation_id"]
    interrupted = mode == "initial-interrupted"
    resume = mode in {"resume", "repair"}
    if resume:
        manual(p, *args, runner=REAL_RUNNER)
        previous = latest(p)
        session = (previous / "session.json").read_bytes()
        args += (
            "--resume",
            "--restart-evidence-file",
            p.note("終了と再開元を確認した。"),
        )
    else:
        previous = None
        session = None
    if mode == "repair":
        state = p.state()
        state["prs"] = [p.pr(42, 10, branch="codex/worker")]
        state["prs"][0]["labels"] = []
        p.save(state)
        args += ("--repair-id", "ci-attempt-1", "--repair-pr", "42")
        p.env["FAKE_PLANNING_FINAL"] = json.dumps(repair_report())
    previous_runs = task(p)["worker_runs"]
    previous_ended = task(p).get("worker_ended")

    set_available(fake_d_drive, 20 * GIB - 1)
    fault = {"MANUAL_TEST_INTERRUPT": "runner-result"} if interrupted else {}
    rejected = manual(p, *args, runner=REAL_RUNNER, ok=False, **fault)
    assert rejected.returncode == (89 if interrupted else 75), rejected.stderr
    refused_path = next(
        path
        for path in (state_dir(p) / "worker-runs" / delegation).glob("*/result.json")
        if path.parent != previous
    )
    refused = json.loads(refused_path.read_text())
    assert refused["turn_end_reason"] == "capacity_blocked"
    assert refused["agent_spawned"] is False
    if interrupted:
        assert task(p)["manual_followup"]["state"] == "running"
        waited = manual(
            p, "fixture-observe", "--child", "10", runner=REAL_RUNNER, ok=False
        )
        assert waited.returncode == 2
        response = json.loads(waited.stdout)
        assert response["wait_state"] == "launch_rejected"
        assert response["runner_summary"]["exit_code"] == 75
        for _ in range(2):
            manual(p, "status", runner=REAL_RUNNER)
            assert task(p)["worker_runs"] == previous_runs
            (failure,) = task(p)["launch_failures"]
            assert failure["runtime_dir"] == str(refused_path.parent)
            assert task(p)["preflight"]["turns"][-1]["cancelled"]
        assert task(p)["manual_followup"]["run_dir"] is None
        assert task(p)["manual_followup"]["state"] == "needs_parent"
    else:
        observed = json.loads(rejected.stdout)
        assert observed["next_action"] == "retry_same_operation"
        assert observed["log_publication"]["stage"] == "not_started"
    assert task(p)["worker_runs"] == previous_runs
    assert task(p).get("worker_ended") == previous_ended
    if previous is not None:
        assert (previous / "session.json").read_bytes() == session
        waited = manual(
            p,
            "fixture-observe",
            "--child",
            "10",
            "--after-run",
            "none",
            runner=REAL_RUNNER,
        )
        assert json.loads(waited.stdout)["run_dir"] == str(previous)
    assert len(calls.read_text().splitlines() if calls.exists() else []) == int(resume)

    set_available(fake_d_drive, 20 * GIB)
    completed = manual(p, *args, runner=REAL_RUNNER)
    if mode == "repair":
        finished = json.loads(manual(p, *args, runner=REAL_RUNNER).stdout)
        assert finished["launch_state"] == "ended"
        assert json.loads(Path(finished["final_file"]).read_text()) == repair_report()
    else:
        assert json.loads(completed.stdout)["followup"]["state"] == "done"
    assert task(p)["delegation_id"] == delegation
    assert len(task(p)["worker_runs"]) == len(previous_runs) + 1
    assert len(calls.read_text().splitlines()) == 1 + int(resume)
    if previous is not None:
        result = json.loads((latest(p) / "result.json").read_text())
        assert result["previous_run"] == str(previous)
    assert json.loads(refused_path.read_text()) == refused


@dataclass
class Running:
    p: ParentEnv
    process: subprocess.Popen[str]
    connection: socket.socket
    runner: Path
    env: dict[str, str]

    def wait(self, *args: str, **env: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            command(self.runner, "fixture-observe", "--child", "10", *args),
            cwd=self.p.repo,
            env={**self.env, **env},
            text=True,
            capture_output=True,
            timeout=10,
            check=False,
        )


@contextmanager
def running(
    p: ParentEnv,
    mode: str = "initial",
    code: int = 0,
    reason: str = "completed",
    before_record: Callable[[Path, dict[str, str]], None] | None = None,
) -> Iterator[Running]:
    if mode == "resume":
        run(p)
    runner = p.root / "fake-wait-runner"
    runner.write_text(
        f"#!{sys.executable}\nimport sys\nsys.path.insert(0, {str(Path(__file__).parent)!r})\n"
        "from fake_wait_worker_runner import main\nraise SystemExit(main())\n"
    )
    runner.chmod(0o700)
    with tempfile.TemporaryDirectory(prefix="worker-wait-") as short:
        env = {
            **p.env,
            "MANUAL_STATE_DIR": str(state_dir(p)),
            "MANUAL_RUNNER_CALLS": str(p.root / "runner-calls.jsonl"),
            "MANUAL_RUNNER_EXIT": str(code),
            "WAIT_TERMINAL_REASON": reason,
            "WAIT_REAL_RUNNER": str(ROOT / ".agents/ops/lib/agent_exec.sh"),
            "WAIT_RUNNER_SOCKET": str(Path(short) / "runner.sock"),
        }
        with listening(Path(env["WAIT_RUNNER_SOCKET"])) as server:
            process = subprocess.Popen(
                command(
                    runner,
                    "fixture-run",
                    "--child",
                    "10",
                    "--prompt-file",
                    p.note(),
                    *(["--resume"] if mode == "resume" else []),
                    *(["--planning"] if mode == "planning" else []),
                ),
                cwd=p.repo,
                env={**env, "WAIT_LAUNCH_GATED": "1"} if before_record else env,
                text=True,
                stdin=subprocess.PIPE if before_record else subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
            try:
                if before_record:
                    before_record(runner, env)
                    assert process.stdin is not None
                    process.stdin.write("S")
                    process.stdin.flush()
                with connected(server) as connection:
                    assert message(connection) == b"ready\n"
                    yield Running(p, process, connection, runner, env)
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                process.communicate(timeout=10)


@pytest.mark.parametrize(
    ("mode", "code", "reason"),
    [
        ("initial", 0, "completed"),
        ("resume", 7, "runtime_error"),
        ("planning", 143, "stopped"),
    ],
)
def test_wait_uses_latest_run_and_releases_locks_even_with_matching_command_line(
    reserved: ParentEnv, mode: str, code: int, reason: str
) -> None:
    p = reserved
    with running(p, mode, code, reason) as worker:
        current = latest(p)
        with tempfile.TemporaryDirectory(prefix="wait-status-") as short:
            address = Path(short) / "status.sock"
            with listening(address) as server:
                waiter = subprocess.Popen(
                    command(worker.runner, "fixture-observe", "--child", "10"),
                    cwd=p.repo,
                    env={**worker.env, "WAIT_STATUS_SOCKET": str(address)},
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                try:
                    with connected(server) as connection:
                        observed = json.loads(message(connection))
                        assert observed["result"] == "running"
                        assert observed["runner_alive"] is True
                        assert waiter.poll() is None
                        assert (
                            b"delegate --child 10 --resume"
                            in Path(f"/proc/{waiter.pid}/cmdline").read_bytes()
                        )
                        # A real mutation needs both the parent operation and
                        # registry locks, and must finish while wait is paused.
                        if mode == "initial":
                            note = subprocess.run(
                                [
                                    sys.executable,
                                    "-m",
                                    "parent",
                                    "--repo",
                                    "o/r",
                                    "--parent",
                                    "1",
                                    "note",
                                    "--body-file",
                                    p.note("待機中も親の独立作業を記録する。"),
                                ],
                                cwd=p.repo,
                                env=p.env,
                                text=True,
                                capture_output=True,
                                timeout=8,
                                check=False,
                            )
                            assert note.returncode == 0, note.stderr
                        assert "worker_ended" not in task(p)
                        worker.connection.sendall(b"F")
                        launch_out, launch_err = worker.process.communicate(timeout=10)
                        assert worker.process.returncode == code, launch_err
                        connection.sendall(b"C")
                    server.close()  # Subsequent status calls pass the one-shot gate.
                    stdout, stderr = waiter.communicate(timeout=10)
                    assert waiter.returncode == 0, stderr
                finally:
                    if waiter.poll() is None:
                        waiter.kill()
                    waiter.communicate(timeout=10)
        value = json.loads(stdout)
        record = json.loads((current / "result.json").read_text())
        assert value["wait_state"] == "ended"
        assert value["run_id"] == record["run_id"]
        assert value["runner_summary"]["result"] == ("failed" if code else "completed")
        assert value["runner_summary"]["turn_end_reason"] == reason
        assert value["runner_summary"]["exit_code"] == code
        assert all(
            value[k] is True
            for k in (
                "termination_recorded",
                "cleanup_complete",
                "worker_ended_recorded",
            )
        )
        assert (
            value["final_file"]
            == json.loads(launch_out)["final_file"]
            == str(current / "final.md")
        )
        assert value["delegation_id"] == task(p)["delegation_id"]
        assert len(task(p)["worker_runs"]) == (2 if mode == "resume" else 1)


def test_already_ended_returns_without_wait_or_state_writes(
    reserved: ParentEnv,
) -> None:
    p = reserved
    run(p)
    registry = state_dir(p) / "registry.json"
    before = registry.read_bytes()
    gh_calls = p.calls()
    result = manual(
        p,
        "fixture-observe",
        "--child",
        "10",
        "--timeout",
        "2",
        CLAUDE_CODE_SESSION_ID="",
        CODEX_THREAD_ID="",
        CODEX_SESSION_ID="",
        PARENT_FAIL_GET_PATH="user",
    )
    assert json.loads(result.stdout)["wait_state"] == "ended"
    assert registry.read_bytes() == before
    assert p.calls() == gh_calls


def test_wait_reports_when_the_current_run_finishes_without_a_successor(
    reserved: ParentEnv,
) -> None:
    with running(reserved) as worker:
        anchor = latest(reserved)
        waiter = subprocess.Popen(
            command(
                worker.runner,
                "fixture-observe",
                "--child",
                "10",
                "--after-run",
                str(anchor),
                "--timeout",
                "120",
            ),
            cwd=reserved.repo,
            env=worker.env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            assert waiter.stderr is not None
            with time_limit(5):
                before = json.loads(waiter.stderr.readline())["wait_target"]
            assert before["anchor_state"] == "running_recorded"
            assert before["state"] == "successor_unregistered"
            worker.connection.sendall(b"F")
            _, stderr = worker.process.communicate(timeout=10)
            assert worker.process.returncode == 0, stderr
            with time_limit(5):
                after = json.loads(waiter.stderr.readline())["wait_target"]
            assert after["anchor_state"] == "termination_recorded"
            assert after["state"] == "successor_unregistered"
            assert after["after_run"] == str(anchor)
            assert "Omit --after-run" in after["hint"]
            current = worker.wait("--timeout", "2")
            assert current.returncode == 0, current.stderr
            assert json.loads(current.stdout)["run_dir"] == str(anchor)
        finally:
            waiter.terminate()
            waiter.communicate(timeout=5)


def test_no_current_run_requires_explicit_wait_for_first_run(
    reserved: ParentEnv,
) -> None:
    p = reserved
    result = manual(p, "fixture-observe", "--child", "10", ok=False)
    assert result.returncode == 2
    assert "no recorded run" in result.stderr
    result = manual(
        p,
        "fixture-observe",
        "--child",
        "10",
        "--after-run",
        "none",
        "--timeout",
        "0.2",
        ok=False,
    )
    assert result.returncode == 124
    value = json.loads(result.stdout)
    assert value["wait_state"] == "timeout"
    assert value["run_dir"] is None and value["runner_summary"] is None


@pytest.mark.parametrize("mode", ["initial", "resume"])
def test_wait_after_run_starts_before_new_run_is_recorded(
    reserved: ParentEnv, mode: str
) -> None:
    p = reserved
    with (
        tempfile.TemporaryDirectory(prefix="wait-next-") as short,
        ExitStack() as stack,
    ):
        pending_path = Path(short) / "pending.sock"
        status_path = Path(short) / "status.sock"
        pending_server = stack.enter_context(listening(pending_path))
        status_server = stack.enter_context(listening(status_path))
        waiter: subprocess.Popen[str]
        pending: socket.socket
        after_run: str

        def start_waiter(runner: Path, env: dict[str, str]) -> None:
            nonlocal waiter, pending, after_run
            if mode == "resume":
                # The old run is already terminal but the new one is unrecorded.
                previous = json.loads(
                    p.cli("worker-diagnostics", "--child", "10").stdout
                )
                after_run = previous["run_dir"]
                assert previous["termination_confirmed"]
            else:
                assert not task(p).get("worker_runs")
                after_run = "none"
            waiter = stack.enter_context(
                subprocess.Popen(
                    command(
                        runner,
                        "fixture-observe",
                        "--child",
                        "10",
                        "--after-run",
                        after_run,
                    ),
                    cwd=p.repo,
                    env={
                        **env,
                        "WAIT_PENDING_SOCKET": str(pending_path),
                        "WAIT_STATUS_SOCKET": str(status_path),
                    },
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
            )

            def stop_waiter() -> None:
                if waiter.poll() is None:
                    waiter.kill()

            stack.callback(stop_waiter)
            pending = stack.enter_context(connected(pending_server))
            assert message(pending) == b"pending\n"
            assert waiter.poll() is None
            assert waiter.stderr is not None
            with time_limit(5):
                initial = json.loads(waiter.stderr.readline())["wait_target"]
            assert initial["state"] == "successor_unregistered"
            assert initial["after_run"] == after_run
            if mode == "resume":
                assert initial["anchor_state"] == "termination_recorded"

        with running(p, mode, before_record=start_waiter) as worker:
            directory = latest(p)
            assert str(directory) != after_run
            pending.sendall(b"C")
            with connected(status_server) as status:
                observed = json.loads(message(status))
                assert observed["result"] == "running"
                assert observed["run_id"] == directory.name
                assert waiter.poll() is None
                status.sendall(b"C")
            status_server.close()
            worker.connection.sendall(b"F")
            _, stderr = worker.process.communicate(timeout=20)
            assert worker.process.returncode == 0, stderr
            stdout, stderr = waiter.communicate(timeout=15)
            assert waiter.returncode == 0, stderr + stdout
    value = json.loads(stdout)
    assert value["wait_state"] == "ended" and value["run_dir"] == str(directory)
    assert value["runner_summary"]["exit_code"] == 0
    assert value["cleanup_complete"] and value["worker_ended_recorded"]
    assert value["followup"]["state"] == "done"
    assert value["final_file"] == str(directory / "final.md")


@pytest.mark.parametrize("when", ["before_wait", "during_wait"])
def test_killed_runner_is_liveness_unknown_without_rewriting_evidence(
    reserved: ParentEnv, when: str
) -> None:
    p = reserved
    with running(p) as worker:
        current = latest(p)
        record = json.loads((current / "result.json").read_text())
        if when == "before_wait":
            os.kill(record["runner"]["pid"], signal.SIGKILL)
            worker.process.communicate(timeout=10)
            result = worker.wait("--timeout", "5")
        else:
            with tempfile.TemporaryDirectory(prefix="wait-lost-") as short:
                address = Path(short) / "status.sock"
                with listening(address) as server:
                    waiter = subprocess.Popen(
                        command(
                            worker.runner,
                            "fixture-observe",
                            "--child",
                            "10",
                            "--timeout",
                            "5",
                        ),
                        cwd=p.repo,
                        env={**worker.env, "WAIT_STATUS_SOCKET": str(address)},
                        text=True,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                    )
                    try:
                        with connected(server) as connection:
                            assert (
                                json.loads(message(connection))["runner_alive"] is True
                            )
                            os.kill(record["runner"]["pid"], signal.SIGKILL)
                            worker.process.communicate(timeout=10)
                            connection.sendall(b"C")
                        server.close()
                        stdout, stderr = waiter.communicate(timeout=10)
                        result = subprocess.CompletedProcess(
                            waiter.args, waiter.returncode, stdout, stderr
                        )
                    finally:
                        if waiter.poll() is None:
                            waiter.kill()
                        waiter.communicate(timeout=10)
        assert result.returncode == 2, result.stderr
        value = json.loads(result.stdout)
        assert value["wait_state"] == "liveness_unknown"
        assert value["runner_summary"]["result"] == "running"
        assert value["termination_recorded"] is False
        assert value["worker_ended_recorded"] is False
        assert value["final_file"] is None
        assert (
            value["recovery"] == ".agents/skills/parent-session/references/recovery.md"
        )
        assert json.loads((current / "result.json").read_text()) == record


def test_timeout_does_not_stop_worker_or_release_reservation(
    reserved: ParentEnv,
) -> None:
    p = reserved
    with running(p) as worker:
        current = latest(p)
        before = (current / "result.json").read_bytes()
        with tempfile.TemporaryDirectory(prefix="wait-timeout-") as short:
            address = Path(short) / "status.sock"
            with listening(address) as server:
                waiter = subprocess.Popen(
                    command(
                        worker.runner,
                        "fixture-observe",
                        "--child",
                        "10",
                        "--timeout",
                        "2",
                    ),
                    cwd=p.repo,
                    env={**worker.env, "WAIT_STATUS_SOCKET": str(address)},
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                try:
                    with connected(server) as connection:
                        assert json.loads(message(connection))["runner_alive"] is True
                        # Do not acknowledge status: the wait deadline must
                        # also bound a status subprocess that never returns.
                        stdout, stderr = waiter.communicate(timeout=6)
                        assert waiter.returncode == 124, stderr
                        assert connection.recv(1) == b""
                finally:
                    if waiter.poll() is None:
                        waiter.kill()
                    waiter.communicate(timeout=10)
        value = json.loads(stdout)
        assert value["wait_state"] == "timeout" and value["error"] == "wait_timeout"
        assert (current / "result.json").read_bytes() == before
        assert worker.process.poll() is None and "worker_ended" not in task(p)
        worker.connection.sendall(b"F")
        worker.process.communicate(timeout=10)
        assert worker.wait("--timeout", "2").returncode == 0
