"""Receive worker results over the public CLI with socket-controlled runners."""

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
from tests.unit.agents_ops.test_repair_turn import report as repair_report

ROOT = Path(__file__).resolve().parents[3]


def poll_sleep_probe() -> str:
    return """
import os, socket, time
if os.environ.get("WAIT_PENDING_SOCKET"):
    from parent import worker_receipt
    original_receive = worker_receipt.receive
    def receive(*args, **kwargs):
        def pause(seconds):
            address = os.environ.pop("WAIT_PENDING_SOCKET", None)
            if address is None:
                time.sleep(seconds)
                return
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
                connection.connect(address)
                connection.sendall(b"pending\\n")
                assert connection.recv(1) == b"C"
        return original_receive(*args, sleep=pause, **kwargs)
    worker_receipt.receive = receive
"""


WAIT_ENTRY = (
    """
import os, sys
if os.environ.get("WAIT_LAUNCH_GATED"):
    assert sys.stdin.buffer.read(1) == b"S"
"""
    + poll_sleep_probe()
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
            p,
            "receive-worker",
            "--child",
            "10",
            "--timeout",
            "0",
            runner=REAL_RUNNER,
            ok=False,
        )
        assert waited.returncode == 124 and json.loads(waited.stdout)["event"] is None
        assert refused["exit_code"] == 75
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
            "receive-worker",
            "--child",
            "10",
            "--timeout",
            "0",
            runner=REAL_RUNNER,
        )
        assert json.loads(waited.stdout)["event"]["run_dir"] == str(previous)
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

    def receive(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            command(self.runner, "receive-worker", "--child", "10", *args),
            cwd=self.p.repo,
            env=self.env,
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
        p.cli("receive-worker", "--timeout", "0")
    runner = p.root / "fake-wait-runner"
    runner.write_text(
        f"#!{sys.executable}\nimport sys\nsys.path.insert(0, {str(Path(__file__).parent)!r})\n"
        "from fake_receipt_runner import main\nraise SystemExit(main())\n"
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


@contextmanager
def receiving(
    p: ParentEnv, runner: Path, env: dict[str, str]
) -> Iterator[tuple[subprocess.Popen[str], socket.socket]]:
    with tempfile.TemporaryDirectory(prefix="receipt-pending-") as short:
        address = Path(short) / "pending.sock"
        with listening(address) as server:
            waiter = subprocess.Popen(
                command(runner, "receive-worker", "--child", "10", "--timeout", "15"),
                cwd=p.repo,
                env={**env, "WAIT_PENDING_SOCKET": str(address)},
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            try:
                with connected(server) as gate:
                    assert message(gate) == b"pending\n"
                    yield waiter, gate
            finally:
                if waiter.poll() is None:
                    waiter.kill()
                waiter.communicate(timeout=10)


@pytest.mark.parametrize(
    ("mode", "code", "reason"),
    [
        ("initial", 0, "completed"),
        ("resume", 7, "runtime_error"),
        ("planning", 143, "stopped"),
    ],
)
def test_receive_latest_terminal_run_without_holding_mutation_locks(
    reserved: ParentEnv, mode: str, code: int, reason: str
) -> None:
    p = reserved
    with running(p, mode, code, reason) as worker:
        current = latest(p)
        with receiving(p, worker.runner, worker.env) as (waiter, pending):
            assert waiter.poll() is None
            if mode == "initial":
                # This mutation needs the operation and registry locks.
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
                        p.note("結果の待機中に独立した記録を残す。"),
                    ],
                    cwd=p.repo,
                    env=p.env,
                    text=True,
                    capture_output=True,
                    timeout=8,
                )
                assert note.returncode == 0, note.stderr
            assert "worker_ended" not in task(p)
            worker.connection.sendall(b"F")
            _, launch_err = worker.process.communicate(timeout=10)
            assert worker.process.returncode == code, launch_err
            pending.sendall(b"C")
            stdout, stderr = waiter.communicate(timeout=10)
            assert waiter.returncode == 0, stderr

        value = json.loads(stdout)
        event = value["event"]
        record = json.loads((current / "result.json").read_text())
        assert value["status"] == "received"
        assert event["run_dir"] == str(current)
        assert event["result"] == ("runtime_failed" if code else "done")
        assert event["final_report"] == (current / "final.md").read_text()
        assert record["turn_end_reason"] == reason and record["exit_code"] == code
        assert record["cleanup_complete"]
        assert event["delegation_id"] == task(p)["worker_ended"]["delegation_id"]
        assert len(task(p)["worker_runs"]) == (2 if mode == "resume" else 1)


def test_receipt_replay_leaves_registry_and_github_unchanged(
    reserved: ParentEnv,
) -> None:
    p = reserved
    run(p)
    first = json.loads(p.cli("receive-worker", "--timeout", "0").stdout)
    path = state_dir(p) / "registry.json"
    before = path.read_bytes()
    gh_calls = p.calls()
    replay = json.loads(
        p.cli("receive-worker", "--result-id", first["event"]["id"]).stdout
    )
    assert replay["status"] == "already_received" and replay["event"] == first["event"]
    assert path.read_bytes() == before and p.calls() == gh_calls


@pytest.mark.parametrize("mode", ["initial", "resume"])
def test_receive_can_start_before_a_worker_run_is_registered(
    reserved: ParentEnv, mode: str
) -> None:
    p = reserved
    with ExitStack() as stack:
        observation: tuple[subprocess.Popen[str], socket.socket] | None = None

        def before_record(runner: Path, env: dict[str, str]) -> None:
            nonlocal observation
            assert len(task(p)["worker_runs"]) == int(mode == "resume")
            observation = stack.enter_context(receiving(p, runner, env))

        with running(p, mode, before_record=before_record) as worker:
            assert observation is not None
            waiter, pending = observation
            assert waiter.poll() is None
            worker.connection.sendall(b"F")
            _, stderr = worker.process.communicate(timeout=10)
            assert worker.process.returncode == 0, stderr
            pending.sendall(b"C")
            output, stderr = waiter.communicate(timeout=10)
            assert waiter.returncode == 0, stderr
            assert json.loads(output)["event"]["run_dir"] == str(latest(p))


def test_receive_does_not_claim_a_killed_runner_completed(reserved: ParentEnv) -> None:
    p = reserved
    with running(p) as worker:
        directory = latest(p)
        record_path = directory / "result.json"
        before = record_path.read_bytes()
        record = json.loads(before)
        os.kill(record["runner"]["pid"], signal.SIGKILL)
        worker.process.communicate(timeout=10)
        result = worker.receive("--timeout", "0")
        assert result.returncode == 124 and json.loads(result.stdout)["event"] is None
        diagnostics = json.loads(
            manual(
                p,
                "worker-diagnostics",
                "--child",
                "10",
                runner=worker.runner,
                WAIT_REAL_RUNNER=worker.env["WAIT_REAL_RUNNER"],
            ).stdout
        )
        assert diagnostics["termination_confirmed"] is False
        assert record_path.read_bytes() == before and "worker_ended" not in task(p)


def test_receipt_timeout_keeps_worker_running_for_the_next_receive(
    reserved: ParentEnv,
) -> None:
    p = reserved
    with running(p) as worker:
        current = latest(p)
        before = (current / "result.json").read_bytes()
        result = worker.receive("--timeout", "0.05")
        assert result.returncode == 124
        assert json.loads(result.stdout)["status"] == "timeout"
        assert (current / "result.json").read_bytes() == before
        assert worker.process.poll() is None and "worker_ended" not in task(p)
        worker.connection.sendall(b"F")
        _, stderr = worker.process.communicate(timeout=10)
        assert worker.process.returncode == 0, stderr
        finished = worker.receive("--timeout", "2")
        assert finished.returncode == 0, finished.stderr
        assert json.loads(finished.stdout)["event"]["run_dir"] == str(current)
