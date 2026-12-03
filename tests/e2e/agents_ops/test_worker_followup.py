"""Offline CLI contracts for manual workers and their detached controller.

Reuse the real registry, manual runner boundary, and fake GitHub from
test_manual_worker_runs. The fake service launches the production controller
with a readiness socket. Queue evidence uses the published on-disk format.
Socket handshakes exercise the pending and duplicate-launch cases without
fixed sleeps in the tests. Measure setup and cases with --durations=0.
"""

from __future__ import annotations

import importlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

import pytest

from tests.e2e.agents_ops.test_board_doorbell import inbox_socket, wait_received
from tests.e2e.agents_ops.test_human_agreement import delegation_args
from tests.e2e.agents_ops.test_manual_worker_runs import (
    latest,
    manual,
    run,
    state_dir,
    store,
    task,
)
from tests.e2e.agents_ops.test_manual_worker_runs import reserved as reserved
from tests.e2e.agents_ops.test_parent_session import ParentEnv, run_git
from tests.e2e.agents_ops.test_parent_session import parent_env as parent_env
from tests.e2e.agents_ops.test_wait_worker import (
    WAIT_SLEEP_PROBE,
    connected,
    listening,
    message,
    running,
)
from tests.e2e.agents_ops.test_wait_worker import command as wait_command
from tests.support.agents_ops.native_registry import place_registry
from tests.support.agents_ops.runtime_dev import dev_command, dev_source
from tests.support.time_limit import time_limit

HEAD = "a" * 40
DONE = 'PARENT_RESULT {"schema_version":1,"state":"done","wait":null}'
NEEDS_PARENT = (
    "次の基準は人間の回答を待つ。\n\n"
    'PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}'
)
SOURCE = Path(__file__).resolve().parents[3]
FAKE_SERVICE = r"""
import json, os, shlex, socket, subprocess, sys, tempfile, uuid
from pathlib import Path
args = sys.argv[1:]
assert all(flag in args for flag in ("--user", "--collect", "--service-type=notify"))
command = args[args.index("--") + 1:]
# Both services are tl launches: tl --dev <source> <entry> <arguments>.
assert command[1] == "--dev", command
source = Path(command[2])
is_monitor = command[3] == "parent-worker-monitor"
is_local = command[3:5] == ["parent-local-jobs", "_run"]
assert is_monitor or is_local, command
if is_monitor and os.environ.get("FAKE_MONITOR_START_REFUSED"):
    sys.exit("fixture systemd refused the monitor")
if is_monitor and os.environ.get("FAKE_REQUIRE_SERVICE_MONITOR"):
    # Outside its service the monitor refuses before claiming the follow-up.
    rejected = subprocess.run(command, capture_output=True, text=True, timeout=5)
    assert rejected.returncode == 75, rejected.stderr
    assert "requires its configured repository and service socket" in rejected.stderr
root = Path(os.environ["FAKE_SERVICE_ROOT"])
env = dict(os.environ)
working = Path.cwd()
pre, post = [], []
for flag in args:
    if flag.startswith("--setenv=") and "=" in flag.removeprefix("--setenv="):
        name, _, value = flag.removeprefix("--setenv=").partition("=")
        env[name] = value
    elif flag.startswith("--setenv="):
        pass
    elif flag.startswith("--property=WorkingDirectory=-"):
        working = Path(flag.removeprefix("--property=WorkingDirectory=-"))
    elif flag.startswith("--property=WorkingDirectory="):
        working = Path(flag.removeprefix("--property=WorkingDirectory="))
    elif flag.startswith("--property=Exec"):
        name, _, value = flag.removeprefix("--property=").partition("=")
        assert value.startswith(":")
        (pre if name == "ExecStartPre" else post).append(
            shlex.split(value.removeprefix(":"))
        )
for argv in pre:
    subprocess.run(argv, cwd=working if working.exists() else None, check=True)
if is_monitor:
    # Start the instrumented entry with the environment tl --dev would set.
    env["PYTHONPATH"] = os.pathsep.join(
        (str(source / ".agents/ops"), str(source), os.environ["FAKE_SERVICE_HTTP_BOOTSTRAP"])
    )
    env["TL_RUNTIME_ROOT"] = str(source)
    env["FAKE_SERVICE_CLEANUP"] = json.dumps(post)
    env["INVOCATION_ID"] = uuid.uuid4().hex
    with (root / "service-starts.jsonl").open("a") as f:
        f.write(json.dumps({"command": command, "cwd": str(working),
                            "post": post, "invocation": env["INVOCATION_ID"]}) + "\n")
    launch_argv = [
        sys.executable, "-P", str(root / "fake-service-driver.py"),
        sys.executable, "-P", str(root / "fake-service-entry.py"), *command[4:],
    ]
    log_name = "controller.log"
else:
    with (root / "local-service-starts.jsonl").open("a") as f:
        f.write(json.dumps({"command": command, "cwd": str(working), "args": args}) + "\n")
    launch_argv = command
    log_name = "local-service.log"
with tempfile.TemporaryDirectory(prefix="followup-notify-") as short:
    address = str(Path(short) / "notify.sock")
    env["NOTIFY_SOCKET"] = address
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as ready, (root / log_name).open("ab") as log:
        ready.bind(address)
        ready.settimeout(10)
        process = subprocess.Popen(
            launch_argv,
            cwd=working, env=env, start_new_session=True,
            stdin=subprocess.DEVNULL, stdout=log, stderr=log,
        )
        assert ready.recv(1024) == b"READY=1"
"""
FAKE_SERVICE_DRIVER = r"""
import json, os, socket, subprocess, sys

code = subprocess.run(sys.argv[1:], check=False).returncode
env = dict(os.environ)
env.pop("NOTIFY_SOCKET", None)
env["SERVICE_RESULT"] = "signal" if code < 0 else "exit-code" if code else "success"
if address := env.get("FAKE_SERVICE_EXIT_PENDING"):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as channel:
        channel.connect(address)
        channel.sendall(b"exited")
        assert channel.recv(1) == b"C"
for command in json.loads(env["FAKE_SERVICE_CLEANUP"]):
    subprocess.run(command, env=env, check=True)
if address := env.get("FAKE_SERVICE_STOPPED"):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as channel:
        channel.connect(address)
        channel.sendall(b"removed")
"""
FAKE_SERVICE_ENTRY = r"""
import json, os, signal, socket, subprocess, sys
from pathlib import Path
from issues.transport import HTTPClient, HTTPResponse
from parent import manual_workers, worker_monitor

manual_workers.RUNNER = Path(os.environ["FAKE_SERVICE_ROOT"]) / "fake-runner"
worker_monitor.POLL_SECONDS = 0.01
if interrupt := os.environ.get("FAKE_MONITOR_INTERRUPT"):
    from parent import improvement_runtime
    execute = improvement_runtime.execute_manual
    def interrupt_after_runner(*args, **kwargs):
        execution = execute(*args, **kwargs)
        command = args[5].argv
        if interrupt == "completed" or execution.completed.returncode == 75:
            directory = Path(command[command.index("--run-dir") + 1])
            assert execution.spawned and (directory / "result.json").is_file()
            if interrupt == "completed":
                assert (directory / "final.md").is_file()
            os.kill(os.getpid(), signal.SIGKILL)
        return execution
    improvement_runtime.execute_manual = interrupt_after_runner
if code := os.environ.get("FAKE_AUTO_RUNNER_EXIT"):
    os.environ["MANUAL_RUNNER_EXIT"] = code
if os.environ.get("FAKE_AUTO_RUNNER_START_REFUSED"):
    original_popen = subprocess.Popen
    def reject_automatic_start(command, *args, **kwargs):
        if command[:2] == [str(manual_workers.RUNNER), "resume"]:
            raise OSError("fixture rejected automatic Popen")
        return original_popen(command, *args, **kwargs)
    subprocess.Popen = reject_automatic_start
if reason := os.environ.get("FAKE_WORKER_NOTIFIER_REASON"):
    from board import notifiers
    from board.delivery import NotificationResult
    from board.receivers import ReceiverBell
    def refuse_worker_result(env, bell):
        assert isinstance(bell, ReceiverBell) and bell.source == "tennis-worker-result"
        with (Path(os.environ["FAKE_SERVICE_ROOT"]) / "notifier-calls").open("a") as calls:
            calls.write(bell.idempotency_key + "\n")
        return NotificationResult(False, reason, reason != "notification_uncertain")
    notifiers.claude = refuse_worker_result
if address := os.environ.get("FAKE_WORKER_BELL_PENDING"):
    from board import parent_bells
    original_deliver = parent_bells.deliver_result
    def gated_delivery(*args, **kwargs):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as channel:
            channel.connect(address)
            channel.sendall(b"committed")
            assert channel.recv(1) == b"C"
        return original_deliver(*args, **kwargs)
    parent_bells.deliver_result = gated_delivery
def download_log(self, url):
    assert url == "https://ci.invalid/fake-log"
    return HTTPResponse(200, {}, "compile start\nERROR: regression in fixture step")
HTTPClient.download_log = download_log
original = worker_monitor.queue_result
def queue_result(root, job, **kwargs):
    if os.environ.get("FAKE_QUEUE_ELAPSED") and kwargs["missing_completion_since"]:
        kwargs["now"] += 60
    result = original(root, job, **kwargs)
    if result is None and (address := os.environ.pop("FAKE_QUEUE_PENDING", None)):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as channel:
            channel.connect(address)
            channel.sendall(job.encode())
            assert channel.recv(1) == b"C"
    return result
worker_monitor.queue_result = queue_result
original_local = worker_monitor.local_result
def local_result(root, job, **kwargs):
    if os.environ.get("FAKE_LOCAL_ELAPSED") and kwargs["missing_completion_since"]:
        kwargs["now"] += 10
    result = original_local(root, job, **kwargs)
    if result is None and (address := os.environ.get("FAKE_LOCAL_PENDING")):
        target_job = os.environ.get("FAKE_LOCAL_PENDING_JOB")
        if target_job is None or job == target_job:
            os.environ.pop("FAKE_LOCAL_PENDING", None)
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as channel:
                channel.connect(address)
                channel.sendall(job.encode())
                assert channel.recv(1) == b"C"
    return result
worker_monitor.local_result = local_result
original_ci = worker_monitor.ci_result
def ci_result(backend, request, branch, *, root):
    result = original_ci(backend, request, branch, root=root)
    if result is None and (address := os.environ.pop("FAKE_CI_PENDING", None)):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as channel:
            channel.connect(address)
            channel.sendall(request["head"].encode())
            assert channel.recv(1) == b"C"
    return result
worker_monitor.ci_result = ci_result
original_run = manual_workers.run_worker
def run_worker(*args, **kwargs):
    try:
        return original_run(*args, **kwargs)
    except ValueError as exc:
        if "implementation reservation limit reached" in str(exc):
            if address := os.environ.pop("FAKE_CAPACITY_RETRY", None):
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as channel:
                    channel.connect(address)
                    channel.sendall(b"full")
                    assert channel.recv(1) == b"C"
        raise
manual_workers.run_worker = run_worker
if os.environ.get("FAKE_MONITOR_CRASH"):
    def crash(self):
        os.kill(os.getpid(), signal.SIGKILL)
    worker_monitor.Monitor.run = crash
sys.exit(worker_monitor.main())
"""


@pytest.fixture
def service(reserved: ParentEnv) -> ParentEnv:
    p = reserved
    (p.repo / ".venv").symlink_to(sys.prefix, target_is_directory=True)
    shutil.copytree(
        SOURCE / ".agents/ops",
        p.repo / ".agents/ops",
        ignore=shutil.ignore_patterns("__pycache__", "target"),
    )
    place_registry(p.repo)
    for name in (
        "src/__init__.py",
        "src/utils/__init__.py",
        "src/utils/training_queue.py",
    ):
        destination = p.repo / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(SOURCE / name, destination)
    run_git(p.repo, "add", ".agents/ops", "src")
    run_git(p.repo, "commit", "-m", "install operational code on fixture main")
    p.env["PYTHONPATH"] = os.pathsep.join(map(str, (p.repo / ".agents/ops", p.repo)))
    p.env.update(dev_source(p.repo))
    path = p.root / "bin/systemd-run"
    path.write_text(f"#!{sys.executable}\n" + FAKE_SERVICE)
    path.chmod(0o755)
    (p.root / "fake-service-entry.py").write_text(FAKE_SERVICE_ENTRY)
    (p.root / "fake-service-driver.py").write_text(FAKE_SERVICE_DRIVER)
    p.env.update(
        FAKE_SERVICE_ROOT=str(p.root),
        FAKE_SERVICE_HTTP_BOOTSTRAP=str(
            SOURCE / "tests/support/agents_ops/http_bootstrap"
        ),
        TRAINING_QUEUE_DIR=str(p.root / "queue"),
    )
    return p


def waiting(kind: str, **fields: Any) -> str:
    return "報告本文\n\nPARENT_RESULT " + json.dumps(
        {"schema_version": 1, "state": "waiting", "wait": {"kind": kind, **fields}},
        ensure_ascii=False,
    )


def launch(p: ParentEnv, *reports: str, ok: bool = True) -> dict[str, Any]:
    result = run(p, ok=ok, MANUAL_FINAL_SEQUENCE=json.dumps(reports))
    return cast(dict[str, Any], json.loads(result.stdout))


def joined(p: ParentEnv, *, ok: bool = True) -> dict[str, Any]:
    result = manual(p, "wait-worker", "--child", "10", "--timeout", "15", ok=ok)
    assert result.returncode == (0 if ok else 2), result.stderr + result.stdout
    return cast(dict[str, Any], json.loads(result.stdout))


def runner_calls(p: ParentEnv) -> list[list[str]]:
    return [
        json.loads(line)
        for line in (p.root / "runner-calls.jsonl").read_text().splitlines()
    ]


def service_start(p: ParentEnv) -> dict[str, Any]:
    (row,) = (p.root / "service-starts.jsonl").read_text().splitlines()
    return cast(dict[str, Any], json.loads(row))


def worker_calls(p: ParentEnv, child_task: dict[str, Any]) -> list[list[str]]:
    return [
        call
        for call in runner_calls(p)
        if call[call.index("--task-id") + 1] == child_task["delegation_id"]
    ]


def assert_same_worker(p: ParentEnv, count: int) -> None:
    child_task = task(p)
    runs = child_task["worker_runs"]
    calls = worker_calls(p, child_task)
    assert len(runs) == len(calls) == count
    sessions = set()
    for i, (run_entry, args) in enumerate(zip(runs, calls, strict=True)):
        folder = state_dir(p) / run_entry["run_dir"]
        sessions.add(
            json.loads((folder / "result.json").read_text())["runtime"]["session_id"]
        )
        if i:
            assert args[:3] == [
                "resume",
                "--resume-from",
                str(state_dir(p) / runs[i - 1]["run_dir"]),
            ]
    assert len(sessions) == 1


def set_ci(p: ParentEnv, conclusion: str) -> None:
    state = p.state()
    pr = p.pr(123, 10, head=HEAD, branch="codex/worker")
    pr["statusCheckRollup"] = [
        {
            "__typename": "CheckRun",
            "name": "Python",
            "status": "COMPLETED",
            "conclusion": conclusion,
        }
    ]
    pr["labels"] = []
    p.env["MANUAL_PR_AFTER_START"] = json.dumps(pr)
    state["fake_ci_log_ids"] = ["456"]
    state["failed_ci_jobs"] = {
        "123": [
            {
                "id": 456,
                "name": "CPU tests",
                "html_url": "https://github.com/o/r/actions/runs/123/job/456",
                "steps": [{"name": "Test", "conclusion": "failure"}],
                "conclusion": "failure",
            }
        ]
    }
    p.save(state)


def set_job(p: ParentEnv, job: str, status: str, *, code: int = 0) -> None:
    root = Path(p.env["TRAINING_QUEUE_DIR"])
    path = root / status / job
    path.parent.mkdir(parents=True, exist_ok=True)
    if status == "running":
        path.touch()
        return
    initial = root / "running" / job
    if initial.exists():
        initial.rename(path)
    else:
        path.touch()
    stem = job.removesuffix(".job")
    repro = root / "repro" / stem
    repro.mkdir(parents=True, exist_ok=True)
    (repro / "output_dir.txt").write_text(f"outputs/{stem}\n")
    log = root / "logs" / f"{stem}.log"
    log.parent.mkdir(exist_ok=True)
    log.write_text(f"exit_code={code}\n")
    terminal = root / "control/completions" / f"{stem}.json"
    terminal.parent.mkdir(parents=True, exist_ok=True)
    terminal.write_text(
        json.dumps(
            {
                "version": 1,
                "job": job,
                "state": status,
                "time_source": "recorded",
                "retention_started_at_ns": 100,
                "finished_at_ns": 100,
            }
        )
    )


@pytest.mark.parametrize(
    "report", ["成果のみ", waiting("unknown", job_ids=["100_1_a.job"])]
)
def test_run_worker_rejects_invalid_declaration(
    service: ParentEnv, report: str
) -> None:
    p = service
    value = launch(p, report, ok=False)
    assert value["exit_code"] == 2
    assert value["runner_summary"]["result"] == "completed"
    assert "PARENT_RESULT" in value["followup"]["reason"]
    assert not (p.root / "service-starts.jsonl").exists()
    (notice,) = saved_worker_results(p)
    assert (notice["result"], notice["reason"]) == (
        "error",
        "details_in_inspect_worker",
    )
    result = joined(p, ok=False)
    assert result["wait_state"] == "followup_error"
    assert result["worker_result_id"] == notice["id"]


@pytest.mark.parametrize(
    ("conclusion", "follow_on"),
    [("success", False), ("success", True), ("failure", False)],
)
def test_ci_resumes_only_for_failure_or_follow_on_work(
    service: ParentEnv, conclusion: str, follow_on: bool
) -> None:
    p = service
    set_ci(p, conclusion)
    extra = {"next_step": "ドラフトを解除する。"} if follow_on else {}
    launch(
        p, waiting("ci", pr=123, head=HEAD, resume_on_success=follow_on, **extra), DONE
    )
    result = joined(p)
    resumed = follow_on or conclusion == "failure"
    assert result["wait_state"] == "ended"
    assert result["followup"]["state"] == "done"
    assert result["worker_results"]["pending"][0]["result"] == "done"
    assert result["followup"]["auto_resumes"] == int(resumed)
    assert result["followup"]["observation"]["head"] == HEAD
    assert_same_worker(p, 1 + int(resumed))
    assert result["final_file"] == str(latest(p) / "final.md")
    if resumed:
        prompt = (latest(p) / "prompt.md").read_text()
        if follow_on:
            assert "ドラフトを解除する。" in prompt
        else:
            for evidence in (
                "CPU tests",
                '"failed_steps"',
                "ERROR: regression in fixture step",
            ):
                assert evidence in prompt
    assert len((p.root / "service-starts.jsonl").read_text().splitlines()) == 1


def test_ci_resumes_on_pr_conflict_and_finishes_after_new_head_passes(
    service: ParentEnv,
) -> None:
    p = service
    resolved_head = "d" * 40
    pr = p.pr(123, 10, head=HEAD, branch="codex/worker")
    pr.update(
        mergeable=None,
        mergeable_state="unknown",
        statusCheckRollup=[],
        labels=[],
    )
    p.env["MANUAL_PR_AFTER_START"] = json.dumps(pr)
    p.env["MANUAL_PR_UPDATES_SEQUENCE"] = json.dumps(
        {
            "2": {
                "number": 123,
                "head": {**pr["head"], "sha": resolved_head},
                "mergeable": True,
                "mergeable_state": "clean",
                "statusCheckRollup": [
                    {
                        "__typename": "CheckRun",
                        "name": "Python",
                        "status": "COMPLETED",
                        "conclusion": "SUCCESS",
                    }
                ],
            }
        }
    )
    with tempfile.TemporaryDirectory(prefix="ci-conflict-") as short:
        address = Path(short) / "pending.sock"
        p.env["FAKE_CI_PENDING"] = str(address)
        with listening(address) as server:
            launch(
                p,
                waiting("ci", pr=123, head=HEAD, resume_on_success=False),
                waiting("ci", pr=123, head=resolved_head, resume_on_success=False),
            )
            with connected(server) as gate:
                assert gate.recv(1024).decode() == HEAD
                assert len(runner_calls(p)) == 1
                state = p.state()
                state["prs"][0].update(mergeable=False, mergeable_state="dirty")
                p.save(state)
                gate.sendall(b"C")
    result = joined(p)
    assert result["wait_state"] == "ended"
    assert result["followup"]["state"] == "done"
    assert result["followup"]["auto_resumes"] == 1
    assert result["followup"]["observation"] == {
        "kind": "ci",
        "pr": 123,
        "head": resolved_head,
        "status": "success",
        "reasons": [],
    }
    assert_same_worker(p, 2)
    prompt = (latest(p) / "prompt.md").read_text()
    assert "merge conflict" in prompt
    assert "最新のmain" in prompt
    assert "PARENT_RESULT" in prompt
    assert '"pr_conflict"' in prompt
    assert '"dirty"' in prompt
    assert HEAD in prompt
    assert "CIが成功" not in prompt


def test_ci_rejects_stale_head_and_shares_the_review_lease(service: ParentEnv) -> None:
    p = service
    set_ci(p, "success")
    lease = importlib.import_module("lib.ops_review.review_locks").pr_lease
    with lease(state_dir(p), "o/r", 123):
        launch(p, waiting("ci", pr=123, head=HEAD, resume_on_success=False))
        assert "active progression" in joined(p, ok=False)["followup"]["reason"]
    run(
        p,
        "--resume",
        MANUAL_FINAL_SEQUENCE=json.dumps(
            [DONE, waiting("ci", pr=123, head="b" * 40, resume_on_success=False)]
        ),
    )
    assert "reserved HEAD" in joined(p, ok=False)["followup"]["reason"]
    assert not any("check-runs?" in " ".join(call) for call in p.calls())


def test_queue_waits_for_every_job_and_duplicate_controller_cannot_resume(
    service: ParentEnv,
) -> None:
    p = service
    first, second = "100_1_first.job", "101_1_second.job"
    set_job(p, first, "done")
    set_job(p, second, "running")
    with tempfile.TemporaryDirectory(prefix="queue-pending-") as short:
        address = Path(short) / "pending.sock"
        p.env["FAKE_QUEUE_PENDING"] = str(address)
        with listening(address) as server:
            launch(p, waiting("queue", job_ids=[first, second]), DONE)
            with connected(server) as gate:
                assert gate.recv(1024).decode() == second
                assert len(runner_calls(p)) == 1
                started = service_start(p)
                # A duplicate service finds the follow-up claimed before it
                # would signal readiness on this socket.
                subprocess.run(
                    started["command"],
                    cwd=started["cwd"],
                    env={**p.env, "NOTIFY_SOCKET": str(Path(short) / "unused")},
                    check=True,
                    timeout=5,
                )
                assert len(runner_calls(p)) == 1
                status_path = Path(short) / "wait-status.sock"
                with listening(status_path) as status:
                    waiter = subprocess.Popen(
                        wait_command(
                            p.root / "fake-runner",
                            "wait-worker",
                            "--child",
                            "10",
                            "--after-run",
                            "none",
                            "--timeout",
                            "15",
                        ),
                        cwd=p.repo,
                        env={**p.env, "MANUAL_STATUS_SOCKET": str(status_path)},
                        text=True,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                    )
                    try:
                        # The caller has already exited, and the further wait
                        # has pinned the first run before the queue completes.
                        with connected(status) as observed:
                            assert observed.recv(1024).decode() == latest(p).name
                            set_job(p, second, "failed", code=17)
                            gate.sendall(b"C")
                            assert joined(p)["wait_state"] == "ended"
                            observed.sendall(b"C")
                        status.close()
                        out, err = waiter.communicate(timeout=10)
                        assert waiter.returncode == 0, err
                    except TimeoutError:
                        if waiter.poll() is not None:
                            out, err = waiter.communicate(timeout=1)
                            pytest.fail(out + err)
                        raise
                    finally:
                        if waiter.poll() is None:
                            waiter.kill()
                            waiter.communicate(timeout=10)
    result = json.loads(out)
    assert result["followup"]["auto_resumes"] == 1
    assert result["followup"]["state"] == "done"
    assert_same_worker(p, 2)
    assert result["final_file"] == str(latest(p) / "final.md")
    observed = result["followup"]["observation"]["jobs"]
    assert [(j["job_id"], j["state"], j["exit_code"]) for j in observed] == [
        (first, "done", 0),
        (second, "failed", 17),
    ]
    prompt = (latest(p) / "prompt.md").read_text()
    assert "outputs/100_1_first" in prompt and "outputs/101_1_second" in prompt

    first_run = state_dir(p) / task(p)["worker_runs"][0]["run_dir"]
    second_run = latest(p)
    failed = json.loads(
        run(p, "--resume", ok=False, MANUAL_PREFLIGHT_FAILURE="1").stdout
    )
    p.cli("cancel-worker-launch", "--child", "10", "--run-dir", failed["run_dir"])
    assert task(p)["manual_followup"]["run_dirs"] == []
    assert joined(p)["followup"]["id"] == result["followup"]["id"]
    run(p, "--resume")
    assert latest(p) != second_run
    for anchor in ("none", str(first_run)):
        original = json.loads(
            manual(p, "wait-worker", "--child", "10", "--after-run", anchor).stdout
        )
        assert original["run_dir"] == str(second_run)
        assert original["followup"] == result["followup"]


@pytest.mark.parametrize(
    ("repeated", "count", "reason"),
    [(False, 11, "automatic_resume_limit"), (True, 2, "event_already_consumed")],
)
def test_queue_deduplicates_events_and_stops_at_the_resume_limit(
    service: ParentEnv, repeated: bool, count: int, reason: str
) -> None:
    p = service
    jobs = [f"{i}_1_run.job" for i in range(100, 100 + count)]
    p.env["TRAINING_QUEUE_DIR"] = str(p.repo / ".training_queue")
    for job in jobs:
        set_job(p, job, "done")
    del p.env["TRAINING_QUEUE_DIR"]
    reports = [waiting("queue", job_ids=[job]) for job in jobs]
    if repeated:
        reports[1] = reports[0]
    with tempfile.TemporaryDirectory(prefix="queue-limit-") as short:
        stopped = Path(short) / "stopped.sock"
        p.env["FAKE_SERVICE_STOPPED"] = str(stopped)
        with listening(stopped) as cleanup:
            # The cap case runs ten child launches. Wait for the controller's
            # exit notification, with a timeout to detect a hung controller.
            cleanup.settimeout(40)
            launch(p, *reports)
            with connected(cleanup) as notice:
                assert notice.recv(1024) == b"removed"
    result = joined(p)["followup"]
    assert result["state"] == "needs_parent"
    assert result["reason"] == reason
    assert result["auto_resumes"] == count - 1
    assert_same_worker(p, count)

    if not repeated:
        # The limit left the last event unconsumed. A manual resume can wait
        # for it again, while a previously consumed event still stops the chain.
        with monitor_exit(p):
            resumed = json.loads(
                run(
                    p,
                    "--resume",
                    MANUAL_FINAL_SEQUENCE=json.dumps([*reports, reports[-1], reports[0]]),
                ).stdout
            )
        result = joined(p)["followup"]
        assert result["reason"] == "event_already_consumed"
        assert result["auto_resumes"] == 1
        assert resumed["followup"]["auto_resumes"] == 0
        assert_same_worker(p, count + 2)


def test_queue_rejects_unknown_job_instead_of_waiting_forever(
    service: ParentEnv,
) -> None:
    p = service
    launch(p, waiting("queue", job_ids=["100_1_unregistered.job"]))
    result = joined(p, ok=False)["followup"]
    assert "unknown training-queue job_id" in result["reason"]
    assert result["auto_resumes"] == 0
    assert_same_worker(p, 1)


def test_queue_missing_completion_is_returned_by_wait_worker(
    service: ParentEnv,
) -> None:
    p = service
    job = "100_1_unpublished.job"
    root = Path(p.env["TRAINING_QUEUE_DIR"])
    (root / "failed").mkdir(parents=True)
    (root / "failed" / job).touch()
    p.env["FAKE_QUEUE_ELAPSED"] = "1"
    launch(p, waiting("queue", job_ids=[job]))
    result = joined(p, ok=False)["followup"]
    assert result["state"] == "error"
    assert result["reason"] == f"missing training-queue completion record for {job}"
    assert_same_worker(p, 1)


def test_auto_resume_retries_after_another_worker_releases_the_only_slot(
    service: ParentEnv,
) -> None:
    p = service
    p.cli(
        "configure-delegation",
        "--max-parallel-children",
        "1",
        "--reason-file",
        p.note(),
    )
    job = "100_1_slot.job"
    set_job(p, job, "running")
    with tempfile.TemporaryDirectory(prefix="queue-capacity-") as short:
        pending, busy, retry = (
            Path(short) / name for name in ("pending.sock", "busy.sock", "retry.sock")
        )
        p.env.update(FAKE_QUEUE_PENDING=str(pending), FAKE_CAPACITY_RETRY=str(retry))
        with listening(pending) as pending_server, listening(retry) as retry_server:
            launch(p, waiting("queue", job_ids=[job]), DONE)
            with connected(pending_server) as queue:
                assert queue.recv(1024).decode() == job
                p.child("other")
                p.cli(*delegation_args(p.worktree("other"), child=11))
                runner = p.root / "busy-runner"
                runner.write_text(
                    f"#!{sys.executable}\n"
                    "import os, socket, sys\n"
                    "if sys.argv[1] != 'status':\n"
                    "    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as gate:\n"
                    "        gate.connect(os.environ['OTHER_RUNNER_SOCKET'])\n"
                    "        gate.sendall(b'started')\n"
                    "        assert gate.recv(1) == b'C'\n"
                    f"runner = {str(p.root / 'fake-runner')!r}\n"
                    "os.execv(runner, [runner, *sys.argv[1:]])\n"
                )
                runner.chmod(0o700)
                with (
                    listening(busy) as busy_server,
                    subprocess.Popen(
                        wait_command(
                            runner,
                            "run-worker",
                            "--child",
                            "11",
                            "--prompt-file",
                            p.note(),
                        ),
                        cwd=p.repo,
                        env={
                            **p.env,
                            "OTHER_RUNNER_SOCKET": str(busy),
                            "MANUAL_STATE_DIR": str(state_dir(p)),
                            "MANUAL_RUNNER_CALLS": str(p.root / "runner-calls.jsonl"),
                        },
                        text=True,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        start_new_session=True,
                    ) as other,
                ):
                    try:
                        with connected(busy_server) as worker:
                            assert worker.recv(1024) == b"started"
                            set_job(p, job, "done")
                            queue.sendall(b"C")
                            with connected(retry_server) as full:
                                assert full.recv(1024) == b"full"
                                saved = task(p)["manual_followup"]
                                assert saved["state"] == "resuming"
                                assert saved["observation"]["jobs"][0]["job_id"] == job
                                assert not saved["resumptions"]
                                assert_same_worker(p, 1)
                                with subprocess.Popen(
                                    wait_command(
                                        p.root / "fake-runner",
                                        "wait-worker",
                                        "--child",
                                        "10",
                                        "--after-run",
                                        saved["run_dir"],
                                        "--timeout",
                                        "30",
                                    ),
                                    cwd=p.repo,
                                    env=p.env,
                                    text=True,
                                    stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE,
                                ) as waiter:
                                    try:
                                        assert waiter.stderr is not None
                                        with time_limit(5):
                                            wait_target = json.loads(
                                                waiter.stderr.readline()
                                            )["wait_target"]
                                        continuing = waiter.poll() is None
                                        worker.sendall(b"C")
                                        out, err = other.communicate(timeout=10)
                                        assert other.returncode == 0, out + err
                                        full.sendall(b"C")
                                        out, err = waiter.communicate(timeout=12)
                                        assert waiter.returncode == 0, out + err
                                        waited = json.loads(out)
                                    finally:
                                        if waiter.poll() is None:
                                            waiter.kill()
                                assert continuing
                                assert wait_target["state"] == "successor_resuming"
                                assert "hint" not in wait_target
                                assert waited["wait_state"] == "ended"
                                assert waited["followup"]["auto_resumes"] == 1
                    finally:
                        if other.poll() is None:
                            os.killpg(other.pid, signal.SIGTERM)
    result = joined(p)["followup"]
    assert result["state"] == "done" and result["auto_resumes"] == 1
    assert_same_worker(p, 2)


def test_auto_resume_records_admission_refusal_for_parent(
    service: ParentEnv,
) -> None:
    p = service
    job = "100_1_admission.job"
    set_job(p, job, "running")
    with tempfile.TemporaryDirectory(prefix="queue-admission-") as short:
        pending = Path(short) / "pending.sock"
        p.env["FAKE_QUEUE_PENDING"] = str(pending)
        with listening(pending) as server:
            launch(p, waiting("queue", job_ids=[job]))
            with connected(server) as gate:
                assert gate.recv(1024).decode() == job
                remote = p.state()
                remote["prs"] = [p.pr(123, 10, branch="codex/another")]
                p.save(remote)
                set_job(p, job, "done")
                gate.sendall(b"C")
    result = joined(p)
    followup = result["followup"]
    assert followup["state"] == "needs_parent"
    assert "continuation requires a unique open or merged PR" in followup["reason"]
    assert followup["auto_resumes"] == 0
    assert followup["observation"]["jobs"][0]["job_id"] == job
    (notice,) = result["worker_results"]["pending"]
    assert (notice["result"], notice["reason"]) == (
        "needs_parent",
        "automatic_resume_refused",
    )
    assert_same_worker(p, 1)


def test_rejected_automatic_spawn_can_wait_for_the_same_event_after_manual_resume(
    service: ParentEnv,
) -> None:
    p = service
    job = "100_1_spawn-refused.job"
    set_job(p, job, "done")
    report = waiting("queue", job_ids=[job])
    p.env["FAKE_AUTO_RUNNER_START_REFUSED"] = "1"
    with monitor_exit(p):
        launch(p, report)

    source = latest(p)
    followup = joined(p)["followup"]
    assert followup["state"] == "needs_parent"
    assert (
        followup["reason"] == "rejected_before_start: fixture rejected automatic Popen"
    )
    current = task(p)
    (failure,) = current["launch_failures"]
    assert failure["exit_code"] == 127
    assert current["preflight"]["turns"][-1]["cancelled"] is True
    assert_same_worker(p, 1)
    assert followup["auto_resumes"] == 0
    assert current["manual_followup"]["resumptions"] == []
    assert current["manual_followup"]["run_dirs"] == [str(source)]

    p.env.pop("FAKE_AUTO_RUNNER_START_REFUSED")
    with monitor_exit(p):
        run(p, "--resume", MANUAL_FINAL_SEQUENCE=json.dumps([report, report, DONE]))
    followup = joined(p)["followup"]
    assert (followup["state"], followup["auto_resumes"]) == ("done", 1)
    assert_same_worker(p, 3)


def test_queue_monitor_runs_its_launch_source_while_main_moves(
    service: ParentEnv,
) -> None:
    p = service
    # Like a generation, the launch source is a frozen tree apart from the
    # configured checkout; the service never reloads code from the checkout.
    frozen = p.root / "frozen"
    for name in (".agents/ops", "src"):
        shutil.copytree(
            p.repo / name, frozen / name, ignore=shutil.ignore_patterns("__pycache__")
        )
    place_registry(frozen)
    p.env["PYTHONPATH"] = os.pathsep.join(map(str, (frozen / ".agents/ops", frozen)))
    p.env.update(dev_source(frozen, repo=p.repo))
    job = "100_1_pin.job"
    set_job(p, job, "running")
    head = run_git(p.repo, "rev-parse", "HEAD")
    relative = ".agents/ops/parent/worker_prompt.md"
    marker = "更新後のmainだけにある追加指示。"
    with tempfile.TemporaryDirectory(prefix="queue-pin-") as short:
        pending, stopped = Path(short) / "pending.sock", Path(short) / "stopped.sock"
        p.env.update(
            FAKE_QUEUE_PENDING=str(pending),
            FAKE_SERVICE_STOPPED=str(stopped),
            FAKE_REQUIRE_SERVICE_MONITOR="1",
        )
        with listening(pending) as server, listening(stopped) as cleanup:
            launch(p, waiting("queue", job_ids=[job]), DONE)
            with connected(server) as gate:
                assert gate.recv(1024).decode() == job
                started = service_start(p)
                assert started["command"][1:4] == [
                    "--dev",
                    str(frozen),
                    "parent-worker-monitor",
                ]
                assert Path(started["cwd"]) == p.repo
                with (p.repo / relative).open("a", encoding="utf-8") as source:
                    source.write(f"\n{marker}\n")
                run_git(p.repo, "add", relative)
                run_git(p.repo, "commit", "-m", "update monitor source on main")
                assert run_git(p.repo, "rev-parse", "HEAD") != head
                set_job(p, job, "done")
                gate.sendall(b"C")
            assert joined(p)["followup"]["state"] == "done"
            assert_same_worker(p, 2)
            assert marker not in (latest(p) / "prompt.md").read_text()
            with connected(cleanup) as notice:
                assert notice.recv(1024) == b"removed"


def test_git_sync_runs_during_native_wait_worker_and_queue_completion_is_received(
    service: ParentEnv,
) -> None:
    p = service
    # Keep the production CLI bootstrap and wait loop. Replace only the runner
    # subprocess and the first poll delay so the updater can run on a signal.
    ops = p.repo / ".agents/ops"
    impl = ops / "parent/cli_impl.py"
    with impl.open("a", encoding="utf-8") as source:
        source.write(
            "\nfrom . import manual_workers as _test_manual_workers\n"
            f"_test_manual_workers.RUNNER = Path({str(p.root / 'fake-runner')!r})\n"
            + WAIT_SLEEP_PROBE
        )
    run_git(p.repo, "add", str(impl))
    run_git(p.repo, "commit", "-m", "install waiter probe")
    origin = p.root / "origin.git"
    run_git(p.repo, "clone", "--bare", ".", str(origin))
    run_git(p.repo, "remote", "add", "origin", str(origin))
    systemctl = p.root / "bin/systemctl"
    systemctl.write_text("#!/bin/sh\nexit 99\n")
    systemctl.chmod(0o700)

    job = "100_1_sync.job"
    set_job(p, job, "running")
    with tempfile.TemporaryDirectory(prefix="queue-sync-") as short:
        queue, waiter, stopped = (
            Path(short) / name for name in ("queue.sock", "wait.sock", "stopped.sock")
        )
        p.env.update(FAKE_QUEUE_PENDING=str(queue), FAKE_SERVICE_STOPPED=str(stopped))
        with (
            listening(queue) as pending,
            listening(waiter) as polling,
            listening(stopped) as cleanup,
        ):
            launch(p, waiting("queue", job_ids=[job]), DONE)
            with (
                connected(pending) as monitor,
                subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "parent",
                        "--repo",
                        "o/r",
                        "--parent",
                        "1",
                        "wait-worker",
                        "--child",
                        "10",
                        "--timeout",
                        "15",
                    ],
                    cwd=p.repo,
                    env={**p.env, "WAIT_PENDING_SOCKET": str(waiter)},
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                ) as process,
            ):
                try:
                    assert monitor.recv(1024).decode() == job
                    with connected(polling) as delay:
                        assert delay.recv(1024) == b"pending\n"
                        result = subprocess.run(
                            dev_command(
                                "git-sync", "--repo", str(p.repo), source=p.repo
                            ),
                            cwd=p.repo,
                            env=p.env,
                            capture_output=True,
                            text=True,
                            timeout=10,
                            check=True,
                        )
                        assert json.loads(result.stdout)["outcome"] == "unchanged"
                        record = json.loads(result.stderr.splitlines()[-1])
                        assert record["reason"] == "already_current"
                        assert process.poll() is None
                        set_job(p, job, "done")
                        monitor.sendall(b"C")
                        with connected(cleanup) as notice:
                            assert notice.recv(1024) == b"removed"
                        delay.sendall(b"C")
                    stdout, stderr = process.communicate(timeout=10)
                finally:
                    if process.poll() is None:
                        process.kill()
    assert process.returncode == 0, stderr
    result = json.loads(stdout)
    assert result["wait_state"] == "ended"
    assert result["followup"]["observation"]["jobs"][0]["job_id"] == job
    assert result["followup"]["observation"]["jobs"][0]["state"] == "done"


def _start_local(
    p: ParentEnv, name: str, *cmd: str, env_override: dict[str, str] | None = None
) -> dict[str, Any]:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "parent.local_jobs",
            "start",
            "--name",
            name,
            "--cpu-slots",
            "1",
            "--memory-mib",
            "256",
            "--",
            *cmd,
        ],
        cwd=p.repo,
        env={
            **p.env,
            "TL_LOCAL_RESOURCE_TEST_DIR": str(p.root / "resource-pool"),
            **(env_override or {}),
        },
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    )
    return cast(dict[str, Any], json.loads(proc.stdout))


@contextmanager
def monitor_exit(p: ParentEnv) -> Iterator[Path]:
    with tempfile.TemporaryDirectory(prefix="worker-result-") as short:
        root = Path(short)
        address = root / "exited.sock"
        p.env["FAKE_SERVICE_STOPPED"] = str(address)
        with listening(address) as server:
            yield root
            with connected(server) as exited:
                assert exited.recv(1024) == b"removed"


def bind_receiver(p: ParentEnv, path: Path) -> None:
    receivers = importlib.import_module("board.receivers")
    config = p.root / "claude-settings"
    config.mkdir(exist_ok=True)
    (config / "settings.json").write_text('{"crossSessionInbound":"accept"}')
    receivers.capture_claude(
        {
            **p.env,
            "CLAUDE_CONFIG_DIR": str(config),
            "CLAUDE_CODE_MESSAGING_SOCKET": str(path),
            "CLAUDE_CODE_MESSAGING_TOKEN": "fixture-receiver-secret",
        },
        "startup",
        receivers.process(os.getpid()),
    )


def saved_worker_results(p: ParentEnv) -> list[dict[str, Any]]:
    row = store(p).read_record("o/r#1")
    return list(row.get("worker_result_notifications", {}).values())


@pytest.mark.parametrize(
    ("checkpoint", "delivery_state", "bell_count"),
    [
        ("runner-result", "notified", 1),
        ("waiting", "notified", 1),
        ("before-attempt", "notified", 1),
        ("after-claim", "notification_uncertain", 0),
        ("after-send", "notification_uncertain", 1),
    ],
)
def test_interrupted_manual_turn_recovers_once(
    service: ParentEnv, checkpoint: str, delivery_state: str, bell_count: int
) -> None:
    p = service
    queue_id = "100_1_live_job.job"
    declaration = None
    if checkpoint == "waiting":
        set_job(p, queue_id, "running")
        declaration = waiting("queue", job_ids=[queue_id])
    with inbox_socket() as (path, messages, condition):
        bind_receiver(p, path)
        interrupted = run(
            p,
            ok=False,
            MANUAL_TEST_INTERRUPT=checkpoint,
            MANUAL_FINAL_SEQUENCE=json.dumps([declaration or DONE]),
        )
        assert interrupted.returncode == 89, interrupted.stderr
        before = saved_worker_results(p)
        if checkpoint == "runner-result":
            assert task(p)["manual_followup"]["state"] == "running"
            assert before == []
            # A terminal JSON record is insufficient while a descendant lives.
            value = json.loads(manual(p, "status", MANUAL_AGENT_ALIVE="1").stdout)
            assert value["worker_results"]["count"] == 0
            assert "worker_ended" not in task(p)
        elif checkpoint == "waiting":
            assert before == []
            registry = store(p)
            with registry.locked():
                followup = registry.parents["o/r#1"]["tasks"]["10"]["manual_followup"]
                assert followup["state"] == "waiting"
                event_key = importlib.import_module("parent.worker_followup").event_key
                consumed = event_key(followup["wait"])
                followup["resumptions"].append(consumed)
                registry.save()
        else:
            (notice,) = before
            assert notice["delivery"]["state"] == (
                "pending"
                if checkpoint == "before-attempt"
                else "notification_uncertain"
            )
        ids = []
        for _ in range(2):
            status = json.loads(manual(p, "status").stdout)["worker_results"]
            (result,) = status["pending"]
            ids.append(result["id"])
            assert result["delivery"]["state"] == delivery_state
        (saved,) = saved_worker_results(p)
        assert ids == [saved["id"]] * 2 and not saved["acknowledged"]
        assert not before or before[0]["id"] == saved["id"]
        if declaration is not None:
            followup = task(p)["manual_followup"]
            assert followup["state"] == "needs_parent"
            assert followup["reason"] == "followup_controller_lost"
            assert followup["wait"] == json.loads(declaration.split(" ", 1)[1])["wait"]
            assert followup["resumptions"] == [consumed]
            assert (Path(p.env["TRAINING_QUEUE_DIR"]) / "running" / queue_id).is_file()
        else:
            assert task(p)["manual_followup"]["state"] == "done"
        assert task(p)["worker_ended"]["delegation_id"] == task(p)["delegation_id"]
        assert len(runner_calls(p)) == 1
        assert not (p.root / "service-starts.jsonl").exists()
        if bell_count:
            wait_received(messages, condition)
    assert [message[1]["msg_id"] for message in messages] == [saved["id"]] * bell_count


@pytest.mark.parametrize("handoff", [False, True], ids=["same-owner", "successor"])
def test_receiver_restoration_replays_the_unsent_result_once(
    service: ParentEnv, handoff: bool
) -> None:
    p = service
    run(p, MANUAL_FINAL_SEQUENCE=json.dumps([DONE]))
    (saved,) = saved_worker_results(p)
    assert saved["delivery"]["state"] == "route_unavailable"
    assert saved["delivery"]["retryable"] is True
    identifier = saved["id"]
    receiver: dict[str, str] = {}
    if handoff:
        receiver["CLAUDE_CODE_SESSION_ID"] = "fixture-successor"
        note = p.note("終了結果を次の担当へ引き継ぐ。")
        p.cli("handoff", "--note-file", note)
        assert "worker_results" not in json.loads(p.cli("status").stdout)
        p.cli("handoff", "--accept", "--note-file", note, extra=receiver)
        assert p.cli("ack-worker-result", "--id", identifier, ok=False).returncode == 2
    lifecycle = importlib.import_module("board.lifecycle")
    with inbox_socket() as (path, messages, condition):
        # Establish a new connection epoch before invoking the shared callback
        # used by Claude startup/resume and Codex terminal resume.
        p.env.update(receiver)
        bind_receiver(p, path)
        for _ in range(2):
            lifecycle.deliver_held(p.env)
        wait_received(messages, condition)
        status = json.loads(p.cli("status").stdout)["worker_results"]
        assert [notice["id"] for notice in status["pending"]] == [identifier]
        assert status["pending"][0]["delivery"]["state"] == "notified"
    assert [message[1]["msg_id"] for message in messages] == [identifier]


def test_successor_recovers_the_predecessors_abandoned_turn(service: ParentEnv) -> None:
    p = service
    abandoned = run(
        p,
        ok=False,
        MANUAL_TEST_INTERRUPT="runner-result",
        MANUAL_FINAL_SEQUENCE=json.dumps([DONE]),
    )
    assert abandoned.returncode == 89
    predecessor = task(p)["manual_followup"]
    assert predecessor["state"] == "running" and saved_worker_results(p) == []
    note = p.note("確定処理が残ったターンを次の担当へ引き継ぐ。")
    p.cli("handoff", "--note-file", note)
    receiver = {"CLAUDE_CODE_SESSION_ID": "fixture-successor"}
    p.cli("handoff", "--accept", "--note-file", note, extra=receiver)
    assert "worker_results" not in json.loads(p.cli("status").stdout)
    (saved,) = saved_worker_results(p)
    assert saved["generation"] == predecessor["generation"]
    lifecycle = importlib.import_module("board.lifecycle")
    with inbox_socket() as (path, messages, condition):
        p.env.update(receiver)
        bind_receiver(p, path)
        for _ in range(2):
            lifecycle.deliver_held(p.env)
        wait_received(messages, condition)
    assert [message[1]["msg_id"] for message in messages] == [saved["id"]]
    assert task(p)["manual_followup"]["state"] == "done"
    assert len(runner_calls(p)) == 1
    result = json.loads(p.cli("inspect-worker", "--child", "10").stdout)
    assert result["worker_result_id"] == saved["id"]


def test_wait_cannot_acknowledge_after_handoff_to_the_same_session(
    reserved: ParentEnv,
) -> None:
    p = reserved
    run(p, MANUAL_FINAL_SEQUENCE=json.dumps([DONE]))
    (saved,) = saved_worker_results(p)
    with tempfile.TemporaryDirectory(prefix="worker-ack-") as short:
        address = Path(short) / "ack.sock"
        with (
            listening(address) as server,
            subprocess.Popen(
                wait_command(p.root / "fake-runner", "wait-worker", "--child", "10"),
                cwd=p.repo,
                env={**p.env, "MANUAL_ACK_SOCKET": str(address)},
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            ) as waiter,
        ):
            try:
                with connected(server) as gate:
                    assert gate.recv(1024) == b"observed"
                    note = p.note("同じ会話で担当を引き継ぐ。")
                    p.cli("handoff", "--note-file", note)
                    p.cli("handoff", "--accept", "--note-file", note)
                    current = store(p).read_record("o/r#1")
                    assert (
                        current["session"]
                        == f"claude:{p.env['CLAUDE_CODE_SESSION_ID']}"
                    )
                    assert current["generation"] == saved["generation"] + 1
                    gate.sendall(b"C")
                out, err = waiter.communicate(timeout=10)
                assert waiter.returncode == 0, out + err
                waited = json.loads(out)
                assert waited["worker_result_id"] == saved["id"]
                assert waited["worker_result_generation"] == saved["generation"]
            finally:
                if waiter.poll() is None:
                    waiter.kill()
    (pending,) = json.loads(p.cli("status").stdout)["worker_results"]["pending"]
    assert pending["id"] == saved["id"]
    assert joined(p)["worker_result_id"] == saved["id"]
    assert saved_worker_results(p)[0]["acknowledged"]


def add_unrelated_series_result(p: ParentEnv) -> str:
    """Seed an unhandled result from another series after an ambiguous send."""
    parent_bells = importlib.import_module("board.parent_bells")
    notifications = importlib.import_module("parent.worker_notifications")
    registry = store(p)
    with registry.locked():
        row = registry.parents["o/r#1"]
        source = row["tasks"]["10"]["manual_followup"]
        run = Path(source["run_dir"]).with_name("b" * 32)
        receipt = notifications.record(
            row, {**source, "id": "a" * 32, "run_dir": str(run)}, 10, "primary"
        )
        assert receipt is not None
        receipt["delivery"] = {
            **parent_bells.delivery(
                "notification_uncertain",
                receipt["delivery"]["engine"],
                receipt["finished_at"],
            ),
            "retryable": False,
        }
        registry.save()
    return str(receipt["id"])


def change_assignment(p: ParentEnv, *, same_session: bool = False) -> None:
    registry = store(p)
    with registry.operation("o/r#1"), registry.ownership(), registry.locked():
        row = registry.parents["o/r#1"]
        row["generation"] += 1
        if not same_session:
            p.env["CLAUDE_CODE_SESSION_ID"] = "fixture-successor"
            row["session"] = "claude:fixture-successor"
        registry.save()


@pytest.mark.parametrize(
    ("report", "exit_code", "state"),
    [(DONE, 0, "done"), (NEEDS_PARENT, 0, "needs_parent"), (DONE, 7, "runtime_failed")],
    ids=["done", "needs-parent", "runtime-failed"],
)
def test_manual_result_notifies_without_wait_and_wait_acknowledges_it(
    service: ParentEnv, report: str, exit_code: int, state: str
) -> None:
    p = service
    with inbox_socket() as (path, messages, condition):
        bind_receiver(p, path)
        result = run(
            p,
            ok=exit_code == 0,
            MANUAL_FINAL_SEQUENCE=json.dumps([report]),
            MANUAL_RUNNER_EXIT=str(exit_code),
        )
        assert result.returncode == exit_code
        assert json.loads(result.stdout)["followup"]["state"] == state
        assert not (p.root / "service-starts.jsonl").exists()

        status = json.loads(p.cli("status").stdout)["worker_results"]
        assert status["count"] == 1
        (notice,) = status["pending"]
        assert (notice["result"], notice["delivery"]["state"]) == (state, "notified")
        wait_received(messages, condition)
        assert messages[0][1]["msg_id"] == notice["id"]

        waited = joined(p)
        assert (waited["run_dir"], waited["worker_result_id"]) == (
            str(latest(p)),
            notice["id"],
        )
        (saved,) = saved_worker_results(p)
        assert saved["acknowledged"]
    assert len(messages) == 1


def test_stop_records_and_acknowledges_one_result_while_run_worker_finishes(
    reserved: ParentEnv,
) -> None:
    p = reserved
    stop_args = ("stop-worker", "--child", "10", "--spec", p.spec({}))
    with inbox_socket() as (path, messages, condition):
        bind_receiver(p, path)
        address = path.with_name("stop.sock")
        with (
            running(p, code=143, reason="stopped") as worker,
            listening(address) as server,
        ):
            source = latest(p)
            with subprocess.Popen(
                wait_command(worker.runner, *stop_args),
                cwd=p.repo,
                env={**worker.env, "WAIT_STATUS_SOCKET": str(address)},
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            ) as stopping:
                try:
                    with connected(server) as stop:
                        assert message(stop) == b"stop\n"
                        followup = task(p)["manual_followup"]
                        assert followup["state"] == "running" and followup["wait"] is None
                        assert saved_worker_results(p) == []
                        # stop-worker owns the operation lock. Let the launcher
                        # save cleanup and reach its competing finalization.
                        worker.connection.sendall(b"F")
                        assert worker.connection.recv(1) == b""
                        stop.sendall(b"C")
                    stop_out, stop_err = stopping.communicate(timeout=10)
                    assert stopping.returncode == 0, stop_err
                finally:
                    if stopping.poll() is None:
                        stopping.kill()
                        stopping.communicate(timeout=10)
            run_out, run_err = worker.process.communicate(timeout=10)
            assert worker.process.returncode == 143, run_err

        stopped = json.loads(stop_out)
        assert stopped["termination_confirmed"] and stopped["run_dir"] == str(source)
        assert (stopped["followup"]["state"], stopped["followup"]["reason"]) == (
            "needs_parent",
            "worker_stopped",
        )
        assert json.loads(run_out)["followup"] == stopped["followup"]
        (notice,) = saved_worker_results(p)
        assert (notice["run_dir_id"], notice["result"], notice["reason"]) == (
            source.name,
            "needs_parent",
            "worker_stopped",
        )
        assert stopped["worker_result_id"] == notice["id"]
        assert notice["acknowledged"] and notice["delivery"]["state"] == "notified"
        wait_received(messages, condition)
        repeated = manual(p, *stop_args, runner=worker.runner)
        assert json.loads(repeated.stdout)["worker_result_id"] == notice["id"]

    assert saved_worker_results(p) == [notice]
    assert [payload["msg_id"] for _, payload in messages] == [notice["id"]]


def test_local_auto_result_notifies_without_wait_and_wait_acknowledges_it(
    service: ParentEnv,
) -> None:
    p = service
    p.cli("state-migrate")
    with inbox_socket() as (path, messages, condition):
        bind_receiver(p, path)
        with monitor_exit(p):
            job = _start_local(p, "fast-result", sys.executable, "-c", "pass")["job_id"]
            launch(p, waiting("local", job_ids=[job]), NEEDS_PARENT)
        wait_received(messages, condition)
        assert_same_worker(p, 2)

        before = time.time()
        status = json.loads(p.cli("status").stdout)["worker_results"]
        assert status["count"] == 1
        (notice,) = status["pending"]
        assert (notice["child"], notice["worker"], notice["result"]) == (
            10,
            "primary",
            "needs_parent",
        )
        assert (
            int(before - notice["finished_at"])
            <= notice["age_seconds"]
            <= int(time.time() - notice["finished_at"])
        )
        assert notice["delivery"]["state"] == "notified"
        identifier = notice["id"]
        ((_, message),) = messages
        assert message["from"] == "tennis-worker-result"
        assert message["msg_id"] == identifier
        content = message["message"]["content"]
        assert f"[worker-result:{identifier}]" in content
        assert (
            f"inspect-worker --child 10 --worker primary --result-id {identifier}"
            in content
        )

        started = service_start(p)
        subprocess.run(
            started["command"],
            cwd=started["cwd"],
            env={**p.env, "NOTIFY_SOCKET": str(path)},
            check=True,
            timeout=5,
        )
        assert len(saved_worker_results(p)) == 1
        other = add_unrelated_series_result(p)
        waited = joined(p)
        assert waited["worker_result_id"] == identifier
        assert [r["id"] for r in saved_worker_results(p) if not r["acknowledged"]] == [
            other
        ]
        inspected = json.loads(
            manual(
                p, "inspect-worker", "--child", "10", "--result-id", identifier
            ).stdout
        )
        assert Path(inspected["final_file"]).read_text().strip() == NEEDS_PARENT
        assert inspected["worker_result_id"] == identifier
        (unhandled,) = [r for r in saved_worker_results(p) if not r["acknowledged"]]
        assert unhandled["id"] == other
        assert unhandled["delivery"]["state"] == "notification_uncertain"
        for _ in range(2):
            ack = json.loads(p.cli("ack-worker-result", "--id", other).stdout)
            assert ack["acknowledged"] is True
        assert json.loads(p.cli("status").stdout)["worker_results"] == {
            "count": 0,
            "pending": [],
        }
    assert [payload["msg_id"] for _, payload in messages] == [identifier]


@pytest.mark.parametrize(
    "same_session", [False, True], ids=["handoff", "new-generation"]
)
def test_worker_result_routing_rechecks_assignment_after_commit(
    service: ParentEnv, same_session: bool
) -> None:
    p = service
    job = "100_1_assignment.job"
    set_job(p, job, "done")
    with inbox_socket() as (path, messages, _):
        bind_receiver(p, path)
        with monitor_exit(p) as root:
            gate_address = root / "bell.sock"
            p.env["FAKE_WORKER_BELL_PENDING"] = str(gate_address)
            with listening(gate_address) as server:
                launch(p, waiting("queue", job_ids=[job]), NEEDS_PARENT)
                with connected(server) as gate:
                    assert gate.recv(1024) == b"committed"
                    (notice,) = saved_worker_results(p)
                    assert notice["delivery"]["state"] == "notification_uncertain"
                    change_assignment(p, same_session=same_session)
                    bind_receiver(p, path)
                    gate.sendall(b"C")
        assert saved_worker_results(p)[0]["delivery"]["state"] == "owner_changed"
        status = json.loads(p.cli("status").stdout)["worker_results"]
        assert status == {"count": 0, "pending": []}
        refused = p.cli("ack-worker-result", "--id", notice["id"], ok=False)
        assert "does not belong to the current assignment" in refused.stderr
    assert messages == []


@pytest.mark.parametrize(
    "reason", ["route_unavailable", "receiver_not_accepting", "notification_uncertain"]
)
def test_worker_result_failed_delivery_reappears_in_next_cli_response(
    service: ParentEnv, reason: str
) -> None:
    p = service
    p.env["FAKE_WORKER_NOTIFIER_REASON"] = reason
    job = "100_1_recoverable.job"
    set_job(p, job, "done")
    with monitor_exit(p):
        launch(p, waiting("queue", job_ids=[job]), NEEDS_PARENT)
    (notice,) = saved_worker_results(p)
    assert notice["delivery"]["state"] == notice["delivery"]["reason"] == reason
    next_response = p.cli("status")
    pending = json.loads(next_response.stdout)["worker_results"]["pending"]
    assert [n["id"] for n in pending] == [notice["id"]]
    assert pending[0]["delivery"]["reason"] == reason
    assert "fixture-receiver-secret" not in next_response.stdout
    assert "private-session-a-unique" not in json.dumps(pending)
    assert str(p.root) not in json.dumps(pending)

    change_assignment(p)
    assert json.loads(p.cli("status").stdout)["worker_results"]["count"] == 0
    assert saved_worker_results(p) == [notice]
    assert (p.root / "notifier-calls").read_text().splitlines() == [notice["id"]]


@pytest.mark.parametrize(
    "operation",
    ["inspect-worker", "stop-worker", "resume", "replace-session", "review-request"],
)
def test_worker_operations_acknowledge_only_the_bound_series(
    service: ParentEnv, operation: str
) -> None:
    p = service
    job = "100_1_acknowledgement.job"
    set_job(p, job, "done")
    with monitor_exit(p):
        launch(p, waiting("queue", job_ids=[job]), DONE)
    (notice,) = saved_worker_results(p)
    identifier = notice["id"]
    source_run = latest(p)
    other = add_unrelated_series_result(p)
    pending_ids = [other]

    if operation == "review-request":
        tree = Path(task(p)["worktree"])
        (tree / "feature.txt").write_text("implemented\n")
        run_git(tree, "add", "feature.txt")
        run_git(tree, "commit", "-m", "worker result")
        remote = p.state()
        remote["prs"] = [
            p.pr(100, 10, run_git(tree, "rev-parse", "HEAD"), "codex/worker")
        ]
        p.save(remote)
        reviewed = manual(
            p,
            "review-request",
            *p.review_flags(),
            "--prs",
            "100",
            "--instruction-file",
            p.note(),
            "--evidence-file",
            p.note(),
        )
        assert json.loads(reviewed.stdout)["acknowledged_worker_results"] == [
            identifier
        ]
    elif operation in {"resume", "replace-session"}:
        flags: tuple[str, ...] = ()
        if operation == "replace-session":
            proof = source_run / "result.json"
            record = json.loads(proof.read_text())
            record["recovery_error"] = "fixture session cannot be resumed"
            proof.write_text(json.dumps(record))
            restart_evidence = p.root / "restart.md"
            restart_evidence.write_text("終了とセッションの消失を照合した。")
            flags = ("--restart-evidence-file", str(restart_evidence))
        result = json.loads(run(p, f"--{operation}", *flags).stdout)
        assert latest(p) != source_run
        (new_notice,) = [
            n for n in saved_worker_results(p) if n["id"] not in {identifier, other}
        ]
        assert new_notice["run_dir_id"] == latest(p).name
        assert new_notice["result"] == "done"
        assert result["followup"]["auto_resumes"] == 0
        pending_ids.append(new_notice["id"])
    else:
        if operation == "inspect-worker":
            rejected = manual(
                p, operation, "--child", "10", "--result-id", other, ok=False
            )
            assert "does not match a run" in rejected.stderr
        flags = (
            ("--result-id", identifier)
            if operation == "inspect-worker"
            else (
                "--spec",
                p.spec({}),
            )
        )
        response = json.loads(manual(p, operation, "--child", "10", *flags).stdout)
        assert response["worker_result_id"] == identifier
        assert response["run_dir"] == str(source_run)

    pending = json.loads(p.cli("status").stdout)["worker_results"]
    assert [r["id"] for r in pending["pending"]] == pending_ids
    assert pending["count"] == len(pending_ids)
    if operation == "resume":
        old_run = json.loads(
            manual(
                p, "inspect-worker", "--child", "10", "--result-id", identifier
            ).stdout
        )
        assert (old_run["run_dir"], old_run["worker_result_id"]) == (
            str(source_run),
            identifier,
        )
        assert {
            r["id"] for r in saved_worker_results(p) if not r["acknowledged"]
        } == set(pending_ids)


@pytest.mark.parametrize(
    "crash", [False, True], ids=["start-refused", "killed-after-ready"]
)
def test_monitor_start_or_exit_failure_notifies_the_parent_once(
    service: ParentEnv, crash: bool
) -> None:
    p = service
    request = waiting("queue", job_ids=["100_1_unused.job"])
    with inbox_socket() as (path, messages, condition):
        bind_receiver(p, path)
        if crash:
            p.env["FAKE_MONITOR_CRASH"] = "1"
            with monitor_exit(p):
                launch(p, request)
            started = service_start(p)
            (callback,) = started["post"]
            subprocess.run(
                callback,
                cwd=started["cwd"],
                env={
                    **p.env,
                    "INVOCATION_ID": started["invocation"],
                    "SERVICE_RESULT": "signal",
                },
                check=True,
                timeout=5,
            )
        else:
            p.env["FAKE_MONITOR_START_REFUSED"] = "1"
            assert launch(p, request, ok=False)["followup"]["state"] == "error"
        wait_received(messages, condition)
        (notice,) = json.loads(p.cli("status").stdout)["worker_results"]["pending"]
        assert notice["result"] == ("needs_parent" if crash else "error")
        assert notice["reason"] == (
            "followup_controller_lost" if crash else "monitor_start_failed"
        )
        if crash:
            assert task(p)["manual_followup"]["wait"]["job_ids"] == ["100_1_unused.job"]
        assert notice["delivery"]["state"] == "notified"
        assert_same_worker(p, 1)
    assert len(messages) == len(saved_worker_results(p)) == 1


@pytest.mark.parametrize(
    ("first", "capacity"),
    [("cli", False), ("stop-post", False), ("stop-post", True)],
    ids=["cli-first", "stop-post-first", "capacity-refusal"],
)
def test_monitor_exit_and_cli_recover_the_same_automatic_turn(
    service: ParentEnv, first: str, capacity: bool
) -> None:
    p = service
    first_job, second_job = "100_1_first.job", "101_1_second.job"
    set_job(p, first_job, "done")
    reports = [waiting("queue", job_ids=[first_job]), DONE]
    p.env["FAKE_MONITOR_INTERRUPT"] = "completed"
    if capacity:
        set_job(p, second_job, "done")
        reports[1:] = [waiting("queue", job_ids=[second_job]), DONE]
        p.env.update(FAKE_MONITOR_INTERRUPT="capacity", MANUAL_CAPACITY_RUN="3")

    cli_result_id = None
    with inbox_socket() as (path, messages, condition):
        bind_receiver(p, path)
        with monitor_exit(p) as root:
            gate = root / "exit.sock"
            p.env["FAKE_SERVICE_EXIT_PENDING"] = str(gate)
            with listening(gate) as server:
                launch(p, *reports)
                with connected(server) as exited:
                    assert exited.recv(1024) == b"exited"
                    abandoned = task(p)["manual_followup"]
                    refused_dir = latest(p)
                    assert abandoned["state"] == "running"
                    assert saved_worker_results(p) == []
                    if first == "cli":
                        status = json.loads(p.cli("status").stdout)["worker_results"]
                        (cli_result,) = status["pending"]
                        cli_result_id = cli_result["id"]
                    exited.sendall(b"C")

        # Read immediately after the callback, then run the CLI twice. Where
        # the CLI won the race the callback must preserve its saved receipt.
        (saved,) = saved_worker_results(p)
        if cli_result_id is not None:
            assert saved["id"] == cli_result_id
        for _ in range(2):
            (observed,) = json.loads(p.cli("status").stdout)["worker_results"][
                "pending"
            ]
            assert observed["id"] == saved["id"]
        wait_received(messages, condition)

    followup = task(p)["manual_followup"]
    assert len(saved_worker_results(p)) == len(messages) == 1
    assert len(followup["resumptions"]) == 1
    assert task(p)["worker_ended"]["delegation_id"] == task(p)["delegation_id"]
    if capacity:
        assert saved["result"] == followup["state"] == "needs_parent"
        assert saved["reason"] == followup["reason"] == "capacity_blocked"
        assert followup["resumptions"] == abandoned["resumptions"][:-1]
        assert followup["run_dirs"] == abandoned["run_dirs"][:-1]
        assert followup["run_dir"] == str(latest(p)) != str(refused_dir)
        (failure,) = task(p)["launch_failures"]
        assert failure["runtime_dir"] == str(refused_dir)
        assert task(p)["preflight"]["turns"][-1]["cancelled"]
        assert (
            json.loads((refused_dir / "result.json").read_text())["agent_spawned"]
            is False
        )
        assert len(task(p)["worker_runs"]) == 2
        assert len(worker_calls(p, task(p))) == 3
    else:
        assert followup["resumptions"] == abandoned["resumptions"]
        assert saved["result"] == followup["state"] == "done"
        assert followup["run_dir"] == str(refused_dir)
        assert_same_worker(p, 2)


def test_resumed_worker_failure_records_a_terminal_notice(service: ParentEnv) -> None:
    p = service
    p.env["FAKE_AUTO_RUNNER_EXIT"] = "7"
    job = "100_1_runtime_failure.job"
    set_job(p, job, "done")
    with monitor_exit(p):
        launch(p, waiting("queue", job_ids=[job]), DONE)
    result = joined(p)
    assert result["runner_summary"]["exit_code"] == 7
    (notice,) = result["worker_results"]["pending"]
    assert (notice["result"], notice["reason"]) == (
        "runtime_failed",
        "worker_runtime_failed",
    )
    assert_same_worker(p, 2)


def test_local_jobs_survive_worker_exit_and_resume_same_worker_once(
    service: ParentEnv,
) -> None:
    p = service
    custom_root = p.root / "custom-local-jobs"
    p.env["PARENT_LOCAL_JOBS_DIR"] = str(custom_root)
    with tempfile.TemporaryDirectory(prefix="local-followup-") as short:
        gate1_sock = Path(short) / "job1-gate.sock"
        gate2_sock = Path(short) / "job2-gate.sock"
        pending_sock = Path(short) / "pending.sock"
        p.env["FAKE_LOCAL_PENDING"] = str(pending_sock)
        with (
            listening(gate1_sock) as gate1_server,
            listening(gate2_sock) as gate2_server,
            listening(pending_sock) as pending_server,
        ):

            def gated_script(sock_path: Path, output: str, exit_code: int) -> str:
                return (
                    "import socket, sys\n"
                    "with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:\n"
                    f"    s.connect({str(sock_path)!r})\n"
                    "    s.sendall(b'started')\n"
                    "    assert s.recv(1) == b'C'\n"
                    f"print({output!r}, file=sys.stderr if {exit_code} else sys.stdout)\n"
                    f"sys.exit({exit_code})\n"
                )

            first = _start_local(
                p,
                "fast-pass",
                sys.executable,
                "-c",
                gated_script(gate1_sock, "fast check ok", 0),
            )["job_id"]
            second = _start_local(
                p,
                "gated-fail",
                sys.executable,
                "-c",
                gated_script(gate2_sock, "ERROR: simulated assertion failure", 3),
            )["job_id"]
            p.env["FAKE_LOCAL_PENDING_JOB"] = second
            with (
                connected(gate1_server) as job1_gate,
                connected(gate2_server) as job2_gate,
            ):
                assert job1_gate.recv(1024) == b"started"
                assert job2_gate.recv(1024) == b"started"
                launch(p, waiting("local", job_ids=[first, second]), DONE)
                with connected(pending_server) as monitor_gate:
                    assert monitor_gate.recv(1024).decode() == second
                    job1_gate.sendall(b"C")
                    job2_gate.sendall(b"C")
                    monitor_gate.sendall(b"C")
    result = joined(p)
    assert result["wait_state"] == "ended"
    assert result["followup"]["state"] == "done"
    assert result["followup"]["auto_resumes"] == 1
    assert_same_worker(p, 2)
    observed = result["followup"]["observation"]["jobs"]
    assert [(j["job_id"], j["state"], j["exit_code"]) for j in observed] == [
        (first, "done", 0),
        (second, "failed", 3),
    ]
    assert "ERROR: simulated assertion failure" in observed[1]["log_excerpt"]
    prompt = (latest(p) / "prompt.md").read_text(encoding="utf-8")
    assert first in prompt and second in prompt
    assert "ERROR: simulated assertion failure" in prompt
    assert "exit_code" in prompt


def test_local_rejects_unknown_job_instead_of_waiting_forever(
    service: ParentEnv,
) -> None:
    p = service
    launch(p, waiting("local", job_ids=["20261124T010203Z_0123456789ab_unknown"]))
    result = joined(p, ok=False)
    followup = result["followup"]
    assert followup["state"] == "error"
    assert "unknown local job_id" in followup["reason"]
    assert followup["auto_resumes"] == 0
    (notice,) = result["worker_results"]["pending"]
    assert (notice["result"], notice["reason"]) == (
        "error",
        "details_in_inspect_worker",
    )
    assert_same_worker(p, 1)


def test_local_missing_completion_is_returned_by_wait_worker(
    service: ParentEnv,
) -> None:
    p = service
    job = "20261124T010203Z_0123456789ab_crashed"
    # Verify default <state_dir>/local-jobs path when PARENT_LOCAL_JOBS_DIR is unset.
    job_dir = state_dir(p) / "local-jobs" / job
    job_dir.mkdir(parents=True, mode=0o700)
    (job_dir / "meta.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "job_id": job,
                "name": "crashed",
                "cwd": str(p.repo),
                "command": ["echo", "hi"],
                "started_at": "2026-11-24T01:02:03+00:00",
                "unit": f"tennis-lab-local-job-{job}",
                "log_path": str(job_dir / "output.log"),
                "runner_pid": None,
                "process": None,
            }
        ),
        encoding="utf-8",
    )
    p.env["FAKE_LOCAL_ELAPSED"] = "1"
    launch(p, waiting("local", job_ids=[job]))
    result = joined(p, ok=False)["followup"]
    assert result["state"] == "error"
    assert result["reason"] == f"local job terminated without completion record: {job}"
    assert_same_worker(p, 1)
