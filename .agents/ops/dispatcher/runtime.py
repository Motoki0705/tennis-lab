"""Public runner operations and a lifetime lock inherited by its launcher."""

from __future__ import annotations

import fcntl
import signal
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from pathlib import Path
from typing import Any

from lib.checkout_lock import checkout_subprocess_options
from lib.d_capacity import REFUSED
from lib.state_files import open_state_lock
from parent.policy import object_value
from runtime.context import child_command, current, ops_root

from .records import read_json

OPS = ops_root()
sys.path.insert(0, str(OPS / "lib"))
from opsproc import process_identity  # noqa: E402

INSPECT_TIMEOUT = 60


def runner_command(runner: Path) -> list[str]:
    """Use the selected generation for the repository's common runner."""
    context = current()
    relative = Path(".agents/ops/lib/agent_exec.sh")
    if context.mode != "checkout" and runner in {
        (context.repo_root / relative).resolve(),
        (context.code_root / relative).resolve(),
    }:
        return child_command("agent-runtime")
    return [str(runner)]


def load(path: Path) -> dict[str, Any]:
    value: dict[str, Any] = object_value(read_json(path.read_text(encoding="utf-8")))
    return value


def alive(identity: dict[str, Any] | None) -> bool:
    return identity is not None and process_identity(identity["pid"]) == identity


def capacity_refusal(record: dict[str, Any]) -> str | None:
    """Identify a terminal capacity refusal with affirmative evidence of no CLI launch."""
    reason = record.get("error")
    if (
        type(record.get("schema_version")) is int
        and record["schema_version"] == 1
        and record.get("result") == "failed"
        and record.get("turn_end_reason") == "capacity_blocked"
        and type(record.get("exit_code")) is int
        and record.get("exit_code") == REFUSED
        and record.get("cli_exit_code", False) is None
        and record.get("cli_exit_signal", False) is None
        and record.get("agent_spawned") is False
        and "process" in record
        and record["process"] is None
        and record.get("cleanup_complete") is True
        and not record.get("runner_lost")
        and isinstance(reason, str)
        and reason
    ):
        return reason
    return None


@contextmanager
def gate(path: Path) -> Iterator[int | None]:
    with open_state_lock(path) as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield None
        else:
            yield stream.fileno()


class Runtime:
    def __init__(self, runner: Path) -> None:
        self.runner = runner.resolve()
        self.stopping = False
        self.launcher: subprocess.Popen[bytes] | None = None
        self.launch_context: Callable[[], AbstractContextManager[Any]] = nullcontext

    def request_stop(self) -> None:
        self.stopping = True
        if self.launcher is not None:
            self.launcher.send_signal(signal.SIGTERM)

    def stop_requested(self) -> bool:
        return self.stopping

    def inspect(
        self,
        directory: Path,
        *,
        stop: bool = False,
        timeout: float | None = INSPECT_TIMEOUT,
    ) -> dict[str, Any]:
        before = load(directory / "result.json")
        proc = subprocess.run(
            [
                *runner_command(self.runner),
                "stop" if stop else "status",
                "--run-dir",
                str(directory),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
            **checkout_subprocess_options(),
        )
        if proc.returncode:
            raise ValueError(
                "runner status/stop failed; inspect private runtime records"
            )
        summary = object_value(read_json(proc.stdout))
        record = load(directory / "result.json")
        if (
            summary.get("schema_version") != 1
            or record.get("schema_version") != 1
            or not isinstance(summary.get("run_id"), str)
            or not summary.get("run_id")
            or summary["run_id"] != record.get("run_id")
            or before.get("run_id") != record.get("run_id")
            or any(
                type(summary.get(k)) is not bool
                for k in ("runner_alive", "agent_alive", "agent_group_alive")
            )
        ):
            raise ValueError("invalid runner status evidence")
        return {"summary": summary, "record": record}

    def ended(self, evidence: dict[str, Any]) -> bool:
        summary, record = evidence["summary"], evidence["record"]
        return bool(
            record.get("result") in {"completed", "failed"}
            and record.get("cleanup_complete") is True
            and not any(
                summary[k] for k in ("runner_alive", "agent_alive", "agent_group_alive")
            )
        )

    def spawn(
        self,
        store_dir: Path,
        key: str,
        job_id: str,
        directory: Path,
        *,
        schedule_dir: Path,
    ) -> None:
        # The worker claims under Store.locked(). Two launchers may reach Popen
        # after a crash; only one can transition a reservation to starting.
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        with (directory / "worker.log").open("ab") as log:
            subprocess.Popen(
                child_command(
                    "dispatcher-worker",
                    "--store",
                    str(store_dir),
                    "--state-dir",
                    str(schedule_dir),
                    "--key",
                    key,
                    "--job",
                    job_id,
                    checkout=[sys.executable, str(OPS / "dispatcher/worker.py")],
                ),
                stdout=log,
                stderr=log,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )

    def execute(self, job: dict[str, Any], gate_fd: int) -> int:
        if self.stop_requested():
            return 143
        directory = Path(job["directory"])
        cmd = runner_command(self.runner)
        if job["resume_from"] is not None:
            cmd += ["resume", "--resume-from", job["resume_from"]]
        cmd += [
            "--role",
            job["role"],
            "--mode",
            "write",
            "--cwd",
            job["cwd"],
            "--task-id",
            job["task_id"],
            "--prompt-file",
            str(directory / "prompt.md"),
            "--run-dir",
            str(directory / "runtime"),
        ]
        if job.get("branch"):
            cmd += ["--branch", job["branch"]]
        if job.get("model"):
            cmd += ["--model", job["model"]]
        if "repair" in job:
            from lib.repair_turn import validate_request

            validate_request(job["repair"])
            cmd += [
                "--repair-id",
                job["repair"]["repair_id"],
                "--repair-pr",
                str(job["repair"]["pr"]),
                "--effort",
                "high",
            ]
        from decision_logs.observations import job_environment

        with self.launch_context():
            if self.stop_requested():
                return 143
            with (
                (directory / "runner.stdout").open("wb") as out,
                (directory / "runner.stderr").open("wb") as err,
            ):
                proc = subprocess.Popen(
                    cmd,
                    stdout=out,
                    stderr=err,
                    pass_fds=(gate_fd,),
                    env=job_environment(job),
                )
                self.launcher = proc
                if self.stop_requested():
                    self.request_stop()
        # Admission locks cover Popen/identity binding, never the running job.
        with proc:
            return proc.wait()
