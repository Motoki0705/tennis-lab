"""Run commands on the VM of a session, and follow them."""

from __future__ import annotations

import argparse
import os
import posixpath
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from colab_core import (
    CLI_ENVIRONMENT,
    ENDED,
    ColabError,
    Session,
    Unreachable,
    atomic_json,
    note,
    now,
    readable,
    validate_name,
)
from colab_remote import TERMINAL, obstacles, process_token
from colab_session import Result, exclusive, require_ready

DISPATCH_SECONDS = 120  # The kernel of a new VM needs a while for its first command.
UNREACHABLE_SECONDS = 600  # A short network failure must not end a long wait.
SCRIPT_LIMIT = 100_000  # Linux accepts at most 128 KiB in one argument.


def _job(session: Session, job_id: str | None, *, lines: int) -> dict[str, Any]:
    """Read one job, by default the latest."""
    listed = session.rpc("status", job_id=job_id, one=True, lines=lines)["jobs"]
    job: dict[str, Any] = {"session": session.name, **listed[0]}
    return job


def _gave_up(log: Path) -> bool:
    """Whether the official CLI has lost the kernel; its process may live on."""
    return b"Connection was lost" in log.read_bytes()


def _sent(session: Session) -> set[str]:
    """Name the jobs whose local sender still runs, and may yet start them."""
    return {
        job_id
        for job_id, sender in session.state().get("jobs", {}).items()
        if (token := sender["transport_token"])
        and process_token(sender["transport_pid"]) == token
        and not _gave_up(Path(sender["local_dir"]) / "transport.log")
    }


def _never_started(session: Session, job_id: str) -> str:
    return f"It was never started: colab.py cancel {session.name} {job_id}"


def _command(args: argparse.Namespace) -> list[str]:
    if args.script is None:
        return list(args.argv)
    text = sys.stdin.read() if args.script == "-" else Path(args.script).read_text()
    if len(text.encode()) > SCRIPT_LIMIT:
        raise ColabError("Commit a script of this size, and run it from the checkout")
    name = "script" if args.script == "-" else Path(args.script).name
    # The text becomes part of the recorded command, so the record stays complete.
    return ["bash", "-eo", "pipefail", "-c", text, name, *args.argv]


def _kernel_worker_source(remote_helper: str, job_id: str) -> str:
    # The kernel waits for the actual worker, including its final Drive save.
    # An SSH-only subprocess is not Notebook kernel execution.
    command = ["python3", remote_helper, "run", job_id]
    return "import subprocess\n" + f"subprocess.run({command!r}, check=True)\n"


@exclusive
def _submit(args: argparse.Namespace, session: Session) -> Result:
    """Hand one command to the Notebook kernel, and see that it is taken up."""
    state = require_ready(session)
    argv = _command(args)
    job_id = validate_name(args.job or "j-" + uuid.uuid4().hex[:12])
    request = {
        "job_id": job_id,
        "argv": argv,
        "cwd": args.cwd,
        "persist": args.persist,
        "runner_outputs": args.runner_output,
    }
    session.rpc("prepare", **request)
    local = session.directory / "jobs" / job_id
    local.mkdir(parents=True, exist_ok=False)
    atomic_json(local / "request.json", request)
    source, log_path = local / "kernel_worker.py", local / "transport.log"
    source.write_text(_kernel_worker_source(session.remote_helper, job_id))
    with log_path.open("ab", buffering=0) as log:
        process = subprocess.Popen(
            session.kernel_argv(source),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
            env={**os.environ, **CLI_ENVIRONMENT},
        )
    dispatch = {
        "transport_pid": process.pid,
        "transport_token": process_token(process.pid),
        "submitted_at": now(),
        "local_dir": str(local),
    }
    session.save(jobs={**state.get("jobs", {}), job_id: dispatch})
    deadline = time.monotonic() + DISPATCH_SECONDS
    while True:
        # Look here first, because a short job ends before its status is read.
        ended = process.poll() is not None or _gave_up(log_path)
        job = _job(session, job_id, lines=5)
        if job["status"] != "pending":
            return {**job, "next_step": f"colab.py wait {session.name} {job_id}"}
        if ended:
            process.kill()
            session.rpc("cancel", job_id=job_id)
            raise ColabError(
                "The command did not start, and was cancelled. The Notebook kernel "
                f"was not reached: {readable(log_path.read_bytes(), 1500)}",
                "Run exec again under a new job name",
            )
        if time.monotonic() > deadline:
            advice = (
                f"The kernel has not started it yet: colab.py wait {session.name} "
                f"{job_id}; or give up: colab.py cancel {session.name} {job_id}"
            )
            return {**job, "exit_code": 4, "next_step": advice}
        time.sleep(2)


def _follow(session: Session, job_id: str | None, timeout: float | None) -> Result:
    """Watch one job until it ends; other commands stay usable meanwhile."""
    started, reached, delay = time.monotonic(), time.monotonic(), 2.0
    unsent = False
    while True:
        late = timeout is not None and time.monotonic() - started + delay > timeout
        try:
            job = _job(session, job_id, lines=20)
        except Unreachable as error:
            if late or time.monotonic() - reached > UNREACHABLE_SECONDS:
                raise
            note(f"{error}; trying again")
        else:
            reached, job_id = time.monotonic(), job["job_id"]
            advice = obstacles(session.name, [job])
            if job["status"] in TERMINAL or job["status"] == "unknown":
                if job["status"] == "completed" and not advice:
                    return job
                more = f"colab.py logs {session.name} {job_id} --lines 200"
                return {**job, "exit_code": 3, "next_step": advice or more}
            if job["status"] == "pending" and unsent:
                advice = _never_started(session, job_id)
                return {**job, "exit_code": 3, "next_step": advice}
            if late:
                again = f"Still running: colab.py wait {session.name} {job_id}"
                return {**job, "exit_code": 4, "next_step": again}
        time.sleep(delay)
        delay = min(delay * 1.5, 30)
        # Look before the next status, because a short job ends with its sender.
        unsent = job_id not in _sent(session)


def execute(args: argparse.Namespace, session: Session) -> Result:
    """Start one command on the VM. It continues when this machine disconnects."""
    submitted = _submit(args, session)
    if args.wait is None and submitted["status"] not in TERMINAL:
        return submitted
    return _follow(session, submitted["job_id"], args.wait or None)


def wait(args: argparse.Namespace, session: Session) -> Result:
    """Wait until a job has ended and its results are on Drive."""
    require_ready(session)
    return _follow(session, args.job, args.timeout)


def status(args: argparse.Namespace, session: Session) -> Result:
    """Show the jobs of a session with the latest output."""
    state = session.state()
    result: Result = {"session": session.name, "phase": state["phase"]}
    if state["phase"] in ENDED:
        records = f"operations/colab/{session.name}"
        return {**result, "drive_records": records, "jobs": list(state.get("jobs", {}))}
    require_ready(session)
    sent = _sent(session)
    jobs = session.rpc("status", job_id=args.job, one=bool(args.job))["jobs"]
    sent |= _sent(session)  # Another command may be sending this job right now.
    for job in jobs:
        if job["status"] == "pending" and job["job_id"] not in sent:
            job["next_step"] = _never_started(session, job["job_id"])
    return {**result, "repo_root": state["repo_root"], "jobs": jobs}


def logs(args: argparse.Namespace, session: Session) -> Result:
    """Print the last output lines of a job."""
    require_ready(session)
    shown = session.rpc("logs", job_id=args.job, lines=args.lines)
    note(f"job {shown['job_id']}")
    return {"text": shown["text"]}


@exclusive
def cancel(args: argparse.Namespace, session: Session) -> Result:
    """Stop a running job; its output so far is saved."""
    require_ready(session)
    request = session.rpc("cancel", job_id=args.job)
    result = _follow(session, request["job_id"], 120)
    if result["status"] == "cancelled" and result.get("drive_saved_at"):
        result.pop("exit_code", None)
        result.pop("next_step", None)
    return result


@exclusive
def recover(args: argparse.Namespace, session: Session) -> Result:
    """Finish a job whose worker vanished: stop what is left of it and save."""
    require_ready(session)
    session.rpc("recover", job_id=args.job, timeout=3600)
    return _job(session, args.job, lines=5)


@exclusive
def save(args: argparse.Namespace, session: Session) -> Result:
    """Save an ended job again after its save had failed."""
    require_ready(session)
    session.rpc("save", job_id=args.job, timeout=3600)
    return _job(session, args.job, lines=5)


def upload(args: argparse.Namespace, session: Session) -> Result:
    """Copy one small file to the VM; use Git for code and Drive for data."""
    state = require_ready(session)
    source = Path(args.local_file)
    target = posixpath.join(state["repo_root"], args.remote_file)
    if target.endswith("/"):
        target += source.name
    target = posixpath.normpath(target)
    if (target + "/").startswith(session.remote_root + "/"):
        raise ColabError("The managed files of the session cannot be replaced")
    return session.send(source.read_bytes(), target, mode=source.stat().st_mode & 0o777)


def download(args: argparse.Namespace, session: Session) -> Result:
    """Copy one small file from the VM."""
    require_ready(session)
    local = Path(args.local_file)
    if local.is_dir():
        local /= posixpath.basename(args.remote_file)
    return session.download(args.remote_file, local)
