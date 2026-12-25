"""Run the training queue's public entry point on an isolated queue."""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from src.utils.training_queue import read_completion
from tests.support.d_capacity import PROBE_PATH

ROOT = Path(__file__).parents[2]
QUEUE_SCRIPT = ROOT / ".agents/skills/training-queue/scripts/training_queue.sh"
# A fixed clock for retention, and the unit of its policy.
END_NS = 1_792_368_000 * 10**9
DAY_NS = 24 * 60 * 60 * 10**9


def queue_env(
    queue_dir: Path,
    lock_file: Path | None,
    *,
    system_lock_file: Path | None = None,
) -> dict[str, str]:
    environment = {
        key: value
        for key, value in os.environ.items()
        if key
        not in {
            "TRAINING_QUEUE_LOCK_FILE",
            "TRAINING_QUEUE_SYSTEM_LOCK_FILE",
            "TRAINING_QUEUE_CAPACITY_STATUS_FILE",
        }
        and not key.startswith("TRAINING_QUEUE_TEST_")
    }
    environment["TRAINING_QUEUE_DIR"] = str(queue_dir)
    environment["PYTHONPATH"] = os.pathsep.join(
        (PROBE_PATH, environment.get("PYTHONPATH", ""))
    )
    # --basetemp may live inside a linked worktree. Never let a "non-Git"
    # fixture discover the real repository's shared GPU lock namespace. A
    # repository explicitly initialized below this ceiling is still visible.
    environment["GIT_CEILING_DIRECTORIES"] = str(queue_dir.parent.parent.resolve())
    environment["TRAINING_QUEUE_TEST_TERM_GRACE_SECONDS"] = "1"
    if lock_file is not None:
        environment["TRAINING_QUEUE_LOCK_FILE"] = str(lock_file)
    if system_lock_file is not None:
        environment["TRAINING_QUEUE_SYSTEM_LOCK_FILE"] = str(system_lock_file)
    return environment


def run_queue(
    queue_dir: Path,
    lock_file: Path | None,
    *arguments: str,
    cwd: Path,
    check: bool = True,
    system_lock_file: Path | None = None,
    now_ns: int | None = None,
) -> subprocess.CompletedProcess[str]:
    environment = queue_env(queue_dir, lock_file, system_lock_file=system_lock_file)
    if now_ns is not None:
        environment["TRAINING_QUEUE_TEST_NOW_NS"] = str(now_ns)
    return subprocess.run(
        ["bash", str(QUEUE_SCRIPT), *arguments],
        cwd=cwd,
        env=environment,
        check=check,
        capture_output=True,
        text=True,
    )


def add_job(
    queue_dir: Path,
    lock_file: Path | None,
    command: str,
    *,
    cwd: Path,
    name: str,
    resource: str | None = None,
    estimate_seconds: int | None = None,
    require_external_teardown_ack: bool = False,
    system_lock_file: Path | None = None,
    now_ns: int | None = None,
) -> str:
    arguments = ["add", command, "--name", name]
    if resource is not None:
        arguments.extend(["--resource", resource])
    if estimate_seconds is not None:
        arguments.extend(["--estimate-seconds", str(estimate_seconds)])
    if require_external_teardown_ack:
        arguments.append("--require-external-teardown-ack")
    result = run_queue(
        queue_dir,
        lock_file,
        *arguments,
        cwd=cwd,
        system_lock_file=system_lock_file,
        now_ns=now_ns,
    )
    return result.stdout.strip().removeprefix("queued: ")


class Worker(subprocess.Popen[str]):
    """A worker that also ends when an assertion in its ``with`` block fails."""

    def __exit__(self, *exception: Any) -> None:
        if self.poll() is None:
            # Its pipes stay open until it has stopped its jobs: writing to a
            # closed one would end it before them.
            self.terminate()
            self.communicate(timeout=120)
        super().__exit__(*exception)


def serve(
    queue_dir: Path,
    lock_file: Path | None,
    *,
    cwd: Path,
    system_lock_file: Path | None = None,
    extra_env: dict[str, str] | None = None,
) -> Worker:
    environment = queue_env(
        queue_dir,
        lock_file,
        system_lock_file=system_lock_file,
    )
    if extra_env is not None:
        environment.update(extra_env)
    return Worker(
        ["bash", str(QUEUE_SCRIPT), "serve", "--idle-timeout", "0"],
        cwd=cwd,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        # As `start` and systemd run it: a signal can reach all of its processes.
        start_new_session=True,
    )


# Limits like this one only end a test that hangs. A loaded machine needs several
# times longer than an idle one, so they do not measure the queue.
def wait_for(predicate: Callable[[], bool], *, timeout: float = 120) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("condition was not satisfied before timeout")


def schedule_rows(output: str) -> dict[str, dict[str, str]]:
    return {
        fields[0]: dict(field.split("=", 1) for field in fields[1:])
        for line in output.splitlines()
        if (fields := shlex.split(line)) and "fifo=" in line
    }


def lock_namespace(lock_file: Path) -> tuple[Path, Path, Path, Path]:
    return (
        lock_file,
        lock_file.with_name(f"{lock_file.name}.gate"),
        lock_file.with_name(f"{lock_file.name}.slot-0"),
        lock_file.with_name(f"{lock_file.name}.slot-1"),
    )


def completion_file(queue: Path, job: str) -> Path:
    return queue / "control/completions" / f"{job[:-4]}.json"


def drain(queue: Path, lock: Path, **extra_env: str) -> str:
    """Run every queued job and return what the worker printed."""
    with serve(queue, lock, cwd=queue.parent, extra_env=extra_env) as worker:
        out, err = worker.communicate(timeout=120)
    assert worker.returncode == 0, (out, err)
    return out + err


def outcome(queue: Path, job: str) -> tuple[str, int | None, str | None]:
    """The recorded state, exit code and reason of a finished job."""
    record = read_completion(queue, job)
    assert record is not None, f"{job} has no completion record"
    result = record["outcome"]
    return record["state"], result["exit_code"], result["reason"]


def pending(queue: Path) -> list[str]:
    return sorted(path.name for path in (queue / "jobs").glob("*.job"))


def shim(directory: Path, tool: str, body: str) -> None:
    """Put ``tool`` in front of the real one, which ``body`` can still call."""
    directory.mkdir(exist_ok=True)
    (directory / tool).write_text(f"#!/bin/bash\nPATH=${{PATH#*:}}\n{body}\n")
    (directory / tool).chmod(0o755)


def git(directory: Path, *arguments: str) -> str:
    identity = ("-c", "user.name=Test", "-c", "user.email=test@example.invalid")
    return subprocess.run(
        ["git", *identity, *arguments],
        cwd=directory,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def make_repository(directory: Path, **files: str) -> Path:
    directory.mkdir(parents=True)
    git(directory, "init", "-q", "-b", "main")
    for name, content in (files or {"code.txt": "main\n"}).items():
        (directory / name).write_text(content)
    git(directory, "add", ".")
    git(directory, "commit", "-qm", "initial")
    return directory


def commit_queue_runtime(repository: Path) -> Path:
    """Add the queue's own files to ``repository`` and return its entry point."""
    for name in (
        ".agents/skills/training-queue/scripts",
        ".agents/ops/lib/d_capacity.py",
        "src/__init__.py",
        "src/utils/__init__.py",
        "src/utils/training_queue.py",
    ):
        source, target = ROOT / name, repository / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            ignored = shutil.ignore_patterns("__pycache__")
            shutil.copytree(source, target, ignore=ignored)
        else:
            shutil.copyfile(source, target)
    git(repository, "add", ".")
    git(repository, "commit", "-qm", "queue")
    return repository / QUEUE_SCRIPT.relative_to(ROOT)
