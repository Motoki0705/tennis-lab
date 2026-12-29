"""Run records shared by the host control scripts (Python 3.6)."""

import fcntl
import hashlib
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from probes import (
    DRIVE_CONFIG,
    DRIVE_ROOT,
    TERMINAL,
    Refused,
    checked_text,
    run_text,
    user_name,
)

OUTPUT_DIRECTORY = "result-files"
SOURCE_DIRECTORY = "checkout"
TEMP_ROOT = Path("/tmp")


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")  # noqa: UP017


def transition(status, state, now, *, reason=None, exit_code=None):
    status["state"] = state
    status["history"].append({"state": state, "at": now})
    status["heartbeat_at"] = now
    status["reason"] = reason
    status["exit_code"] = exit_code
    status["ended_at"] = now if state in TERMINAL else None


def write_json(path, value):
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=str(path.parent), prefix=".status-", delete=False,
    ) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(value, handle, ensure_ascii=True, indent=2)
            handle.write("\n")
            handle.flush()
            os.replace(str(temporary), str(path))
        finally:
            if temporary.exists():
                temporary.unlink()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def file_digest(path):
    return hashlib.md5(path.read_bytes()).hexdigest()  # noqa: S324 - the hash that Drive reports.


@contextmanager
def lease(path, *, shared=False, wait=False):
    with path.open("a") as handle:
        mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
        fcntl.flock(handle, mode | (0 if wait else fcntl.LOCK_NB))
        yield


def require_private_root(root):
    if (not root.is_absolute() or not root.is_dir() or root.resolve() != root
            or root.stat().st_uid != os.getuid()
            or stat.S_IMODE(root.stat().st_mode) != 0o700):
        raise ValueError("set TENNIS_MEIJI_IA_ROOT to an owned, resolved mode 700 directory")


def scratch_home():
    """Return this user's directory on the shared system disk, unless someone else prepared it."""
    path = TEMP_ROOT.resolve() / user_name()
    path.mkdir(mode=0o700, exist_ok=True)
    info = path.lstat()
    if path.is_symlink() or info.st_uid != os.getuid() or info.st_mode & 0o022:
        raise PermissionError(str(path) + " is not private")
    return path


def drive_uri(path):
    return DRIVE_ROOT + "/" + path


def rclone_args(root, *args):
    config = Path.home() / DRIVE_CONFIG
    if not config.is_file() or config.stat().st_mode & 0o077:
        raise ValueError("server Drive configuration is missing or not private")
    return [
        str(root / "opt/system/bin/rclone"), "--config", str(config),
        "--retries", "1", "--low-level-retries", "2", *args,
    ]


def queue_job(*args, **env):
    """Submit one LSF job and return its ID."""
    result = run_text(["bsub", *args], timeout=30, env=dict(os.environ, LC_ALL="C", **env))
    match = re.search(r"\bJob <([0-9]+)>", result.stdout)
    if result.returncode or not match:
        message = (result.stderr or result.stdout).strip().splitlines()[-1:]
        raise Refused("submission_unconfirmed",
                      f"bsub did not confirm an LSF job ID; inspect bjobs before retrying {message}")
    return match[1]


def finish_command(run):
    """Return the shell command that closes an ended run and removes its worktree."""
    control = run / "control"
    call = ("python3", "-Es", control / "control.py", "finish", json.dumps({"run_id": run.name}))
    return " ".join(shlex.quote(str(part)) for part in call) + f" >{shlex.quote(str(control / 'finish.log'))} 2>&1"


def remove_inputs(inputs):
    """Delete a run's copy of its Drive inputs. If a job put a link in its place, only the link goes."""
    if inputs.is_dir() and not inputs.is_symlink():
        shutil.rmtree(str(inputs))
    else:
        inputs.unlink()


def remove_worktree(run, source):
    """Delete a run's worktree. Its .git file goes last, so an interrupted attempt can be checked and repeated."""
    for item in sorted(source.iterdir(), key=lambda item: item.name == ".git"):
        if item.is_dir() and not item.is_symlink():
            shutil.rmtree(str(item))
        else:
            item.unlink()
    source.rmdir()
    # Git now only has to forget the worktree.
    run_text(["git", "-C", str(run.parents[1] / "checkout"), "worktree", "remove", "--force", "--force", str(source)],
             timeout=None)


def publish(root, record, status):
    """Write a record outside the supervisor: first to Drive, then to the host. Return whether Drive has it."""
    stamp = utc_now()
    saved = False
    try:
        with tempfile.TemporaryDirectory(dir=str(record.parent), prefix=".publish-") as stage:
            shutil.copyfile(str(record / "command.sh"), str(Path(stage) / "command.sh"))
            write_json(Path(stage) / "status.json", dict(status, record_synced_at=stamp))
            checked_text(rclone_args(root, "copy", "--checksum", "--no-traverse", stage,
                                     drive_uri(status["drive_record"])), timeout=20)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        status["warnings"].append(status["state"] + "_record_not_saved")
    else:
        status["record_synced_at"] = stamp
        saved = True
    write_json(record / "status.json", status)
    return saved
