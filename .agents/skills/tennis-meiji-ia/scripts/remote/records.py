"""Run records shared by the host control scripts (Python 3.6)."""

import fcntl
import json
import os
import stat
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from probes import DRIVE_CONFIG, DRIVE_ROOT, TERMINAL

OUTPUT_DIRECTORY = "result-files"
SOURCE_DIRECTORY = "checkout"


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
