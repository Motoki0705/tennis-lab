"""Private, durable creation records and a host-wide cleanup lock."""

from __future__ import annotations

import fcntl
import json
import os
import re
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

HOUR_NS = 3600 * 10**9
# The retention period. Deadlines are derived from it on every run.
LIFETIME_HOURS = 168
LIFETIME_NS = LIFETIME_HOURS * HOUR_NS


class CleanupError(RuntimeError):
    pass


class Busy(CleanupError):
    pass


def valid_file_identity(value: Any, *, administration: bool = False) -> bool:
    if not isinstance(value, dict):
        return False
    key = "filesystem_id" if "filesystem_id" in value else "device"
    required = {key, "inode"}
    if administration or key == "filesystem_id":
        required.add("birth_time_ns")
    optional = {"token"} if administration else {"birth_time_ns"}
    born = value.get("birth_time_ns")
    return (
        required <= value.keys() <= required | optional
        and type(value.get("inode")) is int
        and value["inode"] >= 0
        and (
            (key == "device" and type(value[key]) is int and value[key] >= 0)
            or (
                key == "filesystem_id"
                and isinstance(value[key], str)
                and re.fullmatch(r"ext4-fsid:[0-9a-f]{16}", value[key]) is not None
            )
        )
        and (born is None or (type(born) is int and born >= 0))
        and (
            value.get("token") is None
            or re.fullmatch(r"[0-9a-f]{32}", str(value["token"])) is not None
        )
    )


def state_root() -> Path:
    root = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
    if not root.is_absolute():
        raise CleanupError("XDG_STATE_HOME must be absolute")
    return root / "tennis-lab-agents"


def utc(ns: int) -> str:
    seconds, remainder = divmod(ns, 10**9)
    return (
        datetime.fromtimestamp(seconds, UTC).strftime("%Y-%m-%dT%H:%M:%S")
        + f".{remainder:09d}Z"
    )


def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    if len(pairs) != len({key for key, _ in pairs}):
        raise CleanupError("duplicate keys in worktree state")
    return dict(pairs)


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(), object_pairs_hook=unique)
    if not isinstance(value, dict):
        raise CleanupError(f"expected JSON object: {path}")
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, name = tempfile.mkstemp(prefix=".worktree-", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, ensure_ascii=True, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        sync_directory(path.parent)
    finally:
        Path(name).unlink(missing_ok=True)


def sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def locked(directory: Path) -> Iterator[None]:
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(
        directory / "cleanup.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600
    )
    with os.fdopen(fd, "w") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise Busy("another worktree scan/cleanup holds cleanup.lock") from exc
        yield


class State:
    def __init__(self, directory: Path, repo: Path) -> None:
        self.directory = directory
        self.path = directory / "worktrees.json"
        self._repo = str(repo)
        self.data: dict[str, Any] = (
            read_json(self.path)
            if self.path.exists()
            else {
                "schema_version": 2,
                "repo": self._repo,
                "records": {},
            }
        )
        self._validate(self.data)

    def _validate(self, data: object) -> None:
        if (
            not isinstance(data, dict)
            or data.keys() != {"schema_version", "repo", "records"}
            or type(data["schema_version"]) is not int
            or data["schema_version"] not in {1, 2}
            or data["repo"] != self._repo
            or not isinstance(data["records"], dict)
        ):
            raise CleanupError("unknown, malformed or foreign worktree state")
        for key, row in data["records"].items():
            error = f"malformed worktree record: {key}"
            if (
                not isinstance(row, dict)
                or not isinstance(key, str)
                or re.fullmatch(r"[0-9a-f]{64}", key) is None
                or row.get("id") != key
                or not isinstance(row.get("path"), str)
                or not isinstance(row.get("admin"), str)
                or not {"admin_identity", "directory_identity", "head"} <= row.keys()
                or not valid_file_identity(row["admin_identity"], administration=True)
                or (
                    row["directory_identity"] is not None
                    and not valid_file_identity(row["directory_identity"])
                )
                or type(row.get("created_at_ns")) is not int
                or row["created_at_ns"] < 0
                or row.get("source") not in ("birth_time", "first_observed")
                or row.get("phase")
                not in (
                    "observed",
                    "stopping",
                    "quarantined",
                    "unregistered",
                    "deleted",
                    "absent",
                    "superseded",
                    "quarantine_conflict",
                )
            ):
                raise CleanupError(error)
            try:
                created_at = utc(row["created_at_ns"])
            except (OSError, OverflowError, ValueError) as exc:
                raise CleanupError(error) from exc
            if row.get("created_at") != created_at:
                raise CleanupError(error)

    @property
    def records(self) -> dict[str, Any]:
        records: dict[str, Any] = self.data["records"]
        return records

    def save(self) -> None:
        self._validate(self.data)
        write_json(self.path, self.data)

    def log(self, row: dict[str, Any], **fields: Any) -> None:
        fd = os.open(
            self.directory / "results.jsonl",
            os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW,
            0o600,
        )
        with os.fdopen(fd, "a") as stream:
            stream.write(
                json.dumps(
                    {
                        "path": row["path"],
                        "head": row.get("head"),
                        "id": row["id"],
                        **fields,
                    }
                )
                + "\n"
            )
            stream.flush()
            os.fsync(stream.fileno())
