"""Write one verified backup of the production Web database outside D:.

A backup is assembled under a temporary name, checked, and renamed only when it
is complete. Older generations are deleted only after that, so a failed run
never reduces what can be restored.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

DATABASE = "tennis_web_dev"
ROLE = "tennis_web_builder"
DUMP = "tennis_web_dev.dump"
SUMS = "SHA256SUMS"
GENERATION = re.compile(r"[0-9]{8}T[0-9]{6}Z")
PARTIAL = ".partial-"
# Reported name, schema and table. A dump without these belongs to another database.
REQUIRED_TABLES = (("accounts", "tennis_web", "accounts"), ("matches", "public", "match_contexts"))
KEYS = (
    "TENNIS_WEB_DB_CONTAINER",
    "TENNIS_WEB_BACKUP_DIR",
    "TENNIS_WEB_BACKUP_KEEP",
    "TENNIS_WEB_C16_DIR",
    "TENNIS_WEB_MEDIA_ROOT",
)
VOLATILE = {"tmpfs", "ramfs", "overlay"}
POLL_SECONDS = 5


class BackupError(RuntimeError):
    """The backup was not made; older generations are untouched."""


class NotReady(BackupError):
    """A resource that may still be starting after a boot."""


@dataclass(frozen=True)
class Settings:
    container: str
    directory: Path
    keep: int
    c16: Path | None
    media: Path | None

    @classmethod
    def load(cls, env: Mapping[str, str]) -> Settings:
        missing = [key for key in KEYS if key not in env]
        if missing:
            raise BackupError(f"set {', '.join(missing)} (an unused source is set to empty)")
        container, directory, keep, c16, media = (env[key].strip() for key in KEYS)
        if not container:
            raise BackupError("TENNIS_WEB_DB_CONTAINER is empty")
        if not Path(directory).is_absolute():
            raise BackupError("TENNIS_WEB_BACKUP_DIR must be an absolute path")
        if not re.fullmatch(r"[1-9][0-9]*", keep):
            raise BackupError("TENNIS_WEB_BACKUP_KEEP must be a positive integer")
        return cls(
            container,
            Path(directory),
            int(keep),
            Path(c16) if c16 else None,
            Path(media) if media else None,
        )


def _command(*args: str) -> str:
    result = subprocess.run(args, capture_output=True, text=True, check=False)
    if result.returncode:
        raise BackupError(f"{args[0]} {args[1]} failed: {result.stderr.strip()}")
    return result.stdout


def _mount(path: Path) -> dict[str, str]:
    output = _command(
        "findmnt", "--json", "--output", "SOURCE,FSTYPE,MAJ:MIN", "--target", str(path)
    )
    [mount] = json.loads(output)["filesystems"]
    return dict(mount)


def check_destination(directory: Path) -> None:
    """Refuse a directory whose loss would coincide with the database's.

    The WSL disk is a file on D:, so the root filesystem counts as D:. Under an
    unmounted mount point only the root filesystem or a tmpfs would remain.
    """
    if not directory.is_dir():
        raise NotReady("TENNIS_WEB_BACKUP_DIR is not an existing directory")
    mount = _mount(directory)
    if mount["fstype"] in VOLATILE:
        raise NotReady(f"TENNIS_WEB_BACKUP_DIR is on {mount['fstype']}, not on a mounted disk")
    if mount["maj:min"] == _mount(Path("/"))["maj:min"] or mount["source"].upper().startswith("D:"):
        raise NotReady("TENNIS_WEB_BACKUP_DIR is on D:, like the database")


def check_database(container: str) -> None:
    try:
        _command("docker", "exec", container, "pg_isready", "-U", ROLE, "-d", DATABASE)
    except BackupError as exc:
        raise NotReady(f"the database is not accepting connections: {exc}") from exc


def wait_until_ready(settings: Settings, seconds: float) -> None:
    deadline = time.monotonic() + seconds
    while True:
        try:
            check_destination(settings.directory)
            check_database(settings.container)
            return
        except NotReady:
            if time.monotonic() >= deadline:
                raise
        time.sleep(POLL_SECONDS)


def _pg_restore(container: str, dump: Path, *args: str) -> str:
    with dump.open("rb") as stream:
        result = subprocess.run(
            ["docker", "exec", "-i", container, "pg_restore", *args],
            stdin=stream, capture_output=True, check=False,
        )  # fmt: skip
    if result.returncode:
        raise BackupError(
            f"the dump is not readable: {result.stderr.decode(errors='replace').strip()}"
        )
    return result.stdout.decode()


def _dump(container: str, target: Path) -> None:
    with target.open("xb") as stream:
        result = subprocess.run(
            ["docker", "exec", container, "pg_dump", "-Fc", "--no-owner", "--no-privileges",
             "-U", ROLE, "-d", DATABASE],
            stdout=stream, stderr=subprocess.PIPE, check=False,
        )  # fmt: skip
    if result.returncode:
        raise BackupError(f"pg_dump failed: {result.stderr.decode(errors='replace').strip()}")


def _check_dump(container: str, dump: Path) -> dict[str, int]:
    """Read the whole dump and count the rows that a restore would bring back."""
    # The table of contents precedes the rows, so only a full read finds a cut file.
    _pg_restore(container, dump, "--file=/dev/null")
    rows = {}
    for name, schema, table in REQUIRED_TABLES:
        script = _pg_restore(
            container, dump, "--data-only", f"--schema={schema}", f"--table={table}", "--file=-"
        )
        copy = re.search(r"^COPY [^\n]*\n(.*?)^\\\.$", script, flags=re.DOTALL | re.MULTILINE)
        if copy is None:
            raise BackupError(f"the dump has no data for {schema}.{table}")
        rows[name] = copy[1].count("\n")
    if not rows["accounts"]:
        raise BackupError("the dump has no accounts; this is not the production database")
    return rows


def _archive(source: Path, target: Path) -> None:
    if not source.is_dir():
        raise BackupError(f"{target.name}: the configured source directory does not exist")
    with tarfile.open(target, "x", dereference=True) as archive:
        archive.add(source, arcname=".")


def _digest(path: Path) -> str:
    """Read back what reached the disk, so that the listed sum describes the file."""
    with path.open("rb") as stream:
        os.fsync(stream.fileno())
        os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def generations(directory: Path) -> list[Path]:
    """Complete backups, oldest first. Anything else is never listed or deleted."""
    return sorted(
        path
        for path in directory.iterdir()
        if GENERATION.fullmatch(path.name) and (path / SUMS).is_file()
    )


def create(
    settings: Settings, now: Callable[[], datetime] = lambda: datetime.now(UTC)
) -> tuple[Path, dict[str, int]]:
    directory = settings.directory
    name = now().strftime("%Y%m%dT%H%M%SZ")
    target, partial = directory / name, directory / f"{PARTIAL}{name}"
    if target.exists():
        raise BackupError(f"{name} already exists")
    partial.mkdir(mode=0o700)
    try:
        if partial.stat().st_mode & 0o077:  # For example a Windows drive.
            raise BackupError("TENNIS_WEB_BACKUP_DIR is on a disk that does not keep file permissions")
        _dump(settings.container, partial / DUMP)
        if settings.c16 is not None:
            _archive(settings.c16, partial / "c16.tar")
        if settings.media is not None:
            _archive(settings.media, partial / "media.tar")
        # Before the check: a file that changes later no longer matches its sum.
        sums = {path.name: _digest(path) for path in sorted(partial.iterdir())}
        rows = _check_dump(settings.container, partial / DUMP)
        with (partial / SUMS).open("x", encoding="ascii") as stream:
            stream.writelines(f"{digest}  {name}\n" for name, digest in sums.items())
            stream.flush()
            os.fsync(stream.fileno())
        _sync_directory(partial)
        partial.rename(target)
    except BaseException:
        shutil.rmtree(partial)
        raise
    _sync_directory(directory)
    return target, rows


def run(settings: Settings, wait: float) -> dict[str, object]:
    wait_until_ready(settings, wait)
    with (settings.directory / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise BackupError("another backup is running") from exc
        # Only a killed run leaves these behind, and the lock shows that it is gone.
        for leftover in settings.directory.glob(f"{PARTIAL}*"):
            shutil.rmtree(leftover)
        backup, rows = create(settings)
        complete = generations(settings.directory)
        if complete[-1] != backup:
            raise BackupError(
                f"{backup.name} was written, but {complete[-1].name} is dated later. "
                "Nothing was deleted; check the clock and rename the later one"
            )
        expired = complete[: -settings.keep]
        for path in expired:
            shutil.rmtree(path)
        return {
            "outcome": "success",
            "backup": backup.name,
            "rows": rows,
            "bytes": {path.name: path.stat().st_size for path in sorted(backup.iterdir())},
            "deleted": [path.name for path in expired],
            "generations": len(generations(settings.directory)),
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tl web-backup", description=__doc__)
    parser.add_argument("command", choices=("run",), help="write one backup and expire old ones")
    parser.add_argument(
        "--wait", type=float, default=0, metavar="SECONDS",
        help="how long to wait for the database and the disk after a boot",
    )  # fmt: skip
    args = parser.parse_args(argv)
    os.umask(0o077)
    try:
        report = run(Settings.load(os.environ), args.wait)
    except (BackupError, OSError, tarfile.TarError) as exc:
        print(json.dumps({"outcome": "failed", "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps(report))
    return 0
