"""Drive paths, listings, and content comparison on top of rclone."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

DEFAULT_REMOTE_ROOT = "gdrive:tennis_lab"
DEFAULT_CONFIG = "~/.config/tennis-lab/rclone-drive.conf"
# Strongest first. Drive reports MD5; rclone 1.65 and later add SHA-1 and SHA-256.
HASH_TYPES = ("sha256", "sha1", "md5")
HASH_ARGUMENTS = (
    "--hash",
    *(argument for name in HASH_TYPES for argument in ("--hash-type", name)),
)
# rclone's default pacing protects its shared OAuth client; this project has its own.
_PACING_ARGUMENTS = ("--drive-pacer-min-sleep", "10ms")
# A connection to Drive can fall silent. rclone would wait five minutes before a
# copy continues where it stopped, or cat fails. Do not shorten that for writing:
# Drive may still be working on the request, and repeating it could store a copy twice.
READING_ARGUMENTS = ("--timeout", "60s")
LISTING_ARGUMENTS = ("--checkers", "32", *_PACING_ARGUMENTS, *READING_ARGUMENTS)
TRANSFER_ARGUMENTS = ("--transfers", "8", *_PACING_ARGUMENTS)


class DriveToolError(RuntimeError):
    """Raised when an rclone operation is unsafe or fails.

    ``details`` are added to the error JSON to show how to continue.
    """

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.details: dict[str, Any] = {}


class MissingPath(DriveToolError):
    """Nothing is stored at the requested Drive path."""

    def __init__(self, target: DrivePath) -> None:
        super().__init__(f"Drive path does not exist: {target.path}")
        self.target = target


class SameName(DriveToolError):
    """Drive holds several entries under one path, so a path cannot select one."""

    def __init__(self, path: str, identifiers: Sequence[str | None]) -> None:
        super().__init__(f"Ambiguous Drive path {path}; IDs={list(identifiers)}")
        self.details = {
            "next_step": "Compare them with `drive.py list` on their folder, and ask "
            "the user which one is right. Rename or remove the others in Google "
            "Drive in the browser; this command cannot select one of them"
        }


def readable_size(size: float) -> str:
    """Format a byte count for people."""
    if size < 1000:
        return f"{size:.0f}B"
    value, units = size / 1000, ["KB", "MB", "GB", "TB"]
    while value >= 999.95 and len(units) > 1:
        value, units = value / 1000, units[1:]
    return f"{value:.1f}{units[0]}"


class ProgressLines:
    """Print one line a minute, which tells a long transfer from a stuck one."""

    def __init__(self) -> None:
        self.shown_at = time.monotonic()
        self.shown_bytes = 0

    def __call__(self, stats: Mapping[str, Any]) -> None:
        passed = time.monotonic() - self.shown_at
        if passed < 60:
            return
        done, total = stats.get("bytes") or 0, stats.get("totalBytes") or 0
        speed = (done - self.shown_bytes) / passed
        pace = "no data in the last minute; trying again by itself"
        if speed > 0:
            left = (total - done) / speed / 60 + 1
            pace = f"{readable_size(speed)}/s, about {left:.0f} min left"
        line = f"# {readable_size(done)} of {readable_size(total)}, {pace}"
        print(line, file=sys.stderr, flush=True)
        self.shown_at += passed
        self.shown_bytes = done


@dataclass(frozen=True)
class DrivePath:
    """Where one project-relative path leads, checked for same-named entries.

    ``folder`` addresses the deepest existing folder by its Drive ID. Reading and
    writing below it cannot be redirected to a same-named folder, and rclone does
    not have to look the ancestors up again.
    """

    path: str
    entry: dict[str, Any] | None
    folder: str
    folder_path: str
    name: str
    below: list[dict[str, Any]]

    @property
    def is_directory(self) -> bool:
        return self.entry is not None and bool(self.entry.get("IsDir"))

    @property
    def id(self) -> str | None:
        return self.entry.get("ID") if self.entry else None

    @property
    def location(self) -> str:
        """The rclone location of this path, whether or not it exists yet."""
        return join_location(self.folder, self.name) if self.name else self.folder


@dataclass(frozen=True)
class Item:
    """What a verified copy of one Drive entry has to equal."""

    directory: bool
    size: int | None = None
    hashes: Mapping[str, str] = field(default_factory=dict)
    id: str | None = None
    modified: str | None = None

    @classmethod
    def of(cls, entry: Mapping[str, Any]) -> Item:
        identifier, modified = entry.get("ID"), entry.get("ModTime")
        if entry.get("IsDir"):
            return cls(True, id=identifier, modified=modified)
        size = entry.get("Size")
        known_size = size if type(size) is int and size >= 0 else None
        return cls(False, known_size, content_hashes(entry), identifier, modified)

    @property
    def digest(self) -> tuple[str, str] | None:
        """The strongest hash, or None when the content cannot be verified."""
        if self.size is None:
            return None
        return next(
            ((name, self.hashes[name]) for name in HASH_TYPES if name in self.hashes),
            None,
        )


class RcloneBackend:
    """Execute rclone while constraining all remote paths to one root."""

    def __init__(
        self,
        *,
        remote_root: str,
        executable: str,
        config_path: Path,
        timeout: int = 3600,
    ) -> None:
        self.config_path = config_path.expanduser().resolve()
        if not self.config_path.is_file():
            raise DriveToolError(
                f"rclone configuration file does not exist: {self.config_path}"
            )
        if shutil.which(executable) is None:
            raise DriveToolError(
                f"rclone executable not found: {executable}. Install rclone first."
            )
        self.executable = executable
        self.remote_root = self._validate_remote_root(remote_root)
        if timeout < 1:
            raise DriveToolError("timeout must be positive")
        self.timeout = timeout

    @staticmethod
    def _validate_remote_root(remote_root: str) -> str:
        if "\n" in remote_root or "\r" in remote_root:
            raise DriveToolError("The rclone remote root cannot contain newlines.")
        if ":" not in remote_root:
            raise DriveToolError(
                f"Invalid rclone remote root: {remote_root}. Expected remote:path."
            )
        remote_name, root_path = remote_root.split(":", maxsplit=1)
        if (
            not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_. -]*", remote_name)
            or not root_path
            or root_path == "/"
        ):
            raise DriveToolError(
                "The rclone remote root must include a remote name and a non-root path."
            )
        if ".." in PurePosixPath(root_path).parts or "\\" in root_path:
            raise DriveToolError(f"Unsafe rclone remote root: {remote_root}")
        return f"{remote_name}:{root_path.rstrip('/')}"

    @staticmethod
    def normalize_relative(relative_path: str) -> str:
        """Validate and normalize a Drive-root-relative POSIX path."""
        if any(character in relative_path for character in ("\n", "\r", "\\", ":")):
            raise DriveToolError(f"Unsafe Drive-relative path: {relative_path}")
        path = PurePosixPath(relative_path)
        if path.is_absolute() or ".." in path.parts:
            raise DriveToolError(f"Unsafe Drive-relative path: {relative_path}")
        return path.as_posix()

    def remote_path(self, relative_path: str) -> str:
        """Return an rclone path below the configured remote root."""
        normalized = self.normalize_relative(relative_path)
        if normalized == ".":
            return self.remote_root
        return f"{self.remote_root}/{normalized}"

    def locate(self, relative_path: str, *, depth: int = 0) -> DrivePath:
        """Follow one path; ``entry`` is None when nothing is stored there."""
        return self.locate_all([relative_path], depth=depth)[0]

    def require(self, relative_path: str, *, depth: int = 0) -> DrivePath:
        """Follow one path that has to exist."""
        target = self.locate(relative_path, depth=depth)
        if target.entry is None:
            raise MissingPath(target)
        return target

    def locate_all(
        self, relative_paths: Sequence[str], *, depth: int = 0
    ) -> list[DrivePath]:
        """Follow paths from the top of the remote in one rclone process.

        rclone silently picks one of several same-named Drive entries. The walk
        lists every folder on the way instead, so each component is matched
        against all entries that share its name. ``depth`` more levels are listed
        below the targets. This is a preflight/readback check, not an atomic lock
        against other Drive clients.
        """
        remote, root = self.remote_root.split(":", 1)
        base = PurePosixPath(root).parts
        wanted = [
            (path, base + PurePosixPath(path).parts)
            for path in map(self.normalize_relative, relative_paths)
        ]
        include: dict[str, None] = {}
        for _, parts in wanted:
            pattern = ""
            for part in parts:
                pattern += "/" + re.sub(r"([\\*?\[\]{}])", r"\\\1", part)
                include[pattern] = None
            include[f"{pattern}/**"] = None
        listing = self.entries(
            f"{remote}:",
            depth=max(len(parts) for _, parts in wanted) + depth,
            hashes=True,
            include=include,
        )
        found: dict[str, list[dict[str, Any]]] = {}
        for entry in listing:
            found.setdefault(entry["Path"], []).append(entry)
        return [self._follow(path, parts, len(base), found) for path, parts in wanted]

    def _follow(
        self,
        path: str,
        parts: tuple[str, ...],
        base: int,
        found: Mapping[str, list[dict[str, Any]]],
    ) -> DrivePath:
        remote = self.remote_root.split(":", 1)[0]
        folder = f"{remote}:"
        entry: dict[str, Any] | None = None
        for index, name in enumerate(parts):
            current = "/".join(parts[: index + 1])
            parent = "/".join(parts[base:index]) or "."
            matches = found.get(current, [])
            if len(matches) > 1:
                raise SameName(
                    f"{remote}:{current}", [item.get("ID") for item in matches]
                )
            if not matches:
                if index < base:
                    raise DriveToolError(
                        f"Drive project root does not exist: {self.remote_root}"
                    )
                return DrivePath(
                    path, None, folder, parent, "/".join(parts[index:]), []
                )
            entry = matches[0]
            if not entry.get("IsDir"):
                if index < len(parts) - 1:
                    raise DriveToolError(
                        f"Path component is not a directory: {remote}:{current}"
                    )
                return DrivePath(path, entry, folder, parent, name, [])
            identifier = str(entry.get("ID") or "").split("\t")[0]
            folder = (
                f"{remote},root_folder_id={identifier}:"
                if identifier
                else f"{remote}:{current}"
            )
        prefix = "/".join(parts) + "/"
        below = [
            {**item, "Path": listed.removeprefix(prefix)}
            for listed, items in found.items()
            if listed.startswith(prefix)
            for item in items
        ]
        return DrivePath(path, entry, folder, path, "", below)

    def entries(
        self,
        location: str,
        *,
        depth: int | None = None,
        hashes: bool = False,
        include: Iterable[str] = (),
    ) -> list[dict[str, Any]]:
        """List a folder recursively in one process, duplicates included."""
        arguments = ["lsjson", location, "--recursive", *LISTING_ARGUMENTS]
        if depth is not None:
            arguments.extend(("--max-depth", str(depth)))
        if hashes:
            arguments.extend(HASH_ARGUMENTS)
        for pattern in include:
            arguments.extend(("--include", pattern))
        values = self.json(arguments)
        if not isinstance(values, list) or not all(
            isinstance(item, dict) and isinstance(item.get("Path"), str)
            for item in values
        ):
            raise DriveToolError("rclone returned an unexpected listing")
        return values

    def tree(self, folder: DrivePath) -> dict[str, Item]:
        """Read everything below a folder, refusing names that are not unique."""
        items: dict[str, Item] = {}
        for entry in self.entries(folder.location, hashes=True):
            name = listed_name(entry["Path"])
            if name in items:
                raise SameName(
                    f"{folder.path}/{name}", [items[name].id, entry.get("ID")]
                )
            items[name] = Item.of(entry)
        for name in items:
            for parent in PurePosixPath(name).parents:
                if (
                    str(parent) != "."
                    and not items.get(str(parent), Item(False)).directory
                ):
                    raise DriveToolError(
                        f"Missing or conflicting Drive folder: {folder.path}/{parent}"
                    )
        return items

    def copy(
        self,
        source: str,
        destination: str,
        *,
        names: Iterable[str] | None = None,
        progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        """Copy a whole folder, or only the named files below it, in one process."""
        arguments = ["copy", source, destination, *READING_ARGUMENTS]
        if names is None:
            self.transfer(arguments, progress)
            return
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", suffix=".txt"
        ) as listing:
            for name in names:
                if "\n" in name or "\r" in name:
                    raise DriveToolError(
                        f"Cannot transfer a name with newlines: {name!r}"
                    )
                listing.write(name + "\n")
            listing.flush()
            arguments.extend(("--files-from-raw", listing.name))
            self.transfer(arguments, progress)

    def command(self, arguments: Sequence[str]) -> list[str]:
        """Build an rclone command using the explicitly selected configuration."""
        return [self.executable, "--config", str(self.config_path), *arguments]

    def _timed_out(self, arguments: Sequence[str]) -> DriveToolError:
        return DriveToolError(
            f"rclone {arguments[0]} timed out after {self.timeout}s. Raise "
            "--timeout-seconds; download and upload continue where they stopped."
        )

    def run(self, arguments: Sequence[str]) -> str:
        """Run one rclone command and return what it prints."""
        try:
            result = subprocess.run(
                self.command(arguments),
                text=True,
                capture_output=True,
                check=False,
                stdin=subprocess.DEVNULL,
                timeout=self.timeout,
            )
        except subprocess.TimeoutExpired as error:
            raise self._timed_out(arguments) from error
        except OSError as error:
            raise DriveToolError(f"Could not execute rclone: {error}") from error
        if result.returncode != 0:
            message = (result.stderr or result.stdout).strip()
            raise DriveToolError(f"rclone {arguments[0]} failed: {message}")
        return result.stdout

    def transfer(
        self,
        arguments: Sequence[str],
        progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        """Run one rclone command that changes files, following its statistics."""
        report = progress if progress is not None else ProgressLines()
        command = self.command(
            [
                *arguments,
                *TRANSFER_ARGUMENTS,
                "--use-json-log",
                "--stats",
                "1s",
                "--stats-log-level",
                "NOTICE",
            ]
        )
        timed_out = threading.Event()
        messages = ""
        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )
        except OSError as error:
            raise DriveToolError(f"Could not execute rclone: {error}") from error

        def stop() -> None:
            timed_out.set()
            process.kill()

        timer = threading.Timer(self.timeout, stop)
        timer.start()
        with process:
            try:
                assert process.stderr is not None
                for line in process.stderr:
                    try:
                        value = json.loads(line)
                    except ValueError:
                        value = None
                    if not isinstance(value, dict):
                        value = {"msg": line}
                    if isinstance(value.get("stats"), dict):
                        report(value["stats"])
                        continue
                    message = f"{str(value.get('msg', line)).strip()}\n"
                    messages = (messages + message)[-4000:]
                    sys.stderr.write(message)
                returncode = process.wait()
            except BaseException:
                process.kill()
                raise
            finally:
                timer.cancel()
        if timed_out.is_set():
            raise self._timed_out(arguments)
        if returncode != 0:
            message = messages.strip() or f"exit code {returncode}"
            raise DriveToolError(f"rclone {arguments[0]} failed: {message}")

    def json(self, arguments: Sequence[str]) -> Any:
        """Run rclone and decode its JSON response."""
        try:
            return json.loads(self.run(arguments))
        except json.JSONDecodeError as exc:
            raise DriveToolError("rclone returned invalid JSON.") from exc

    def read(self, location: str, *options: str) -> bytes:
        """Return the bytes of one small file, or of the range the options select."""
        try:
            result = subprocess.run(
                self.command(["cat", location, *options, *READING_ARGUMENTS]),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                check=False,
                timeout=self.timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise DriveToolError(f"rclone cat timed out after {self.timeout}s") from exc
        if result.returncode != 0:
            message = result.stderr.decode(errors="replace").strip()
            raise DriveToolError(f"rclone cat failed: {message}")
        return result.stdout

    def sha256(self, location: str) -> str:
        """Stream one remote file of any size through SHA-256."""
        digest = hashlib.sha256()
        # A file-backed stderr prevents deadlock while the checksum streams stdout.
        with (
            tempfile.TemporaryFile() as errors,
            subprocess.Popen(
                self.command(["cat", location, *READING_ARGUMENTS]),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=errors,
            ) as process,
        ):
            timer = threading.Timer(self.timeout, process.kill)
            timer.start()
            try:
                assert process.stdout is not None
                stdout = process.stdout
                for chunk in iter(lambda: stdout.read(1024 * 1024), b""):
                    digest.update(chunk)
                returncode = process.wait()
            finally:
                timer.cancel()
            if returncode != 0:
                errors.seek(0)
                message = errors.read().decode(errors="replace").strip()
                raise DriveToolError(f"rclone cat failed or timed out: {message}")
        return digest.hexdigest()


def join_location(folder: str, name: str) -> str:
    """Append a relative name to an rclone location."""
    return folder + ("" if folder.endswith(":") else "/") + name


def listed_name(value: str) -> str:
    """Constrain a listed name to its subtree while preserving punctuation."""
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or ".." in path.parts
        or "\\" in value
        or path.as_posix() != value
        or value == "."
    ):
        raise DriveToolError(f"Unsafe name in a Drive listing: {value!r}")
    return value


def content_hashes(entry: Mapping[str, Any]) -> dict[str, str]:
    """Normalize the hashes of one rclone entry to lower-case names and digests."""
    hashes = entry.get("Hashes")
    if not isinstance(hashes, dict):
        return {}
    named = {
        str(name).casefold().replace("-", ""): str(digest).casefold()
        for name, digest in hashes.items()
        if digest
    }
    return {name: named[name] for name in HASH_TYPES if name in named}


def check_identity(target: DrivePath, expected: str | None) -> None:
    """Refuse a path whose Drive ID is no longer the one the caller verified."""
    if expected is not None and target.id != expected:
        raise DriveToolError(
            f"Drive ID changed: expected {expected}, found {target.id}"
        )


def require_verifiable(items: Mapping[str, Item]) -> Mapping[str, Item]:
    """Refuse files that could be copied but never be proven identical."""
    missing = [
        name for name, item in items.items() if not item.directory and not item.digest
    ]
    if missing:
        raise DriveToolError(
            f"Drive reports no size/content hashes, so these files cannot be verified: {shorten(missing)}"
        )
    return items


def resolve_local(path_text: str, *, must_exist: bool) -> Path:
    """Return an absolute local path that is not itself a symbolic link."""
    requested = Path(path_text).expanduser()
    if requested.is_symlink():
        raise DriveToolError(
            f"Local paths cannot be symbolic links: {path_text} -> {requested.resolve()}"
        )
    resolved = requested.resolve(strict=False)
    if must_exist and not resolved.exists():
        raise DriveToolError(f"Local path does not exist: {path_text}")
    return resolved


def local_tree(root: Path) -> dict[str, Path]:
    """Map every regular file and directory below a local folder to its path."""
    paths: dict[str, Path] = {}
    for current, directories, files in os.walk(root):
        for name in (*directories, *files):
            path = Path(current) / name
            if path.is_symlink():
                raise DriveToolError(
                    f"Symbolic links are not supported for transfer: {path}"
                )
            if not (path.is_file() or path.is_dir()):
                raise DriveToolError(
                    f"Only regular files and directories are supported: {path}"
                )
            paths[path.relative_to(root).as_posix()] = path
    return paths


class LocalHashes:
    """Digests of local files; an unchanged file is read once per command."""

    def __init__(
        self,
        *,
        also: Iterable[str] = (),
        progress: Callable[[str, int], None] | None = None,
    ) -> None:
        self.also = frozenset(also)
        self.progress = progress
        self._known: dict[Path, tuple[tuple[int, int, int], dict[str, str]]] = {}

    def __call__(self, name: str, path: Path, algorithm: str) -> str:
        status = path.stat()
        state = (status.st_ino, status.st_size, status.st_mtime_ns)
        known_state, digests = self._known.get(path, (None, {}))
        if known_state != state or algorithm not in digests:
            hashers = {key: hashlib.new(key) for key in {algorithm, *self.also}}
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    for hasher in hashers.values():
                        hasher.update(chunk)
                    if self.progress is not None:
                        self.progress(name, len(chunk))
            digests = {key: hasher.hexdigest() for key, hasher in hashers.items()}
            self._known[path] = state, digests
        return digests[algorithm]


@dataclass(frozen=True)
class Comparison:
    """Names that keep a local tree and a Drive tree from being identical."""

    changed: list[str]
    missing_on_drive: list[str]
    extra_on_drive: list[str]
    unverifiable: list[str]

    @property
    def matches(self) -> bool:
        return not (
            self.changed
            or self.missing_on_drive
            or self.extra_on_drive
            or self.unverifiable
        )

    def __str__(self) -> str:
        groups = {
            "different content": self.changed,
            "only local": self.missing_on_drive,
            "only on Drive": self.extra_on_drive,
            "no hash on Drive": self.unverifiable,
        }
        return "; ".join(
            f"{label}: {shorten(names)}" for label, names in groups.items() if names
        )


def compare(
    local: Mapping[str, Path],
    drive: Mapping[str, Item],
    hashes: LocalHashes,
    *,
    finished: Callable[[str], None] | None = None,
) -> Comparison:
    """Compare local bytes with the sizes and hashes Drive reported."""
    changed, unverifiable = [], []
    for name in sorted(local.keys() & drive.keys()):
        path, item = local[name], drive[name]
        if item.directory:
            if not path.is_dir():
                changed.append(name)
            continue
        if not path.is_file():
            changed.append(name)
        elif item.digest is None:
            unverifiable.append(name)
        elif (
            path.stat().st_size != item.size
            or hashes(name, path, item.digest[0]) != item.digest[1]
        ):
            changed.append(name)
        if finished is not None:
            finished(name)
    return Comparison(
        changed=changed,
        missing_on_drive=sorted(local.keys() - drive.keys()),
        extra_on_drive=sorted(drive.keys() - local.keys()),
        unverifiable=unverifiable,
    )


def shorten(names: Sequence[str], limit: int = 10) -> str:
    """Join names for a message without letting it grow with the tree."""
    rest = len(names) - limit
    return ", ".join(names[:limit]) + (f" (+{rest} more)" if rest > 0 else "")
