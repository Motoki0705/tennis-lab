"""The project folder on Google Drive, and its comparison with local content."""

from __future__ import annotations

import re
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

# The Drive client is shared with training and with the worker on a Colab VM.
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from src.utils.google_drive import (  # noqa: E402
    DriveClient,
    DriveError,
    DriveFile,
    DriveLogin,
    LocalHashes,
)

DEFAULT_REMOTE_ROOT = "gdrive:tennis_lab"
DEFAULT_CONFIG = "~/.config/tennis-lab/rclone-drive.conf"


class MissingPath(DriveError):
    """Nothing is stored at the requested Drive path."""

    def __init__(self, target: DrivePath) -> None:
        super().__init__(f"Drive path does not exist: {target.path}")
        self.target = target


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

    def __call__(self, state: Mapping[str, int]) -> None:
        passed = time.monotonic() - self.shown_at
        if passed < 60:
            return
        done, total = state["bytes"], state["total_bytes"]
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

    ``line`` starts with the project folder and holds what exists on the way.
    """

    path: str
    line: tuple[DriveFile, ...]

    @property
    def name(self) -> str:
        return PurePosixPath(self.path).name

    @property
    def exists(self) -> bool:
        return len(self.line) == len(PurePosixPath(self.path).parts) + 1

    @property
    def entry(self) -> DriveFile:
        """What is stored at the path; asking for it when there is nothing fails."""
        if not self.exists:
            raise MissingPath(self)
        return self.line[-1]

    @property
    def folder(self) -> DriveFile:
        """The entry itself, or else the deepest existing folder on the way to it."""
        return next(file for file in reversed(self.line) if file.directory)

    @property
    def folder_path(self) -> str:
        parts = PurePosixPath(self.path).parts
        return str(PurePosixPath(*parts[: self.line.index(self.folder)]))

    @property
    def below_folder(self) -> PurePosixPath:
        """The part of the path that ``folder`` does not cover."""
        return PurePosixPath(self.path).relative_to(self.folder_path)


class DriveBackend:
    """Find and read entries below one project folder, and nothing above it."""

    def __init__(self, *, remote_root: str, config_path: Path) -> None:
        self.config_path = config_path.expanduser().resolve()
        if not self.config_path.is_file():
            raise DriveError(
                f"rclone configuration file does not exist: {self.config_path}"
            )
        self.remote_root = self._validate_remote_root(remote_root)
        remote, self.root = self.remote_root.split(":", 1)
        self.client = DriveClient(DriveLogin.read(self.config_path, remote))

    @staticmethod
    def _validate_remote_root(remote_root: str) -> str:
        remote_name, _, root_path = remote_root.partition(":")
        path = PurePosixPath(root_path)
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_. -]*", remote_name) or not (
            path.parts
        ):
            raise DriveError(
                f"Invalid remote root: {remote_root!r}. Expected the name of a remote "
                "and the project folder, such as gdrive:tennis_lab."
            )
        if (
            path.is_absolute()
            or ".." in path.parts
            or any(character in root_path for character in "\n\r\\")
        ):
            raise DriveError(f"Unsafe remote root: {remote_root!r}")
        return f"{remote_name}:{path.as_posix()}"

    @staticmethod
    def normalize_relative(relative_path: str) -> str:
        """Validate and normalize a Drive-root-relative POSIX path."""
        if any(character in relative_path for character in ("\n", "\r", "\\", ":")):
            raise DriveError(f"Unsafe Drive-relative path: {relative_path}")
        path = PurePosixPath(relative_path)
        if path.is_absolute() or ".." in path.parts:
            raise DriveError(f"Unsafe Drive-relative path: {relative_path}")
        return path.as_posix()

    def absolute(self, path: str) -> str:
        """Return the path of a project-relative path from the top of My Drive."""
        return str(PurePosixPath(self.root, path))

    def locate(self, relative_path: str) -> DrivePath:
        """Follow one path, which does not have to exist."""
        return self.locate_all([relative_path])[0]

    def locate_all(self, relative_paths: Sequence[str]) -> list[DrivePath]:
        """Follow several paths together, which takes as long as the deepest one.

        This is a preflight/readback check, not a lock against other Drive clients.
        """
        paths = [self.normalize_relative(path) for path in relative_paths]
        found = self.client.follow([self.absolute(path) for path in paths])
        above = len(PurePosixPath(self.root).parts) - 1
        if any(len(line) <= above for line in found):
            raise DriveError(f"Drive project root does not exist: {self.remote_root}")
        return [
            self._reached(path, line[above:])
            for path, line in zip(paths, found, strict=True)
        ]

    def look_again(self, target: DrivePath) -> DrivePath:
        """Follow a path below the project folder again, but only its last part.

        It starts at the last known folder that holds the entry, or should hold it.
        """
        known = target.line[:-1] if target.exists else target.line
        parts = PurePosixPath(target.path).parts
        above, below = parts[: len(known) - 1], parts[len(known) - 1 :]
        [found] = self.client.follow(
            [str(PurePosixPath(*below))],
            known[-1].id,
            path=self.absolute(str(PurePosixPath(*above))),
        )
        return self._reached(target.path, [*known, *found])

    def _reached(self, path: str, line: Sequence[DriveFile]) -> DrivePath:
        target = DrivePath(path, tuple(line))
        if not line[-1].directory and (not target.exists or path == "."):
            place = "/".join(PurePosixPath(path).parts[: len(line) - 1])
            raise DriveError(
                f"Path component is not a directory: {place or self.remote_root}"
            )
        return target

    def tree(self, target: DrivePath) -> dict[str, DriveFile]:
        """Read everything below a folder, refusing names that are not unique."""
        folder, path = target.folder.id, target.path
        entries: dict[str, DriveFile] = self.client.tree(folder, path=path)
        return entries

    def content(self, target: DrivePath) -> dict[str, DriveFile]:
        """Map a file to itself as ".", and a folder to everything below it."""
        return self.tree(target) if target.entry.directory else {".": target.entry}


def check_identity(target: DrivePath, expected: str | None) -> None:
    """Refuse a path whose Drive ID is no longer the one the caller verified."""
    found = target.entry.id
    if expected is not None and found != expected:
        raise DriveError(f"Drive ID changed: expected {expected}, found {found}")


def require_verifiable(items: Mapping[str, DriveFile]) -> None:
    """Refuse entries whose content cannot be transferred and compared."""
    names = [n for n, item in items.items() if not item.directory and not item.md5]
    if names:
        raise DriveError(
            "Drive reports no content hash for these entries. They are Google "
            f"documents or shortcuts, not files: {shorten(names)}"
        )


def resolve_local(path_text: str, *, must_exist: bool) -> Path:
    """Return an absolute local path that is not itself a symbolic link."""
    requested = Path(path_text).expanduser()
    if requested.is_symlink():
        raise DriveError(
            f"Local paths cannot be symbolic links: {path_text} -> {requested.resolve()}"
        )
    resolved = requested.resolve(strict=False)
    if must_exist and not resolved.exists():
        raise DriveError(f"Local path does not exist: {path_text}")
    return resolved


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
    drive: Mapping[str, DriveFile],
    hashes: LocalHashes,
    *,
    finished: Callable[[str], None] = lambda name: None,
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
        elif item.md5 is None:
            unverifiable.append(name)
        elif path.stat().st_size != item.size or hashes(path) != item.md5:
            changed.append(name)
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
