"""Verified uploads and downloads.

Bytes that have not been compared with Drive's own hashes never appear at a
download destination: they wait in a hidden sibling folder, from which an
interrupted command also continues.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from functools import partial
from pathlib import Path, PurePosixPath
from typing import Any

from drive_core import (
    Comparison,
    DrivePath,
    DriveToolError,
    Item,
    LocalHashes,
    RcloneBackend,
    check_identity,
    compare,
    listed_name,
    local_tree,
    require_verifiable,
    resolve_local,
    shorten,
)

Progress = Callable[..., None]


class TransferMismatch(DriveToolError):
    """The transferred bytes are not what Drive listed before the transfer."""


@contextmanager
def _staging(destination: Path) -> Iterator[Path]:
    """Hold the hidden folder where one destination's unverified bytes wait.

    A failure leaves the fetched files there for the next run to continue from.
    """
    stage = destination.with_name(f".{destination.name}.drive-download")
    stage.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(stage, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise DriveToolError(
                f"Another download to {destination} is still running"
            ) from error
        if not stage.exists() or not os.path.samestat(
            stage.stat(), os.fstat(descriptor)
        ):
            raise DriveToolError(
                f"Another download to {destination} has just finished; run this again"
            )
        try:
            yield stage
        except DriveToolError as error:
            if any(path.is_file() for path in stage.rglob("*")):
                error.details["partial_download"] = str(stage)
            else:
                shutil.rmtree(stage)
            raise
    finally:
        os.close(descriptor)


def _fetch(
    backend: RcloneBackend,
    source: DrivePath,
    items: Mapping[str, Item],
    stage: Path,
    *,
    everything: bool,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> None:
    """Bring the staging folder to exactly the listed names, reusing its files."""
    for name, path in sorted(local_tree(stage).items(), reverse=True):
        if name not in items or items[name].directory != path.is_dir():
            shutil.rmtree(path) if path.is_dir() else path.unlink()
    names = [name for name, item in items.items() if not item.directory]
    if names:
        backend.copy(
            source.folder,
            str(stage),
            names=None if everything else names,
            progress=progress,
        )
    for name, item in items.items():
        if item.directory:
            (stage / name).mkdir(parents=True, exist_ok=True)


def _check_stage(stage: Path, result: Comparison) -> None:
    """Drop bytes that failed the comparison so that a rerun fetches them again."""
    if result.matches:
        return
    for name in result.changed:
        (stage / name).unlink(missing_ok=True)
    raise TransferMismatch(f"Downloaded content differs from Drive; {result}")


def _with_parents(items: Mapping[str, Item], names: Iterable[str]) -> dict[str, Item]:
    wanted = {
        str(path)
        for name in names
        for path in (PurePosixPath(name), *PurePosixPath(name).parents)
    }
    return {name: item for name, item in items.items() if name in wanted}


def select(items: Mapping[str, Item], patterns: Sequence[str]) -> dict[str, Item]:
    """Choose files by name, trailing path, or glob; a folder selects its content."""
    chosen: set[str] = set()
    for pattern in patterns:
        if not pattern.strip("/"):
            raise DriveToolError(f"Invalid --include pattern: {pattern!r}")
        matched = {
            name
            for name, item in items.items()
            if not item.directory
            and any(
                path.match(pattern.rstrip("/"))
                for path in (
                    PurePosixPath("/", name),
                    *PurePosixPath("/", name).parents,
                )
                if path.name
            )
        }
        if not matched:
            raise DriveToolError(f"--include {pattern} matches no file in the source")
        chosen |= matched
    return _with_parents(items, chosen)


def _refuse_other_kinds(paths: Mapping[str, Path], items: Mapping[str, Item]) -> None:
    """Stop before a file would replace a folder; Drive would even keep both."""
    names = sorted(
        name
        for name in paths.keys() & items.keys()
        if paths[name].is_dir() != items[name].directory
    )
    if names:
        raise DriveToolError(
            f"Nothing was changed. A file on one side is a folder on the other: "
            f"{shorten(names)}. Rename one of them, or choose another destination."
        )


def _totals(items: Mapping[str, Item], prefix: str) -> dict[str, int]:
    files = [item for item in items.values() if not item.directory]
    return {
        f"{prefix}_files": len(files),
        f"{prefix}_bytes": sum(item.size or 0 for item in files),
    }


def download(
    backend: RcloneBackend,
    source: str,
    destination: str,
    *,
    include: Sequence[str] = (),
    overwrite: bool = False,
    dry_run: bool = False,
    expected_id: str | None = None,
) -> dict[str, Any]:
    """Make the destination hold verified copies of the source.

    Local files that are already identical are kept, so repeating a command is
    cheap and an interrupted one continues. A file that Drive replaces while it
    is being transferred is listed and fetched once more.
    """
    attempt = partial(
        _download_once,
        backend,
        source,
        resolve_local(destination, must_exist=False),
        include=include,
        overwrite=overwrite,
        dry_run=dry_run,
        expected_id=expected_id,
    )
    try:
        return attempt()
    except TransferMismatch:
        return attempt()


def _download_once(
    backend: RcloneBackend,
    source: str,
    local: Path,
    *,
    include: Sequence[str],
    overwrite: bool,
    dry_run: bool,
    expected_id: str | None,
) -> dict[str, Any]:
    found = backend.require(source)
    check_identity(found, expected_id)
    single = not found.is_directory
    if single and include:
        raise DriveToolError("--include selects files inside a Drive folder")
    if single and local.is_dir():
        raise DriveToolError(
            f"The source is a file but the destination is a folder; use {local / found.name}"
        )
    if not single and local.exists() and not local.is_dir():
        raise DriveToolError(
            "The source is a folder but the destination is an existing file"
        )
    if single:
        assert found.entry is not None
        items: Mapping[str, Item] = {found.name: Item.of(found.entry)}
        present = {found.name: local} if local.exists() else {}
    else:
        items = backend.tree(found)
        if include:
            items = select(items, include)
            present = {
                name: local / name for name in items if os.path.lexists(local / name)
            }
        else:
            present = local_tree(local) if local.exists() else {}
    require_verifiable(items)
    _refuse_other_kinds(present, items)

    hashes = LocalHashes()
    before = compare(present, items, hashes)
    if not overwrite and (before.changed or before.missing_on_drive):
        raise DriveToolError(
            f"The destination differs from Drive ({before}). Choose another "
            "destination, or pass --overwrite to replace files that differ."
        )
    needed = _with_parents(items, [*before.changed, *before.extra_on_drive])
    receipt = {
        "action": "download",
        "source": found.path,
        "source_id": found.id,
        "destination": str(local),
        "status": "planned" if dry_run else "completed",
        "verified": not dry_run,
        **_totals(items, "total"),
        **_totals(needed, "transferred" if not dry_run else "to_transfer"),
    }
    if dry_run or not needed:
        return receipt
    with _staging(local) as stage:
        everything = not single and not include and needed.keys() == items.keys()
        _fetch(backend, found, needed, stage, everything=everything)
        _check_stage(stage, compare(local_tree(stage), needed, hashes))
        if single:
            (stage / found.name).replace(local)
        elif not local.exists():
            stage.rename(local)
        else:
            for name, item in sorted(needed.items()):
                if item.directory:
                    (local / name).mkdir(exist_ok=True)
                else:
                    (stage / name).replace(local / name)
        if stage.exists():
            shutil.rmtree(stage)
    return receipt


def upload(
    backend: RcloneBackend,
    source: str,
    destination: str,
    *,
    overwrite: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Make the Drive destination hold verified copies of the source.

    Files that are already identical on Drive are kept, so an interrupted upload
    continues. Without ``overwrite`` nothing that differs is replaced and no
    unrelated folder is merged into.
    """
    local = resolve_local(source, must_exist=True)
    single = local.is_file()
    if not single and not local.is_dir():
        raise DriveToolError(
            f"Only regular files and directories are supported: {local}"
        )
    paths = {".": local} if single else local_tree(local)
    target = backend.locate(destination)
    if target.path == ".":
        raise DriveToolError("The configured Drive root cannot be overwritten.")
    if target.entry is not None and target.is_directory == single:
        hint = f"; use {target.path}/{local.name}" if single else ""
        raise DriveToolError(
            f"The source is a {'file' if single else 'folder'} but the destination "
            f"is an existing {'folder' if single else 'file'}{hint}"
        )

    def stored(at: DrivePath) -> Mapping[str, Item]:
        if at.entry is None:
            return {}
        return {".": Item.of(at.entry)} if single else backend.tree(at)

    hashes, items = LocalHashes(), stored(target)
    _refuse_other_kinds(paths, items)
    before = compare(paths, items, hashes)
    if before.unverifiable:
        raise DriveToolError(
            f"The Drive destination has entries without content hashes; {before}"
        )
    if not overwrite and (before.changed or before.extra_on_drive):
        raise DriveToolError(
            f"The Drive destination already exists and differs ({before}). Choose "
            "another destination, or pass --overwrite to replace files that differ."
        )
    sizes = {n: p.stat().st_size for n, p in paths.items() if p.is_file()}
    needed = [n for n in (*before.changed, *before.missing_on_drive) if n in sizes]
    if not dry_run and (before.changed or before.missing_on_drive):
        # --checksum keeps identical files; --immutable refuses late conflicts.
        backend.transfer(
            [
                "copyto" if single else "copy",
                str(local),
                target.location,
                "--checksum",
                *(() if single else ("--create-empty-src-dirs",)),
                *(() if overwrite else ("--immutable",)),
            ]
        )
        target = backend.require(destination)
        after = compare(paths, stored(target), hashes)
        if (
            after.changed
            or after.missing_on_drive
            or after.unverifiable
            or (after.extra_on_drive and not overwrite)
        ):
            raise DriveToolError(f"Uploaded content differs from the source; {after}")
    return {
        "action": "upload",
        "source": str(local),
        "destination": target.path,
        "id": target.id,
        "status": "planned" if dry_run else "completed",
        "verified": not dry_run,
        "total_files": len(sizes),
        "total_bytes": sum(sizes.values()),
        f"{'to_transfer' if dry_run else 'transferred'}_files": len(needed),
        f"{'to_transfer' if dry_run else 'transferred'}_bytes": sum(
            sizes[name] for name in needed
        ),
    }


def _expected_files(files: Mapping[str, str]) -> dict[str, str]:
    result = {}
    for name, digest in files.items():
        if not isinstance(name, str) or not isinstance(digest, str):
            raise DriveToolError("Expected manifest requires path/SHA-256 strings")
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise DriveToolError(f"Invalid expected SHA-256: {name}")
        result[listed_name(name)] = digest
    return result


def download_tree(
    backend: RcloneBackend,
    source: str,
    destination: Path,
    *,
    expected_files: Mapping[str, str] | None = None,
    expected_id: str | None = None,
    progress: Progress | None = None,
) -> dict[str, Any]:
    """Download a closed folder once (or verify existing bytes), then read it back.

    Only a fully verified new tree acquires the destination name. An existing
    destination is checked exactly and never repaired or merged silently.
    """
    report = progress if progress is not None else lambda **fields: None
    expected = _expected_files(expected_files) if expected_files is not None else None
    local = resolve_local(str(destination), must_exist=False)
    report(operation="listing", completed_files=0, completed_bytes=0)
    root = backend.require(source)
    if not root.is_directory:
        raise DriveToolError("download-tree requires an existing Drive directory")
    check_identity(root, expected_id)
    before = backend.tree(root)
    require_verifiable(before)
    files = {name for name, item in before.items() if not item.directory}
    if expected is not None and files != expected.keys():
        raise DriveToolError(
            "The Drive file set differs from the expected manifest; "
            f"missing: {shorten(sorted(expected.keys() - files))}; "
            f"extra: {shorten(sorted(files - expected.keys()))}"
        )
    totals = _totals(before, "total")

    def update(**fields: Any) -> None:
        report(**totals, **fields)

    done = {"completed_files": 0, "completed_bytes": 0}

    def read(name: str, size: int) -> None:
        done["completed_bytes"] += size
        update(operation="verifying", current_path=name, **done)

    def finished(name: str) -> None:
        done["completed_files"] += 1
        update(operation="verifying", current_path=name, **done)

    def verify(folder: Path) -> Comparison:
        done.update(completed_files=0, completed_bytes=0)
        update(operation="verifying", **done)
        hashes = LocalHashes(also=("sha256",) if expected else (), progress=read)
        paths = local_tree(folder)
        result = compare(paths, before, hashes, finished=finished)
        if not result.matches:
            return result
        for name, digest in (expected or {}).items():
            if hashes(name, paths[name], "sha256") != digest:
                raise DriveToolError(
                    f"Drive content does not match the expected manifest: {name}"
                )
        update(operation="readback", **done)
        after = backend.require(source)
        if after.id != root.id or backend.tree(after) != before:
            raise DriveToolError("Drive folder changed during download/verification")
        return result

    reused = local.exists()
    if reused:
        if not local.is_dir():
            raise DriveToolError("download-tree destination must be a directory")
        result = verify(local)
        if not result.matches:
            raise DriveToolError(
                f"The existing destination differs from Drive; {result}"
            )
    else:
        with _staging(local) as stage:
            update(operation="downloading", completed_files=0, completed_bytes=0)
            _fetch(
                backend,
                root,
                before,
                stage,
                everything=True,
                progress=lambda stats: update(
                    operation="downloading",
                    completed_files=int(stats.get("transfers", 0)),
                    completed_bytes=int(stats.get("bytes", 0)),
                ),
            )
            _check_stage(stage, verify(stage))
            if local.exists():
                raise DriveToolError("The destination appeared during the download")
            stage.rename(local)
    update(
        operation="completed",
        completed_files=len(files),
        completed_bytes=totals["total_bytes"],
    )
    return {
        "action": "download-tree",
        "source": root.path,
        "source_id": root.id,
        "destination": str(local),
        "status": "completed",
        "verified": True,
        "reused": reused,
        **totals,
    }


class ProgressFile:
    """Local-only, bounded status writes; no extra Drive requests or daemon."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.started = time.monotonic()
        self.last_write = float("-inf")
        self.value: dict[str, Any] = {}

    def __call__(self, **fields: Any) -> None:
        now = time.monotonic()
        changed = any(self.value.get(key) != value for key, value in fields.items())
        transition = fields.get("operation") != self.value.get("operation")
        stamp = datetime.now(UTC).isoformat()
        self.value.update(fields, updated_at=stamp, elapsed_seconds=now - self.started)
        if changed and fields.get("operation") != "failed":
            self.value["last_progress_at"] = stamp
        if transition or now - self.last_write >= 1:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_suffix(self.path.suffix + ".tmp")
            temporary.write_text(
                json.dumps({"schema_version": 1, **self.value}, indent=2) + "\n"
            )
            temporary.replace(self.path)
            self.last_write = now


def read_manifest(path: Path, sha256: str | None = None) -> dict[str, str]:
    """Read ``{schema_version: 1, files: {relative path: SHA-256}}``."""
    try:
        contents = path.read_bytes()
        if sha256 is not None and hashlib.sha256(contents).hexdigest() != sha256:
            raise DriveToolError(
                "Drive sidecar SHA-256 does not match the pinned digest"
            )
        value = json.loads(contents)
    except (ValueError, OSError) as error:
        raise DriveToolError("Cannot read expected subtree manifest") from error
    if isinstance(value, dict) and value.get("schema_version") == 1:
        files = value.get("files")
        if isinstance(files, dict):
            return files
    raise DriveToolError(
        "Expected subtree manifest requires schema_version=1 and files"
    )


def read_pinned_manifest(
    backend: RcloneBackend, source: str, pins_path: Path
) -> tuple[dict[str, str], str]:
    """Fetch the sidecar of a Drive folder and check it against the pinned digest."""
    source = backend.normalize_relative(source)
    if source == ".":
        raise DriveToolError("The configured Drive root has no manifest sidecar")
    try:
        pins = json.loads(pins_path.read_bytes())
    except (ValueError, OSError) as error:
        raise DriveToolError("Cannot read manifest pins") from error
    if (
        not isinstance(pins, dict)
        or pins.get("schema_version") != 1
        or not isinstance(pins.get("manifests"), dict)
    ):
        raise DriveToolError("Manifest pins require schema_version=1 and manifests")
    digest = pins["manifests"].get(source)
    if digest is None:
        raise DriveToolError(f"No pinned manifest for Drive path: {source}")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise DriveToolError(f"Invalid pinned manifest SHA-256: {source}")

    sidecar = backend.require(f"{source}.files.json")
    if sidecar.is_directory:
        raise DriveToolError(
            f"Expected manifest sidecar must be a file: {sidecar.path}"
        )
    with tempfile.TemporaryDirectory(prefix="drive-manifest-") as directory:
        manifest = Path(directory) / "expected-files.json"
        manifest.write_bytes(backend.read(sidecar.location))
        return read_manifest(manifest, digest), digest
