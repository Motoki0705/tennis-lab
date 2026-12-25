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
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from functools import partial
from pathlib import Path, PurePosixPath
from typing import Any

from drive_core import (
    Comparison,
    DriveBackend,
    DriveError,
    DriveFile,
    DrivePath,
    LocalHashes,
    ProgressLines,
    check_identity,
    compare,
    require_verifiable,
    resolve_local,
    shorten,
)

from src.utils.google_drive import Incomplete, local_tree, refuse_other_kinds

Progress = Callable[..., None]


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
            raise DriveError(
                f"Another download to {destination} is still running"
            ) from error
        if not stage.exists() or not os.path.samestat(
            stage.stat(), os.fstat(descriptor)
        ):
            raise DriveError(
                f"Another download to {destination} has just finished; run this again"
            )
        try:
            yield stage
        except DriveError as error:
            if any(p.stat().st_size for p in stage.rglob("*") if p.is_file()):
                error.details["partial_download"] = str(stage)
            else:
                shutil.rmtree(stage)
            raise
    finally:
        os.close(descriptor)


def _fetch(
    backend: DriveBackend,
    items: Mapping[str, DriveFile],
    stage: Path,
    report: Callable[[Mapping[str, int]], None],
) -> None:
    """Bring the staging folder to exactly the listed content, reusing its bytes."""
    for name, path in sorted(local_tree(stage).items(), reverse=True):
        if name not in items or items[name].directory != path.is_dir():
            shutil.rmtree(path) if path.is_dir() else path.unlink()
    for name, item in items.items():
        if item.directory:
            (stage / name).mkdir(parents=True, exist_ok=True)
    files = {name: item for name, item in items.items() if not item.directory}
    backend.client.fetch(files, stage, report)


def _with_parents(
    items: Mapping[str, DriveFile], names: Iterable[str]
) -> dict[str, DriveFile]:
    wanted = {
        str(path)
        for name in names
        for path in (PurePosixPath(name), *PurePosixPath(name).parents)
    }
    return {name: item for name, item in items.items() if name in wanted}


def select(
    items: Mapping[str, DriveFile], patterns: Sequence[str]
) -> dict[str, DriveFile]:
    """Choose files by name, trailing path, or glob; a folder selects its content."""
    chosen: set[str] = set()
    for pattern in patterns:
        if not pattern.strip("/"):
            raise DriveError(f"Invalid --include pattern: {pattern!r}")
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
            raise DriveError(f"--include {pattern} matches no file in the source")
        chosen |= matched
    return _with_parents(items, chosen)


def _totals(items: Mapping[str, DriveFile], prefix: str) -> dict[str, int]:
    files = [item for item in items.values() if not item.directory]
    return {
        f"{prefix}_files": len(files),
        f"{prefix}_bytes": sum(item.size or 0 for item in files),
    }


def download(
    backend: DriveBackend,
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
    except Incomplete:
        return attempt()


def _download_once(
    backend: DriveBackend,
    source: str,
    local: Path,
    *,
    include: Sequence[str],
    overwrite: bool,
    dry_run: bool,
    expected_id: str | None,
) -> dict[str, Any]:
    found = backend.locate(source)
    check_identity(found, expected_id)
    single = not found.entry.directory
    if single and include:
        raise DriveError("--include selects files inside a Drive folder")
    if single and local.is_dir():
        raise DriveError(
            f"The source is a file but the destination is a folder; use {local / found.name}"
        )
    if not single and local.exists() and not local.is_dir():
        raise DriveError(
            "The source is a folder but the destination is an existing file"
        )
    if single:
        items = {found.name: found.entry}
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
    refuse_other_kinds(present, items)

    before = compare(present, items, LocalHashes())
    if not overwrite and (before.changed or before.missing_on_drive):
        raise DriveError(
            f"The destination differs from Drive ({before}). Choose another "
            "destination, or pass --overwrite to replace files that differ."
        )
    needed = _with_parents(items, [*before.changed, *before.extra_on_drive])
    receipt = {
        "action": "download",
        "source": found.path,
        "source_id": found.entry.id,
        "destination": str(local),
        "status": "planned" if dry_run else "completed",
        "verified": not dry_run,
        **_totals(items, "total"),
        **_totals(needed, "transferred" if not dry_run else "to_transfer"),
    }
    if dry_run or not needed:
        return receipt
    with _staging(local) as stage:
        _fetch(backend, needed, stage, ProgressLines())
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
    backend: DriveBackend,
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
        raise DriveError(f"Only regular files and directories are supported: {local}")
    paths = {".": local} if single else local_tree(local)
    target = backend.locate(destination)
    if target.path == ".":
        raise DriveError("The configured Drive root cannot be overwritten.")
    if target.exists and target.entry.directory == single:
        hint = f"; use {target.path}/{local.name}" if single else ""
        raise DriveError(
            f"The source is a {'file' if single else 'folder'} but the destination "
            f"is an existing {'folder' if single else 'file'}{hint}"
        )

    def stored(at: DrivePath) -> Mapping[str, DriveFile]:
        return backend.content(at) if at.exists else {}

    hashes, items = LocalHashes(), stored(target)
    refuse_other_kinds(paths, items)
    before = compare(paths, items, hashes)
    if before.unverifiable:
        raise DriveError(
            f"The Drive destination has entries without content hashes; {before}"
        )
    if not overwrite and (before.changed or before.extra_on_drive):
        raise DriveError(
            f"The Drive destination already exists and differs ({before}). Choose "
            "another destination, or pass --overwrite to replace files that differ."
        )
    sizes = {n: p.stat().st_size for n, p in paths.items() if p.is_file()}
    different = [*before.changed, *before.missing_on_drive]
    needed = [name for name in different if name in sizes]
    if not dry_run and (different or not target.exists):
        # The local folder itself is named too, because it can be empty.
        sending = {name: paths[name] for name in different} | {".": local}
        place = target.below_folder
        backend.client.send(
            {str(place / name): path for name, path in sending.items()},
            target.folder.id,
            {str(place / name): item for name, item in items.items()},
            ProgressLines(),
        )
        target = backend.look_again(target)
        after = compare(paths, backend.content(target), hashes)
        if (
            after.changed
            or after.missing_on_drive
            or after.unverifiable
            or (after.extra_on_drive and not overwrite)
        ):
            raise DriveError(f"Uploaded content differs from the source; {after}")
    return {
        "action": "upload",
        "source": str(local),
        "destination": target.path,
        "id": target.entry.id if target.exists else None,
        "status": "planned" if dry_run else "completed",
        "verified": not dry_run,
        "total_files": len(sizes),
        "total_bytes": sum(sizes.values()),
        f"{'to_transfer' if dry_run else 'transferred'}_files": len(needed),
        f"{'to_transfer' if dry_run else 'transferred'}_bytes": sum(
            sizes[name] for name in needed
        ),
    }


def _check_manifest(files: Mapping[str, str]) -> None:
    for name, digest in files.items():
        if not isinstance(name, str) or not isinstance(digest, str):
            raise DriveError("Expected manifest requires path/SHA-256 strings")
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise DriveError(f"Invalid expected SHA-256: {name}")


def download_tree(
    backend: DriveBackend,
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
    if expected_files is not None:
        _check_manifest(expected_files)
    local = resolve_local(str(destination), must_exist=False)
    report(operation="listing", completed_files=0, completed_bytes=0)
    root = backend.locate(source)
    if not root.entry.directory:
        raise DriveError("download-tree requires an existing Drive directory")
    check_identity(root, expected_id)
    before = backend.tree(root)
    require_verifiable(before)
    files = {name for name, item in before.items() if not item.directory}
    if expected_files is not None and files != expected_files.keys():
        raise DriveError(
            "The Drive file set differs from the expected manifest; "
            f"missing: {shorten(sorted(expected_files.keys() - files))}; "
            f"extra: {shorten(sorted(files - expected_files.keys()))}"
        )
    totals = _totals(before, "total")

    def update(**fields: Any) -> None:
        report(**totals, **fields)

    done = {"completed_files": 0, "completed_bytes": 0}

    def verify(folder: Path) -> Comparison:
        def read(path: Path, size: int) -> None:
            done["completed_bytes"] += size
            update(
                operation="verifying",
                current_path=str(path.relative_to(folder)),
                **done,
            )

        def finished(name: str) -> None:
            done["completed_files"] += 1
            update(operation="verifying", current_path=name, **done)

        done.update(completed_files=0, completed_bytes=0)
        update(operation="verifying", **done)
        hashes = LocalHashes(also=("sha256",) if expected_files else (), count=read)
        paths = local_tree(folder)
        result = compare(paths, before, hashes, finished=finished)
        if not result.matches:
            return result
        for name, digest in (expected_files or {}).items():
            if hashes(paths[name], "sha256") != digest:
                raise DriveError(
                    f"Drive content does not match the expected manifest: {name}"
                )
        update(operation="readback", **done)
        if backend.tree(backend.locate(source)) != before:
            raise DriveError("Drive folder changed during download/verification")
        return result

    reused = local.exists()
    if reused:
        if not local.is_dir():
            raise DriveError("download-tree destination must be a directory")
        result = verify(local)
        if not result.matches:
            raise DriveError(f"The existing destination differs from Drive; {result}")
    else:
        with _staging(local) as stage:
            update(operation="downloading", completed_files=0, completed_bytes=0)
            _fetch(
                backend,
                before,
                stage,
                lambda state: update(
                    operation="downloading",
                    completed_files=state["files"],
                    completed_bytes=state["bytes"],
                ),
            )
            result = verify(stage)
            if not result.matches:
                raise DriveError(f"Downloaded content differs from Drive; {result}")
            if local.exists():
                raise DriveError("The destination appeared during the download")
            stage.rename(local)
    update(
        operation="completed",
        completed_files=len(files),
        completed_bytes=totals["total_bytes"],
    )
    return {
        "action": "download-tree",
        "source": root.path,
        "source_id": root.entry.id,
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


def read_manifest(content: bytes) -> dict[str, str]:
    """Read ``{schema_version: 1, files: {relative path: SHA-256}}``."""
    try:
        value = json.loads(content)
    except ValueError as error:
        raise DriveError("The expected manifest is not JSON") from error
    if isinstance(value, dict) and value.get("schema_version") == 1:
        files = value.get("files")
        if isinstance(files, dict):
            return files
    raise DriveError("Expected subtree manifest requires schema_version=1 and files")


def read_pinned_manifest(
    backend: DriveBackend, source: str, pins_path: Path
) -> tuple[dict[str, str], str]:
    """Fetch the sidecar of a Drive folder and check it against the pinned digest."""
    source = backend.normalize_relative(source)
    if source == ".":
        raise DriveError("The configured Drive root has no manifest sidecar")
    try:
        pins = json.loads(pins_path.read_bytes())
    except (ValueError, OSError) as error:
        raise DriveError("Cannot read manifest pins") from error
    if (
        not isinstance(pins, dict)
        or pins.get("schema_version") != 1
        or not isinstance(pins.get("manifests"), dict)
    ):
        raise DriveError("Manifest pins require schema_version=1 and manifests")
    digest = pins["manifests"].get(source)
    if digest is None:
        raise DriveError(f"No pinned manifest for Drive path: {source}")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise DriveError(f"Invalid pinned manifest SHA-256: {source}")

    sidecar = backend.locate(f"{source}.files.json").entry
    if not sidecar.md5:
        raise DriveError(
            f"Expected manifest sidecar must be a file: {source}.files.json"
        )
    content = backend.client.read(sidecar)
    if hashlib.sha256(content).hexdigest() != digest:
        raise DriveError("Drive sidecar SHA-256 does not match the pinned digest")
    return read_manifest(content), digest
