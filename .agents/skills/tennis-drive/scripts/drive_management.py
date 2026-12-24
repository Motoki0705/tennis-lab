"""Bounded management operations and durable inventory receipts."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import PurePosixPath
from typing import Any

from drive_core import (
    DriveBackend,
    DriveError,
    DriveFile,
    check_identity,
    require_verifiable,
    resolve_local,
)


def child_path(backend: DriveBackend, path: str) -> str:
    """Normalize the target of a mutation, which is never the project root."""
    normalized = backend.normalize_relative(path)
    if normalized == ".":
        raise DriveError(
            "Management mutations cannot target the configured project root"
        )
    return normalized


def _receipt(action: str, backend: DriveBackend, **fields: Any) -> dict[str, Any]:
    return {
        "action": action,
        "remote_root": backend.remote_root,
        "observed_at": datetime.now(UTC).isoformat(),
        **fields,
    }


def same_content(
    before: Mapping[str, DriveFile], after: Mapping[str, DriveFile]
) -> bool:
    """Compare names, types, sizes, and hashes; IDs and times may differ."""
    return before.keys() == after.keys() and all(
        (item.directory or item.md5 is not None)
        and (item.directory, item.size, item.md5)
        == (after[name].directory, after[name].size, after[name].md5)
        for name, item in before.items()
    )


def relocate(args: argparse.Namespace, backend: DriveBackend) -> dict[str, Any]:
    """Copy or move within Drive, never onto or into something that exists."""
    source_path = child_path(backend, args.source)
    destination_path = child_path(backend, args.destination)
    if (
        source_path == destination_path
        or PurePosixPath(source_path) in PurePosixPath(destination_path).parents
    ):
        raise DriveError("Destination must differ from and not be inside source")
    source, destination = backend.locate_all([source_path, destination_path])
    check_identity(source, args.expected_id)
    if destination.exists:
        raise DriveError(
            "Destination already exists; copy/move never merge or overwrite"
        )
    before = backend.content(source)
    require_verifiable(before)
    receipt = _receipt(
        args.command,
        backend,
        source=source.path,
        destination=destination.path,
        source_id=source.entry.id,
        manifest_sha256=hashlib.sha256(
            json.dumps(
                {
                    name: [item.directory, item.size, dict(item.hashes)]
                    for name, item in before.items()
                },
                sort_keys=True,
            ).encode()
        ).hexdigest(),
        status="planned" if args.dry_run else "completed",
        verified=False,
    )
    if args.dry_run:
        return receipt
    moving = args.command == "move"
    if moving:
        missing = destination.below_folder.parent.parts
        folder = backend.client.make_folders(missing, destination.folder)
        backend.client.move(source.entry, destination.name, folder.id)
    else:
        place, everything = destination.below_folder, {".": source.entry, **before}
        backend.client.copy(
            {str(place / name): item for name, item in everything.items()},
            destination.folder.id,
        )
    result, remaining = backend.look_again(destination), backend.look_again(source)
    if (
        (result.entry.id == source.entry.id) != moving
        or remaining.exists == moving
        or not same_content(before, backend.content(result))
    ):
        raise DriveError(
            "Destination verification failed; inspect both paths before retrying"
        )
    receipt.update(destination_id=result.entry.id, verified=True)
    return receipt


def mkdir(args: argparse.Namespace, backend: DriveBackend) -> dict[str, Any]:
    """Create one folder; an existing folder is left as it is."""
    target = backend.locate(child_path(backend, args.path))
    if target.exists and not target.entry.directory:
        raise DriveError("Directory destination is an existing file")
    if not target.exists and not args.dry_run:
        backend.client.make_folders(target.below_folder.parts, target.folder)
        target = backend.look_again(target)
    return _receipt(
        "mkdir",
        backend,
        path=target.path,
        status="planned" if args.dry_run else "completed",
        id=target.entry.id if target.exists else None,
    )


def quota(args: argparse.Namespace, backend: DriveBackend) -> dict[str, Any]:
    """Read the account quota, which includes other services and the trash."""
    return _receipt("quota", backend, scope="account", bytes=backend.client.quota())


def inventory(args: argparse.Namespace, backend: DriveBackend) -> dict[str, Any]:
    """Save every entry below a path, same-named ones included, to a new file."""
    target = backend.locate(args.path)
    found = (
        backend.client.walk(target.entry.id)
        if target.entry.directory
        else [(target.name, target.entry)]
    )
    entries = [
        {
            "path": path,
            "id": item.id,
            "type": "directory" if item.directory else "file",
            "size_bytes": item.size,
            "hashes": item.hashes,
            "modified": item.modified,
        }
        for path, item in found
    ]
    counts = Counter(path for path, _ in found)
    receipt = _receipt(
        "inventory",
        backend,
        path=target.path,
        ambiguous_paths=sorted(name for name, count in counts.items() if count > 1),
    )
    output = resolve_local(args.output, must_exist=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    document = {
        "schema_version": 1,
        "rclone_config": str(backend.config_path),
        **receipt,
        "entries": entries,
    }
    # Inventory never rewrites a previous snapshot.
    try:
        with output.open("x", encoding="utf-8") as stream:
            json.dump(document, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    except FileExistsError as error:
        raise DriveError(f"Inventory output already exists: {output}") from error
    return {**receipt, "output": str(output), "entries": len(entries)}


def trash(args: argparse.Namespace, backend: DriveBackend) -> dict[str, Any]:
    """Move one explicitly requested target into the Google Drive trash."""
    path = child_path(backend, args.path)
    target = backend.locate(path)
    check_identity(target, args.expected_id)
    if target.entry.directory and not args.recursive:
        raise DriveError(
            "Trashing a directory requires --recursive for that exact subtree"
        )
    if not args.dry_run:
        backend.client.trash(target.entry)
        if backend.look_again(target).exists:
            raise DriveError(
                "Trash readback still finds the source; inspect before retrying"
            )
    return _receipt(
        "trash",
        backend,
        path=target.path,
        id=target.entry.id,
        status="planned" if args.dry_run else "trashed",
        permanent=False,
    )
