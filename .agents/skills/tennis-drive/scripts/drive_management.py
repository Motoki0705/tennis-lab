"""Bounded management operations and durable inventory receipts."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import PurePosixPath
from typing import Any

from drive_core import (
    DrivePath,
    DriveToolError,
    Item,
    RcloneBackend,
    check_identity,
    require_verifiable,
    resolve_local,
)


def child_path(backend: RcloneBackend, path: str) -> str:
    """Normalize the target of a mutation, which is never the project root."""
    normalized = backend.normalize_relative(path)
    if normalized == ".":
        raise DriveToolError(
            "Management mutations cannot target the configured project root"
        )
    return normalized


def _receipt(action: str, backend: RcloneBackend, **fields: Any) -> dict[str, Any]:
    return {
        "action": action,
        "remote_root": backend.remote_root,
        "observed_at": datetime.now(UTC).isoformat(),
        **fields,
    }


def _content(backend: RcloneBackend, target: DrivePath) -> Mapping[str, Item]:
    assert target.entry is not None
    return backend.tree(target) if target.is_directory else {".": Item.of(target.entry)}


def same_content(before: Mapping[str, Item], after: Mapping[str, Item]) -> bool:
    """Compare names, types, sizes, and hashes; IDs and times may differ."""
    return before.keys() == after.keys() and all(
        item.directory == after[name].directory
        and item.size == after[name].size
        and (item.directory or (item.digest and item.digest == after[name].digest))
        for name, item in before.items()
    )


def relocate(args: argparse.Namespace, backend: RcloneBackend) -> dict[str, Any]:
    """Copy or move within Drive, never onto or into something that exists."""
    source_path = child_path(backend, args.source)
    destination_path = child_path(backend, args.destination)
    if (
        source_path == destination_path
        or PurePosixPath(source_path) in PurePosixPath(destination_path).parents
    ):
        raise DriveToolError("Destination must differ from and not be inside source")
    source, destination = backend.locate_all([source_path, destination_path])
    if source.entry is None:
        source = backend.require(source_path)
    check_identity(source, args.expected_id)
    if destination.entry is not None:
        raise DriveToolError(
            "Destination already exists; copy/move never merge or overwrite"
        )
    before = require_verifiable(_content(backend, source))
    receipt = _receipt(
        args.command,
        backend,
        source=source.path,
        destination=destination.path,
        source_id=source.id,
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
    # Both ends use the plain remote so that rclone copies on the server.
    # Explicit trash semantics also protect a provider-side move fallback.
    arguments = [
        args.command if source.is_directory else f"{args.command}to",
        backend.remote_path(source.path),
        backend.remote_path(destination.path),
        "--immutable",
        "--drive-use-trash=true",
    ]
    if source.is_directory:
        arguments.append("--create-empty-src-dirs")
        if args.command == "move":
            arguments.append("--delete-empty-src-dirs")
    backend.transfer(arguments)
    copied, remaining = backend.locate_all([destination.path, source.path])
    if (
        copied.entry is None
        or copied.is_directory != source.is_directory
        or not same_content(before, _content(backend, copied))
    ):
        raise DriveToolError(
            "Destination verification failed; inspect both paths before retrying"
        )
    if args.command == "move" and remaining.entry is not None:
        # Only an empty source directory is removable after a verified move.
        if not remaining.is_directory:
            raise DriveToolError("Move left its source file; inspect both paths")
        backend.run(
            ["rmdir", backend.remote_path(source.path), "--drive-use-trash=true"]
        )
        if backend.locate(source.path).entry is not None:
            raise DriveToolError("Move left a source directory; inspect both paths")
    receipt.update(destination_id=copied.id, verified=True)
    return receipt


def mkdir(args: argparse.Namespace, backend: RcloneBackend) -> dict[str, Any]:
    """Create one folder; an existing folder is left as it is."""
    target = backend.locate(child_path(backend, args.path))
    if target.entry is not None and not target.is_directory:
        raise DriveToolError("Directory destination is an existing file")
    if target.entry is None and not args.dry_run:
        backend.run(["mkdir", target.location])
        target = backend.require(target.path)
    return _receipt(
        "mkdir",
        backend,
        path=target.path,
        status="planned" if args.dry_run else "completed",
        id=target.id,
    )


def quota(args: argparse.Namespace, backend: RcloneBackend) -> dict[str, Any]:
    """Read the account quota, which includes other services and the trash."""
    account = backend.remote_root.split(":", 1)[0] + ":"
    payload = backend.json(["about", account, "--json"])
    if not isinstance(payload, dict):
        raise DriveToolError("rclone returned an invalid quota response")
    return _receipt("quota", backend, scope="account", bytes=payload)


def inventory(args: argparse.Namespace, backend: RcloneBackend) -> dict[str, Any]:
    """Save every entry below a path, same-named ones included, to a new file."""
    target = backend.require(args.path)
    entries = sorted(
        (
            {
                "path": item["Path"],
                "id": item.get("ID"),
                "type": "directory" if item.get("IsDir") else "file",
                "size_bytes": item.get("Size"),
                "hashes": item.get("Hashes", {}),
                "modified": item.get("ModTime"),
            }
            for item in backend.entries(target.location, hashes=True)
        ),
        key=lambda item: (item["path"], str(item["id"])),
    )
    counts: dict[str, int] = {}
    for item in entries:
        counts[item["path"]] = counts.get(item["path"], 0) + 1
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
        raise DriveToolError(f"Inventory output already exists: {output}") from error
    return {**receipt, "output": str(output), "entries": len(entries)}


def trash(args: argparse.Namespace, backend: RcloneBackend) -> dict[str, Any]:
    """Move one explicitly requested target into the Google Drive trash."""
    path = child_path(backend, args.path)
    remote = backend.remote_root.split(":", 1)[0] + ":"
    kinds = [
        line.removeprefix(remote).split()
        for line in backend.run(["listremotes", "--long"]).splitlines()
        if line.startswith(remote)
    ]
    if len(kinds) != 1 or kinds[0][:1] != ["drive"]:
        raise DriveToolError(
            "Trash requires a direct Google Drive remote; other backends are refused"
        )
    target = backend.require(path)
    check_identity(target, args.expected_id)
    if target.is_directory and not args.recursive:
        raise DriveToolError(
            "Trashing a directory requires --recursive for that exact subtree"
        )
    if not args.dry_run:
        backend.transfer(
            [
                "purge" if target.is_directory else "deletefile",
                backend.remote_path(target.path),
                "--drive-use-trash=true",
            ]
        )
        if backend.locate(target.path).entry is not None:
            raise DriveToolError(
                "Trash readback still finds the source; inspect before retrying"
            )
    return _receipt(
        "trash",
        backend,
        path=target.path,
        id=target.id,
        status="planned" if args.dry_run else "trashed",
        permanent=False,
    )
