#!/usr/bin/env python3
"""Find, read, transfer, and organize tennis-lab files on Google Drive.

list, search, and cat print text. Every other result, and every failure, is JSON.
"""

from __future__ import annotations

import argparse
import difflib
import fnmatch
import signal
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

import drive_management as management
from drive_core import (
    Comparison,
    DriveBackend,
    DriveError,
    DriveFile,
    DrivePath,
    LocalHashes,
    MissingPath,
    compare,
    readable_size,
    resolve_local,
)
from drive_transfer import (
    ProgressFile,
    download,
    download_tree,
    read_manifest,
    read_pinned_manifest,
    upload,
)
from json_cli import (
    DRIVE_OPTIONS,
    CommandParser,
    UsageError,
    add_shared_options,
    interrupt,
    positive_int,
    print_json,
)

from src.utils.google_drive import local_tree

CAT_BYTES = 1024 * 1024
Result = dict[str, Any] | int
Entries = Sequence[tuple[str, DriveFile]]  # with their paths


def _utc_minute(modified: str) -> str:
    return datetime.fromisoformat(modified).astimezone(UTC).strftime("%Y-%m-%dT%H:%MZ")


def _by_path(entry: tuple[str, DriveFile]) -> tuple[str, ...]:
    return tuple(part.casefold() for part in PurePosixPath(entry[0]).parts)


def _print_entries(entries: Entries, limit: int, empty: str) -> None:
    """Print one line per entry; same-named ones also show the ID that tells them apart."""
    names = Counter(path for path, _ in entries)
    for path, item in entries[:limit]:
        size = "-" if item.size is None else readable_size(item.size)
        print(
            f"{size:>8}  {_utc_minute(item.modified)}  "
            f"{path}{'/' if item.directory else ''}"
            + (f"  [same name, id={item.id}]" if names[path] > 1 else "")
        )
    if not entries:
        print(f"# {empty}")
    if len(entries) > limit:
        print(
            f"# {len(entries) - limit} more of {len(entries)}; narrow it or raise --limit"
        )


def _print_entries_json(entries: Entries, limit: int, backend: DriveBackend) -> None:
    print_json(
        {
            "rclone_config": str(backend.config_path),
            "total": len(entries),
            "truncated": len(entries) > limit,
            "entries": [
                {
                    "path": path,
                    "type": "directory" if item.directory else "file",
                    "size_bytes": item.size,
                    "modified": item.modified,
                    "id": item.id,
                }
                for path, item in entries[:limit]
            ],
        }
    )


def _below(folder: str, entries: Entries) -> Entries:
    """Return the entries of one folder with project-relative paths."""
    return [(str(PurePosixPath(folder, path)), item) for path, item in entries]


def _list(args: argparse.Namespace, backend: DriveBackend) -> int:
    targets = backend.locate_all(args.paths or ["."])
    depth = None if args.recursive else args.max_depth

    def read(target: DrivePath) -> Entries:
        if not target.entry.directory:
            return [(target.name, target.entry)]
        return sorted(backend.client.walk(target.folder.id, depth=depth), key=_by_path)

    listings = [(target, read(target)) for target in targets]
    if args.json:
        entries = [
            entry
            for target, below in listings
            for entry in _below(target.folder_path, below)
        ]
        _print_entries_json(entries, args.limit, backend)
        return 0
    for index, (target, below) in enumerate(listings):
        if len(listings) > 1:
            print(f"{chr(10) if index else ''}==> {target.path} <==")
        _print_entries(below, args.limit, "empty folder")
    return 0


def _name_matches(path: str, wanted: str) -> bool:
    """Match part of a name, or a whole name when the words contain a glob."""
    subject = f"/{path}" if "/" in wanted else PurePosixPath(path).name
    if not any(character in wanted for character in "*?["):
        wanted = f"*{wanted}*"
    elif "/" in wanted:
        wanted = f"*/{wanted.lstrip('/')}"
    return fnmatch.fnmatchcase(subject.casefold(), wanted.casefold())


def _search(args: argparse.Namespace, backend: DriveBackend) -> int:
    target = backend.locate(args.path)
    if not target.entry.directory:
        raise DriveError(f"--path must be a Drive folder: {target.path}")
    entries = backend.client.walk(target.folder.id, depth=args.max_depth)
    matches = [
        (path, item)
        for path, item in entries
        if args.type in (None, "directory" if item.directory else "file")
        and any(_name_matches(path, pattern) for pattern in args.names)
    ]
    found = _below(target.path, sorted(matches, key=_by_path))
    if args.json:
        _print_entries_json(found, args.limit, backend)
    else:
        nothing = f"no match among {len(entries)} entries below {target.path}"
        _print_entries(found, args.limit, nothing)
    return 0


def _cat(args: argparse.Namespace, backend: DriveBackend) -> int:
    def read(target: DrivePath) -> bytes:
        size = target.entry.size or 0
        start = max(0, size - CAT_BYTES) if args.tail else 0
        content = backend.client.read(target.entry, start, min(size, start + CAT_BYTES))
        if b"\0" in content:
            raise DriveError(f"{target.path} is not text; download it instead")
        lines = content.splitlines(keepends=True)
        if args.head:
            lines = lines[: args.head]
        elif args.tail:
            lines = lines[-args.tail :]
        return b"".join(lines)

    targets = backend.locate_all(args.paths)
    for target in targets:
        if target.entry.directory:
            raise DriveError(f"Drive folder, not a file: {target.path}")
        if target.entry.size is None:
            raise DriveError(f"Google document, not a file: {target.path}")
        if not (args.head or args.tail) and target.entry.size > CAT_BYTES:
            raise DriveError(
                f"{target.path} is {readable_size(target.entry.size)}; cat prints at "
                f"most {readable_size(CAT_BYTES)} in full. Use --tail N, --head N, or "
                "download."
            )
    contents = [call.result() for call in backend.client.connection.each(read, targets)]
    sys.stdout.flush()
    output = sys.stdout.buffer
    for index, (target, content) in enumerate(zip(targets, contents, strict=True)):
        if len(targets) > 1:
            output.write(f"{chr(10) if index else ''}==> {target.path} <==\n".encode())
        output.write(content)
        if content and len(targets) > 1 and not content.endswith(b"\n"):
            output.write(b"\n")
    output.flush()
    return 0


def _inspect(args: argparse.Namespace, backend: DriveBackend) -> Result:
    target = backend.locate(args.path)
    entry = target.entry
    payload: dict[str, Any] = {
        "path": target.path,
        "type": "directory" if entry.directory else "file",
        "id": entry.id,
        "modified": entry.modified,
        "size_bytes": entry.size,
    }
    if not entry.directory:
        payload["hashes"] = entry.hashes
        payload["mime_type"] = entry.mime_type
    elif not args.metadata_only:
        below = backend.client.walk(entry.id)
        sizes = [item.size or 0 for _, item in below if not item.directory]
        payload["file_count"], payload["size_bytes"] = len(sizes), sum(sizes)
    return payload


def _download(args: argparse.Namespace, backend: DriveBackend) -> Result:
    return download(
        backend,
        args.source,
        args.destination,
        include=args.include or (),
        overwrite=args.overwrite,
        dry_run=args.dry_run,
        expected_id=args.expected_id,
    )


def _upload(args: argparse.Namespace, backend: DriveBackend) -> Result:
    return upload(
        backend,
        args.source,
        args.destination,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
    )


def _verify(args: argparse.Namespace, backend: DriveBackend) -> Result:
    local = resolve_local(args.local_path, must_exist=True)
    target = backend.locate(args.drive_path)
    if local.is_dir() == target.entry.directory:
        paths = local_tree(local) if local.is_dir() else {".": local}
        result = compare(paths, backend.content(target), LocalHashes())
    else:
        result = Comparison(["."], [], [], [])
    print_json(
        {
            "rclone_config": str(backend.config_path),
            "local_path": str(local),
            "drive_path": target.path,
            "matches": result.matches,
            "local_type": "directory" if local.is_dir() else "file",
            "drive_type": "directory" if target.entry.directory else "file",
            **asdict(result),
        }
    )
    return 0 if result.matches else 3


def _download_tree(args: argparse.Namespace, backend: DriveBackend) -> Result:
    destination = Path(args.destination).expanduser()
    if args.progress_file is not None and args.progress_file.resolve().is_relative_to(
        destination.resolve()
    ):
        raise DriveError("--progress-file must lie outside the subtree destination")
    progress = ProgressFile(args.progress_file) if args.progress_file else None
    try:
        expected = pinned = None
        if args.manifest_pins is not None:
            expected, pinned = read_pinned_manifest(
                backend, args.source, args.manifest_pins
            )
        elif args.expected_manifest is not None:
            expected = read_manifest(args.expected_manifest.read_bytes())
        receipt = download_tree(
            backend,
            args.source,
            destination,
            expected_files=expected,
            expected_id=args.expected_id,
            progress=progress,
        )
    except BaseException:
        if progress:
            progress(operation="failed")
        raise
    return (
        receipt if pinned is None else {**receipt, "expected_manifest_sha256": pinned}
    )


HANDLERS: dict[str, Callable[[argparse.Namespace, DriveBackend], Result]] = {
    "list": _list,
    "search": _search,
    "cat": _cat,
    "inspect": _inspect,
    "download": _download,
    "upload": _upload,
    "verify": _verify,
    "download-tree": _download_tree,
    "copy": management.relocate,
    "move": management.relocate,
    "mkdir": management.mkdir,
    "quota": management.quota,
    "inventory": management.inventory,
    "trash": management.trash,
}


def build_parser() -> CommandParser:
    """Build the Drive skill's command-line parser."""
    parser = CommandParser(
        prog="drive.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_shared_options(parser, DRIVE_OPTIONS, shown=True)
    subparsers = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    parser.commands = subparsers.choices

    def command(name: str, summary: str) -> argparse.ArgumentParser:
        added = subparsers.add_parser(name, help=summary, description=summary)
        add_shared_options(added, DRIVE_OPTIONS, shown=False)
        return added

    def add_listing_options(added: argparse.ArgumentParser) -> None:
        added.add_argument(
            "--limit",
            type=positive_int,
            default=200,
            metavar="N",
            help="Entries shown.",
        )
        added.add_argument(
            "--json",
            action="store_true",
            help="Print exact sizes, times, and Drive IDs.",
        )

    added = command("list", "Show what is in one or more Drive folders.")
    added.add_argument(
        "paths", nargs="*", metavar="PATH", help="Default: project root."
    )
    depth = added.add_mutually_exclusive_group()
    depth.add_argument("--max-depth", type=positive_int, default=1, metavar="N")
    depth.add_argument("--recursive", action="store_true", help="Show every level.")
    add_listing_options(added)

    added = command("search", "Find files and folders by name.")
    added.add_argument(
        "names",
        nargs="+",
        metavar="NAME",
        help="Part of the name, or a glob for all of it; case is ignored. "
        "With a slash it is matched against the path.",
    )
    added.add_argument("--path", default=".", help="Drive folder to search.")
    added.add_argument("--type", choices=("file", "directory"))
    added.add_argument("--max-depth", type=positive_int, metavar="N")
    add_listing_options(added)

    added = command("cat", "Print files without saving them.")
    added.add_argument("paths", nargs="+", metavar="PATH")
    part = added.add_mutually_exclusive_group()
    part.add_argument("--head", type=positive_int, metavar="LINES")
    part.add_argument("--tail", type=positive_int, metavar="LINES")

    added = command("inspect", "Show the ID, size, time, and hashes of one entry.")
    added.add_argument("path", metavar="PATH")
    added.add_argument(
        "--metadata-only", action="store_true", help="Do not add up a folder's size."
    )

    added = command("download", "Copy from Drive and verify every file.")
    # --include takes every following word, so the paths have to come first.
    added.usage = (
        "%(prog)s DRIVE_PATH LOCAL_PATH [--include NAME [NAME ...]] "
        "[--expected-id ID] [--overwrite] [--dry-run]"
    )
    added.add_argument("source", metavar="DRIVE_PATH")
    added.add_argument("destination", metavar="LOCAL_PATH", help="Exact new name.")
    added.add_argument(
        "--include",
        nargs="+",
        action="extend",
        metavar="NAME",
        help="Only these names, trailing paths, or globs inside the Drive folder.",
    )
    added.add_argument("--expected-id", metavar="ID")

    added = command("upload", "Copy to Drive and verify every file.")
    added.add_argument("source", metavar="LOCAL_PATH")
    added.add_argument("destination", metavar="DRIVE_PATH", help="Exact new name.")

    for name in ("download", "upload"):
        subparsers.choices[name].add_argument(
            "--overwrite",
            action="store_true",
            help="Replace files that differ; unrelated files stay.",
        )
        subparsers.choices[name].add_argument(
            "--dry-run", action="store_true", help="Compare, but do not transfer."
        )

    added = command("verify", "Compare local content with Drive; exit 3 if it differs.")
    added.add_argument("local_path", metavar="LOCAL_PATH")
    added.add_argument("drive_path", metavar="DRIVE_PATH")

    added = command(
        "download-tree", "Download a closed folder and check it against a manifest."
    )
    added.add_argument("source", metavar="DRIVE_PATH")
    added.add_argument("destination", metavar="LOCAL_PATH")
    manifest = added.add_mutually_exclusive_group()
    manifest.add_argument(
        "--expected-manifest",
        type=Path,
        metavar="FILE",
        help="JSON {schema_version: 1, files: {relative_path: sha256}}.",
    )
    manifest.add_argument(
        "--manifest-pins",
        type=Path,
        metavar="FILE",
        help="Use a trusted JSON registry to fetch and verify the source sidecar.",
    )
    added.add_argument("--expected-id", metavar="ID")
    added.add_argument(
        "--progress-file",
        type=Path,
        metavar="FILE",
        help="Local JSON progress; at most once/second within an operation.",
    )

    for name in ("copy", "move"):
        added = command(name, f"Verified Drive-to-Drive {name}; never overwrites.")
        added.add_argument("source", metavar="DRIVE_PATH")
        added.add_argument("destination", metavar="NEW_DRIVE_PATH")
        added.add_argument("--expected-id", metavar="ID")
        added.add_argument("--dry-run", action="store_true")
    added = command("mkdir", "Create a project folder.")
    added.add_argument("path", metavar="DRIVE_PATH")
    added.add_argument("--dry-run", action="store_true")
    command("quota", "Show the account quota, including other services and trash.")
    added = command("inventory", "Save a recursive listing with hashes to a new file.")
    added.add_argument("path", nargs="?", default=".", metavar="DRIVE_PATH")
    added.add_argument("--output", required=True, metavar="FILE")
    added = command("trash", "Move one explicitly requested target into the trash.")
    added.add_argument("path", metavar="DRIVE_PATH")
    added.add_argument("--recursive", action="store_true", help="Required for folders.")
    added.add_argument("--expected-id", metavar="ID")
    added.add_argument("--dry-run", action="store_true")
    return parser


def _what_exists(error: MissingPath, backend: DriveBackend) -> dict[str, Any]:
    """Show the names next to a missing path, the most similar ones first."""
    target = error.target
    names = sorted(
        name + ("/" if item.directory else "")
        for name, item in backend.client.walk(target.folder.id, depth=1)
    )
    wanted = target.below_folder.parts[0]
    similar = difflib.get_close_matches(wanted, names, n=5, cutoff=0.5)
    ordered = [*similar, *(name for name in names if name not in similar)]
    return {
        "existing_folder": target.folder_path,
        "names_there": ordered[:20],
        "names_total": len(names),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run a Drive utility command and return a process exit code."""
    try:
        args = build_parser().parse_args(argv)
    except UsageError as error:
        print_json({"ok": False, "error": str(error), "usage": error.usage})
        return 2
    config = Path(args.rclone_config).expanduser().resolve()
    failure = {"ok": False, "command": args.command, "rclone_config": str(config)}
    try:
        backend = DriveBackend(remote_root=args.remote_root, config_path=config)
        try:
            result = HANDLERS[args.command](args, backend)
        except MissingPath as error:
            error.details.update(_what_exists(error, backend))
            raise
    except DriveError as error:
        print_json({**failure, "error": str(error), **error.details})
        return 1
    except OSError as error:
        print_json({**failure, "error": str(error)})
        return 1
    except KeyboardInterrupt:
        print_json(
            {
                **failure,
                "error": "Interrupted. The same download or upload continues "
                "with the files that are still missing.",
            }
        )
        return 130
    if isinstance(result, dict):
        print_json({"rclone_config": str(config), **result})
        return 0
    return result


if __name__ == "__main__":
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    signal.signal(signal.SIGTERM, interrupt)
    raise SystemExit(main())
