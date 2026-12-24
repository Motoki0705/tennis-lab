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
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

import drive_management as management
from drive_core import (
    Comparison,
    DrivePath,
    DriveToolError,
    Item,
    LocalHashes,
    MissingPath,
    RcloneBackend,
    compare,
    content_hashes,
    join_location,
    local_tree,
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
    SharedOption,
    UsageError,
    add_shared_options,
    interrupt,
    positive_int,
    print_json,
)

CAT_BYTES = 1024 * 1024
Result = dict[str, Any] | int


def _utc_minute(modified: str | None) -> str:
    if not modified:
        return "-"
    return datetime.fromisoformat(modified).astimezone(UTC).strftime("%Y-%m-%dT%H:%MZ")


def _by_path(entry: Mapping[str, Any]) -> tuple[str, ...]:
    return tuple(part.casefold() for part in PurePosixPath(entry["Path"]).parts)


def _print_entries(
    entries: Sequence[Mapping[str, Any]], limit: int, empty: str
) -> None:
    """Print one line per entry; same-named ones also show the ID that tells them apart."""
    names = Counter(entry["Path"] for entry in entries)
    for entry in entries[:limit]:
        folder = bool(entry.get("IsDir"))
        size = "-" if folder else readable_size(max(0, int(entry.get("Size") or 0)))
        twin = names[entry["Path"]] > 1
        print(
            f"{size:>8}  {_utc_minute(entry.get('ModTime')):>17}  "
            f"{entry['Path']}{'/' if folder else ''}"
            + (f"  [same name, id={entry.get('ID')}]" if twin else "")
        )
    if not entries:
        print(f"# {empty}")
    if len(entries) > limit:
        print(
            f"# {len(entries) - limit} more of {len(entries)}; narrow it or raise --limit"
        )


def _print_entries_json(
    entries: Sequence[Mapping[str, Any]], limit: int, backend: RcloneBackend
) -> None:
    print_json(
        {
            "rclone_config": str(backend.config_path),
            "total": len(entries),
            "truncated": len(entries) > limit,
            "entries": [
                {
                    "path": entry["Path"],
                    "type": "directory" if entry.get("IsDir") else "file",
                    "size_bytes": None if entry.get("IsDir") else entry.get("Size"),
                    "modified": entry.get("ModTime"),
                    "id": entry.get("ID"),
                }
                for entry in entries[:limit]
            ],
        }
    )


def _below(folder: str, entries: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return the entries of one folder with project-relative paths."""
    prefix = "" if folder == "." else f"{folder}/"
    return [{**entry, "Path": prefix + entry["Path"]} for entry in entries]


def _list(args: argparse.Namespace, backend: RcloneBackend) -> int:
    def read(path: str) -> tuple[DrivePath, list[dict[str, Any]]]:
        target = backend.require(path, depth=0 if args.recursive else args.max_depth)
        if target.entry is not None and not target.is_directory:
            return target, [{**target.entry, "Path": target.name}]
        entries = backend.entries(target.location) if args.recursive else target.below
        return target, sorted(entries, key=_by_path)

    with ThreadPoolExecutor(max_workers=4) as pool:
        listings = list(pool.map(read, args.paths or ["."]))
    if args.json:
        entries = [
            entry
            for target, below in listings
            for entry in _below(
                target.path if target.is_directory else target.folder_path, below
            )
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


def _search(args: argparse.Namespace, backend: RcloneBackend) -> int:
    target = backend.require(args.path)
    if not target.is_directory:
        raise DriveToolError(f"--path must be a Drive folder: {target.path}")
    entries = backend.entries(target.location, depth=args.max_depth)
    matches = [
        entry
        for entry in entries
        if args.type in (None, "directory" if entry.get("IsDir") else "file")
        and any(_name_matches(entry["Path"], pattern) for pattern in args.names)
    ]
    matches = _below(target.path, sorted(matches, key=_by_path))
    if args.json:
        _print_entries_json(matches, args.limit, backend)
    else:
        nothing = f"no match among {len(entries)} entries below {target.path}"
        _print_entries(matches, args.limit, nothing)
    return 0


def _cat(args: argparse.Namespace, backend: RcloneBackend) -> int:
    targets = backend.locate_all(args.paths)
    window = "--head" if args.head else "--tail" if args.tail else None

    def read(target: DrivePath) -> bytes:
        assert target.entry is not None
        large = int(target.entry.get("Size") or 0) > CAT_BYTES
        options = (window, str(CAT_BYTES)) if window and large else ()
        content = backend.read(target.location, *options)
        if b"\0" in content:
            raise DriveToolError(f"{target.path} is not text; download it instead")
        lines = content.splitlines(keepends=True)
        if args.head:
            lines = lines[: args.head]
        elif args.tail:
            lines = lines[-args.tail :]
        return b"".join(lines)

    for target in targets:
        if target.entry is None:
            raise MissingPath(target)
        if target.is_directory:
            raise DriveToolError(f"Drive folder, not a file: {target.path}")
        size = int(target.entry.get("Size") or 0)
        if window is None and size > CAT_BYTES:
            raise DriveToolError(
                f"{target.path} is {readable_size(size)}; cat prints at most "
                f"{readable_size(CAT_BYTES)} in full. Use --tail N, --head N, or download."
            )
    with ThreadPoolExecutor(max_workers=8) as pool:
        contents = list(pool.map(read, targets))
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


def _inspect(args: argparse.Namespace, backend: RcloneBackend) -> Result:
    target = backend.require(args.path)
    assert target.entry is not None
    payload: dict[str, Any] = {
        "path": target.path,
        "type": "directory" if target.is_directory else "file",
        "id": target.id,
        "modified": target.entry.get("ModTime"),
        "size_bytes": None if target.is_directory else target.entry.get("Size"),
    }
    if not target.is_directory:
        payload["hashes"] = content_hashes(target.entry)
        payload["mime_type"] = target.entry.get("MimeType") or None
    elif not args.metadata_only:
        files = [e for e in backend.entries(target.location) if not e.get("IsDir")]
        payload["file_count"] = len(files)
        payload["size_bytes"] = sum(max(0, int(e.get("Size") or 0)) for e in files)
    return payload


def _download(args: argparse.Namespace, backend: RcloneBackend) -> Result:
    return download(
        backend,
        args.source,
        args.destination,
        include=args.include or (),
        overwrite=args.overwrite,
        dry_run=args.dry_run,
        expected_id=args.expected_id,
    )


def _upload(args: argparse.Namespace, backend: RcloneBackend) -> Result:
    return upload(
        backend,
        args.source,
        args.destination,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
    )


def _verify(args: argparse.Namespace, backend: RcloneBackend) -> Result:
    local = resolve_local(args.local_path, must_exist=True)
    target = backend.require(args.drive_path)
    assert target.entry is not None
    if local.is_dir() == target.is_directory:
        paths = local_tree(local) if local.is_dir() else {".": local}
        items = backend.tree(target) if local.is_dir() else {".": Item.of(target.entry)}
        hashes = LocalHashes()
        result = compare(paths, items, hashes)
        if args.download and result.unverifiable:
            streamed = {
                name: backend.sha256(
                    target.location
                    if name == "."
                    else join_location(target.location, name)
                )
                == hashes(name, paths[name], "sha256")
                for name in result.unverifiable
            }
            differing = [name for name, same in streamed.items() if not same]
            result = Comparison(
                changed=sorted([*result.changed, *differing]),
                missing_on_drive=result.missing_on_drive,
                extra_on_drive=result.extra_on_drive,
                unverifiable=[],
            )
    else:
        result = Comparison(["."], [], [], [])
    print_json(
        {
            "rclone_config": str(backend.config_path),
            "local_path": str(local),
            "drive_path": target.path,
            "matches": result.matches,
            "local_type": "directory" if local.is_dir() else "file",
            "drive_type": "directory" if target.is_directory else "file",
            **asdict(result),
        }
    )
    return 0 if result.matches else 3


def _download_tree(args: argparse.Namespace, backend: RcloneBackend) -> Result:
    destination = Path(args.destination).expanduser()
    if args.progress_file is not None and args.progress_file.resolve().is_relative_to(
        destination.resolve()
    ):
        raise DriveToolError("--progress-file must lie outside the subtree destination")
    progress = ProgressFile(args.progress_file) if args.progress_file else None
    try:
        expected = pinned = None
        if args.manifest_pins is not None:
            expected, pinned = read_pinned_manifest(
                backend, args.source, args.manifest_pins
            )
        elif args.expected_manifest is not None:
            expected = read_manifest(args.expected_manifest)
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


HANDLERS: dict[str, Callable[[argparse.Namespace, RcloneBackend], Result]] = {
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


SHARED_OPTIONS = (
    *DRIVE_OPTIONS,
    SharedOption("--timeout-seconds", "Limit for each rclone call", 3600, positive_int),
)


def build_parser() -> CommandParser:
    """Build the Drive skill's command-line parser."""
    parser = CommandParser(
        prog="drive.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_shared_options(parser, SHARED_OPTIONS, shown=True)
    subparsers = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    parser.commands = subparsers.choices

    def command(name: str, summary: str) -> argparse.ArgumentParser:
        added = subparsers.add_parser(name, help=summary, description=summary)
        add_shared_options(added, SHARED_OPTIONS, shown=False)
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
    added.add_argument(
        "--download",
        action="store_true",
        help="Stream files for which Drive reports no hash.",
    )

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


def _what_exists(error: MissingPath, backend: RcloneBackend) -> dict[str, Any]:
    """Show the names next to a missing path, the most similar ones first."""
    target = error.target
    names = sorted(
        entry["Path"] + ("/" if entry.get("IsDir") else "")
        for entry in backend.entries(target.folder, depth=1)
    )
    wanted = PurePosixPath(target.name).parts[0]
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
        backend = RcloneBackend(
            remote_root=args.remote_root,
            executable=args.rclone_bin,
            config_path=config,
            timeout=args.timeout_seconds,
        )
        try:
            result = HANDLERS[args.command](args, backend)
        except MissingPath as error:
            error.details.update(_what_exists(error, backend))
            raise
    except DriveToolError as error:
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
