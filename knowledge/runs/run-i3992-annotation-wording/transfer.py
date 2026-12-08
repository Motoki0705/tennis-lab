"""Check, apply or restore the recorded match migration under the match lock."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from src.tennis_scene.match_layout import MatchLayout, match_lock
from src.tennis_scene.match_manifest import read_match_inventory, verify_match_manifest
from src.utils.checksum import dual_sha256
from src.utils.io import write_json_atomic

INVENTORY = ("manifest.json", "SHA256SUMS")


def publication_order(changes: dict[str, Any]) -> list[str]:
    return [*sorted(changes.keys() - set(INVENTORY)), *(name for name in INVENTORY if name in changes)]


def checked_path(root: MatchLayout, relative: str) -> Path:
    name = Path(relative)
    if name.is_absolute() or not name.parts or ".." in name.parts or name.as_posix() != relative:
        raise ValueError(f"Invalid recorded path: {relative}")
    path = root.root / name
    root.relative(path)
    if path.is_symlink() or any(parent.is_symlink() for parent in path.parents if parent.is_relative_to(root.root)):
        raise ValueError(f"Expected a physical match file: {relative}")
    return path


class FileHashes:
    """Hash hardlink aliases once while still rejecting changed file identities."""

    def __init__(self) -> None:
        self.by_identity: dict[tuple[int, ...], str] = {}

    def __call__(self, path: Path) -> str | None:
        if not path.exists():
            return None
        if not path.is_file():
            raise ValueError(f"Expected a regular file: {path.name}")
        info = path.stat()
        key = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        if key not in self.by_identity:
            self.by_identity[key] = dual_sha256(path)
        return self.by_identity[key]


def inventory_pins(match: MatchLayout, expected: dict[str, str]) -> dict[str, str]:
    inventory = read_match_inventory(match.root, manifest_sha256=expected["manifest_sha256"])
    if inventory.checksums_sha256 != expected["checksums_sha256"]:
        raise ValueError("The SHA256SUMS generation does not match the receipt")
    return {**inventory.checksums, "SHA256SUMS": inventory.checksums_sha256}


def validate_plan(live: MatchLayout, staged: MatchLayout, receipt: dict[str, Any]) -> None:
    old = inventory_pins(live, receipt["baseline"])
    new = inventory_pins(staged, receipt["candidate"])
    changes = {name: [old.get(name), digest] for name, digest in new.items() if old.get(name) != digest}
    if changes != receipt["files"] or old.keys() - new.keys():
        raise ValueError("The current and staged inventories disagree with the migration receipt")


def check_files(live: MatchLayout, staged: MatchLayout, changes: dict[str, Any]) -> None:
    digest = FileHashes()
    for name, (before, after) in changes.items():
        existing = checked_path(live, name)
        candidate = checked_path(staged, name)
        if digest(existing) != before or digest(candidate) != after:
            raise ValueError(f"The migration file differs from its expected hash: {name}")


def install(source: Path, destination: Path, temporary_directory: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=temporary_directory) as folder:
        link = Path(folder) / "file"
        link.hardlink_to(source)
        link.replace(destination)


def restore(live: MatchLayout, backup: Path, receipt: dict[str, Any]) -> None:
    """Restore replaced files and withdraw only the matching files added by this migration."""
    changes = receipt["files"]
    digest = FileHashes()
    with match_lock(live):
        saved = MatchLayout(backup / live.match_id)
        for name, (before, after) in changes.items():
            if digest(checked_path(live, name)) not in (before, after):
                raise ValueError(f"Cannot overwrite an independently changed file: {name}")
            if before is not None and digest(checked_path(saved, name)) != before:
                raise ValueError(f"Backup checksum mismatch: {name}")
        for name in publication_order(changes):
            path = checked_path(live, name)
            if changes[name][0] is None:
                path.unlink(missing_ok=True)
            else:
                install(checked_path(saved, name), path, backup)
    print(json.dumps(verify_match_manifest(live.root), sort_keys=True))
    inventory_pins(live, receipt["baseline"])


def apply(live: MatchLayout, staged: MatchLayout, backup: Path, receipt: dict[str, Any]) -> None:
    changes = receipt["files"]
    validate_plan(live, staged, receipt)
    with match_lock(live):
        check_files(live, staged, changes)
        backup.mkdir(mode=0o700)
        saved = MatchLayout(backup / live.match_id)
        for name, (before, _) in changes.items():
            if before is not None:
                path = checked_path(saved, name)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.hardlink_to(checked_path(live, name))
        write_json_atomic(backup / "receipt.json", receipt)
        for name in publication_order(changes):
            install(checked_path(staged, name), checked_path(live, name), backup)
    print(json.dumps(verify_match_manifest(live.root), sort_keys=True))
    inventory_pins(live, receipt["candidate"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("dry-run", "apply", "restore"))
    parser.add_argument("--match", required=True, type=Path)
    parser.add_argument("--stage", type=Path)
    parser.add_argument("--backup", type=Path)
    args = parser.parse_args()
    live = MatchLayout(args.match.resolve(strict=True))
    backup = None if args.backup is None else args.backup.resolve()
    if backup is not None and (backup.is_relative_to(live.root) or live.root.is_relative_to(backup)
                               or backup.parent.stat().st_dev != live.root.stat().st_dev):
        parser.error("--backup must be outside the match and on its filesystem")
    if args.mode == "restore":
        if backup is None:
            parser.error("restore requires --backup")
        restore(live, backup, json.loads((backup / "receipt.json").read_bytes()))
        return
    if args.stage is None:
        parser.error(f"{args.mode} requires --stage")
    stage = args.stage.resolve(strict=True)
    staged = MatchLayout(stage / live.match_id)
    if (stage.is_relative_to(live.root) or live.root.is_relative_to(stage)
            or stage.stat().st_dev != live.root.stat().st_dev):
        parser.error("--stage must be outside the target match and on its filesystem")
    receipt = json.loads((stage / "receipt.json").read_bytes())
    if args.mode == "apply":
        if backup is None or backup.exists() or backup.is_relative_to(stage) or stage.is_relative_to(backup):
            parser.error("apply requires a new --backup separate from the staged directory")
        apply(live, staged, backup, receipt)
        return
    validate_plan(live, staged, receipt)
    with match_lock(live, exclusive=False):
        check_files(live, staged, receipt["files"])
    summary = {"replace": Counter(), "add": Counter()}
    for name, (before, _) in receipt["files"].items():
        operation = "add" if before is None else "replace"
        category = "inventory" if name in INVENTORY else Path(name).suffix
        summary[operation][category] += 1
    print(json.dumps({
        "files": len(receipt["files"]), "by_action_and_type": summary,
        "paths": sorted(receipt["files"]),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
