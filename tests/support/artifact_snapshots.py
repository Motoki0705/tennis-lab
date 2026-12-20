from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from src.utils.artifact_store import ArtifactStoreError, RcloneSnapshotStore


class FilesystemStore(RcloneSnapshotStore):
    def __init__(self, local_root: Path, remote_root: Path, config: Path) -> None:
        super().__init__(local_root, remote="drive", remote_root="runs/proof", config_path=config)
        self.storage = remote_root
        self.failure: str | None = None
        self.commands: list[tuple[str, ...]] = []

    def path(self, value: str) -> Path:
        return self.storage / value.removeprefix("drive:") if value.startswith("drive:") else Path(value)

    def _output(self, *args: str, timeout: int | None = None) -> str:
        del timeout
        self.commands.append(args)
        command = args[0]
        if self.failure == "communication" and command == "copy":
            raise ArtifactStoreError("Injected communication failure")
        if command == "mkdir":
            self.path(args[1]).mkdir(parents=True, exist_ok=True)
        elif command == "lsjson":
            root = self.path(args[1])
            paths = root.rglob("*") if "--recursive" in args else root.iterdir()
            entries = [dict(Path=p.relative_to(root).as_posix(), Name=p.name, IsDir=p.is_dir(),
                            Size=p.stat().st_size if p.is_file() else -1,
                            Hashes={"MD5": hashlib.md5(p.read_bytes()).hexdigest()} if p.is_file() else {}, ID=p.name)
                       for p in sorted(paths)]
            if self.failure == "hash_unavailable":
                for entry in entries:
                    entry["Hashes"] = {}
            if self.failure == "duplicate" and "--recursive" in args and entries:
                entries.append(entries[0])
            return json.dumps(entries)
        elif command in {"copy", "copyto"}:
            source, destination = self.path(args[1]), self.path(args[2])
            if self.failure == "marker" and destination.name == "_SNAPSHOT.json":
                raise ArtifactStoreError("Injected marker publication failure")
            if command == "copyto":
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, destination)
            else:
                selection = (set(Path(args[args.index("--files-from-raw") + 1]).read_text().splitlines())
                             if "--files-from-raw" in args else None)
                for item in source.rglob("*"):
                    if item.is_file() and not ("--exclude" in args and item.name == "_SNAPSHOT.json"):
                        if selection is not None and item.relative_to(source).as_posix() not in selection:
                            continue
                        target = destination / item.relative_to(source)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(item, target)
                if self.failure == "corrupt":
                    target = next(p for p in destination.rglob("*") if p.is_file())
                    target.write_bytes(b"!" + target.read_bytes()[1:])
                if self.failure == "local_mutation":
                    (self.local_root / "late.log").write_text("Written during publication")
        else:
            raise AssertionError(args)
        return ""


@pytest.fixture
def store(tmp_path: Path) -> FilesystemStore:
    config = tmp_path / "rclone.conf"
    config.write_text("[drive]\ntype = drive\n")
    config.chmod(0o600)
    root = tmp_path / "run"
    root.mkdir()
    (root / "checkpoint.pt").write_bytes(b"complete checkpoint")
    (root / "latest.json").write_text('{"checkpoint":"checkpoint.pt"}')
    (root / "train.jsonl").write_text('{"update":1}\n')
    return FilesystemStore(root, tmp_path / "remote", config)
