"""A Google Drive account in memory, at the boundary where the skill starts rclone.

Unlike a local rclone remote it has Drive's two peculiarities: every entry is
addressed by an ID, and one folder may hold several entries with the same name.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / ".agents/skills/tennis-drive/scripts"
TREE_SOURCE = "outputs/court_detection/evaluate/scene-pair-5500-s384-colab/P12-s42"


@dataclass
class Node:
    """One Drive entry; ``content`` is None for a folder."""

    id: str
    name: str
    content: bytes | None = None
    children: list[Node] = field(default_factory=list)

    def named(self, name: str) -> Node | None:
        """Pick the first of several same-named children, as rclone does."""
        return next((child for child in self.children if child.name == name), None)


class MemoryDrive:
    """Executes the rclone commands of the skill against nodes in memory."""

    def __init__(self) -> None:
        self.count = 0
        self.top = Node("top", "")
        self.commands: list[list[str]] = []
        self.before_copy: Callable[[], None] = lambda: None
        self.after_copy: Callable[[], None] = lambda: None
        self.damaged: set[str] = set()
        self.stop_after: int | None = None
        self.folder(".")

    def add(self, parent: Node, name: str, content: bytes | None = None) -> Node:
        """Add an entry even when the folder already has one with this name."""
        self.count += 1
        node = Node(f"id-{self.count}", name, content)
        parent.children.append(node)
        return node

    def folder(self, path: str) -> Node:
        node = self.top
        for name in ("tennis_lab", *PurePosixPath(path).parts):
            node = node.named(name) or self.add(node, name)
        return node

    def put(self, path: str, content: bytes) -> Node:
        parent = self.folder(str(PurePosixPath(path).parent))
        existing = parent.named(PurePosixPath(path).name)
        if existing is None:
            return self.add(parent, PurePosixPath(path).name, content)
        existing.content = content
        return existing

    def nodes(self, start: Node | None = None) -> Iterator[Node]:
        for child in (start or self.top).children:
            yield child
            yield from self.nodes(child)

    def files(self, path: str) -> dict[str, bytes]:
        return {
            name: node.content
            for name, node in self._walk(self.folder(path))
            if node.content is not None
        }

    def _walk(
        self, start: Node, depth: int | None = None, prefix: str = ""
    ) -> Iterator[tuple[str, Node]]:
        for child in start.children:
            yield prefix + child.name, child
            if child.content is None and depth != 1:
                below = None if depth is None else depth - 1
                yield from self._walk(child, below, f"{prefix}{child.name}/")

    def _find(self, location: str) -> tuple[Node, tuple[str, ...]]:
        """Return the deepest existing node and the names missing below it."""
        remote, path = location.split(":", 1)
        node = self.top
        if ",root_folder_id=" in remote:
            wanted = remote.split("=", 1)[1]
            node = next(node for node in self.nodes() if node.id == wanted)
        parts = PurePosixPath(path.lstrip("/")).parts
        for index, name in enumerate(parts):
            found = node.named(name)
            if found is None:
                return node, parts[index:]
            node = found
        return node, ()

    def execute(self, arguments: list[str], progress: Any = None) -> str:
        self.commands.append(arguments)
        operation = arguments[0]
        if operation == "lsjson":
            return json.dumps(self._list(arguments))
        if operation == "listremotes":
            return "gdrive: drive\n"
        if operation in ("copy", "copyto"):
            self.before_copy()
            self._copy(arguments, progress)
            self.after_copy()
            return ""
        node, missing = self._find(arguments[1])
        if operation == "mkdir":
            for name in missing:
                node = self.add(node, name)
        elif operation in ("purge", "deletefile"):
            assert not missing
            next(n for n in self.nodes() if node in n.children).children.remove(node)
        else:
            raise AssertionError(f"Unexpected rclone command: {arguments}")
        return ""

    def _list(self, arguments: list[str]) -> list[dict[str, Any]]:
        node, missing = self._find(arguments[1])
        assert not missing, arguments
        depth = None
        if "--max-depth" in arguments:
            depth = int(arguments[arguments.index("--max-depth") + 1])
        # Filters only narrow what rclone returns; tests with real rclone cover them.
        return [
            {
                "Path": path,
                "Name": child.name,
                "ID": child.id,
                "IsDir": child.content is None,
                "Size": -1 if child.content is None else len(child.content),
                "ModTime": "2026-12-14T12:01:02.345Z",
            }
            | (
                {}
                if child.content is None
                else {"Hashes": {"MD5": hashlib.md5(child.content).hexdigest()}}
            )
            for path, child in self._walk(node, depth)
        ]

    def _copy(self, arguments: list[str], progress: Any) -> None:
        source, destination = arguments[1:3]
        if destination.startswith("gdrive"):
            self._upload(Path(source), destination, "--immutable" in arguments)
            return
        node, missing = self._find(source)
        assert not missing
        files = [(p, n) for p, n in self._walk(node) if n.content is not None]
        if "--files-from-raw" in arguments:
            listing = Path(arguments[arguments.index("--files-from-raw") + 1])
            names = set(listing.read_text().splitlines())
            files = [(path, child) for path, child in files if path in names]
        transferred = 0
        for path, child in files:
            assert child.content is not None
            target = Path(destination) / path
            if target.exists() and target.read_bytes() == child.content:
                continue
            if transferred == self.stop_after:
                raise KeyboardInterrupt
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"?" if path in self.damaged else child.content)
            transferred += 1
        if progress is not None:
            size = sum(len(child.content or b"") for _, child in files)
            progress({"transfers": transferred, "bytes": size})

    def _upload(self, source: Path, destination: str, immutable: bool) -> None:
        paths = [source] if source.is_file() else sorted(source.rglob("*"))
        for path in paths:
            relative = "" if path == source else f"/{path.relative_to(source)}"
            node, missing = self._find(f"{destination}{relative}")
            content = path.read_bytes() if path.is_file() else None
            if path.name in self.damaged:
                content = b"?"
            for name in missing[:-1]:
                node = self.add(node, name)
            if missing:
                self.add(node, missing[-1], content)
            elif content is not None and node.content != content:
                assert not immutable, "rclone --immutable refuses changed files"
                node.content = content


@pytest.fixture
def drive(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Import the CLI module; its siblings become importable by name as well."""
    monkeypatch.syspath_prepend(str(SCRIPTS))
    return importlib.import_module("drive")


@pytest.fixture
def memory() -> MemoryDrive:
    return MemoryDrive()


@pytest.fixture
def backend(
    drive: ModuleType,
    memory: MemoryDrive,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Any:
    """The real backend; only the execution of rclone is replaced."""
    config = tmp_path / "rclone.conf"
    config.touch()
    backend_type: Any = drive.RcloneBackend

    def run(self: Any, arguments: list[str], progress: Any = None) -> str:
        return memory.execute(list(arguments), progress)

    def read(self: Any, location: str, *options: str) -> bytes:
        memory.commands.append(["cat", location, *options])
        node, missing = memory._find(location)
        assert not missing and node.content is not None
        if not options:
            return node.content
        size = int(options[1])
        return node.content[:size] if options[0] == "--head" else node.content[-size:]

    monkeypatch.setattr(backend_type, "run", run)
    monkeypatch.setattr(backend_type, "transfer", run)
    monkeypatch.setattr(backend_type, "read", read)
    return backend_type(
        remote_root="gdrive:tennis_lab",
        executable=sys.executable,
        config_path=config,
    )


@pytest.fixture
def cli(
    drive: ModuleType, backend: Any, capsys: pytest.CaptureFixture[str]
) -> Callable[..., tuple[int, str]]:
    """Run the CLI in-process and return its exit code and stdout."""

    def call(*arguments: str) -> tuple[int, str]:
        capsys.readouterr()
        code = drive.main(
            [
                "--rclone-config",
                str(backend.config_path),
                "--rclone-bin",
                sys.executable,
                *arguments,
            ]
        )
        return code, capsys.readouterr().out

    return call
