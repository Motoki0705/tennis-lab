from __future__ import annotations

import copy
import hashlib
import importlib
import sys
from pathlib import Path, PurePosixPath
from types import ModuleType
from typing import Any

import pytest

TREE_SOURCE = "outputs/court_detection/evaluate/scene-pair-5500-s384-colab/P12-s42"


@pytest.fixture
def modules(monkeypatch: pytest.MonkeyPatch) -> tuple[ModuleType, ModuleType]:
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / ".agents/skills/tennis-drive/scripts"))
    return importlib.import_module("drive_core"), importlib.import_module(
        "drive_management"
    )


@pytest.fixture
def backend(modules: tuple[ModuleType, ModuleType], tmp_path: Path) -> Any:
    core, _ = modules
    config = tmp_path / "rclone.conf"
    config.write_text("[gdrive]\ntype = local\n")
    return core.RcloneBackend(
        remote_root="gdrive:tennis_lab",
        executable=sys.executable,
        config_path=config,
    )


@pytest.fixture
def recording_tree_backend(
    modules: tuple[ModuleType, ModuleType], tmp_path: Path
) -> Any:
    """Run real resolution/snapshot/hash logic; replace just rclone execution."""
    core, _ = modules
    config = tmp_path / "rclone.conf"
    config.touch()

    backend_type: Any = core.RcloneBackend

    class RecordingBackend(backend_type):
        def __init__(self) -> None:
            super().__init__(
                remote_root="gdrive:tennis_lab",
                executable=sys.executable,
                config_path=config,
            )
            self.commands: list[list[str]] = []
            self.fault = ""
            self.readbacks = 0
            self.files = {"evaluation.json": b"report", "domain/sample.png": b"image"}
            self.entries: list[dict[str, Any]] = []
            self.configure(self.files)

        def configure(self, files: dict[str, bytes]) -> None:
            self.files = files
            directories = {
                str(parent)
                for name in files
                for parent in PurePosixPath(name).parents
                if str(parent) != "."
            }
            self.entries = [
                {"Path": name, "IsDir": True, "ID": f"dir-{name}"}
                for name in sorted(directories)
            ] + [
                {
                    "Path": name,
                    "IsDir": False,
                    "ID": f"file-{name}",
                    "Size": len(content),
                    "Hashes": {"MD5": hashlib.md5(content).hexdigest()},
                    "ModTime": "fixed",
                }
                for name, content in files.items()
            ]

        def json(self, args: list[str]) -> Any:
            self.commands.append(args)
            assert args[0] == "lsjson", args
            if "--recursive" in args:
                self.readbacks += 1
                entries = copy.deepcopy(self.entries)
                if self.fault == "duplicate-directory":
                    entries.append(
                        {"Path": "domain", "IsDir": True, "ID": "duplicate-dir"}
                    )
                elif self.fault == "duplicate-file":
                    entries.append(copy.deepcopy(entries[-1]))
                elif self.fault == "missing":
                    entries = [
                        entry for entry in entries if entry["Path"] != "evaluation.json"
                    ]
                elif self.fault == "extra":
                    entries.append(
                        {
                            "Path": "extra",
                            "IsDir": False,
                            "Size": 0,
                            "Hashes": {"MD5": hashlib.md5(b"").hexdigest()},
                        }
                    )
                elif self.fault == "unverifiable":
                    entries[-1]["Hashes"] = {}
                elif self.fault == "modified":
                    entries[-1]["Hashes"]["MD5"] = hashlib.md5(b"other").hexdigest()
                elif self.fault == "during-transfer" and self.readbacks > 1:
                    entries[-1]["ID"] = "replacement-with-same-content"
                elif self.fault == "unsafe":
                    entries[-1]["Path"] = "../escaped"
                return entries
            parts = ["tennis_lab", *PurePosixPath(TREE_SOURCE).parts]
            parent = "gdrive:"
            for index, name in enumerate(parts):
                if args[1] == parent:
                    entry = {"Name": name, "IsDir": True, "ID": name}
                    duplicate = self.fault == "duplicate-ancestor" and index == 0
                    duplicate |= (
                        self.fault == "late-duplicate-ancestor"
                        and self.readbacks > 0
                        and index == 0
                    )
                    return (
                        [entry, {**entry, "ID": "duplicate-root"}]
                        if duplicate
                        else [entry]
                    )
                parent = (
                    parent.rstrip("/") + ("" if parent.endswith(":") else "/") + name
                )
            prefix = self.remote_path(TREE_SOURCE)
            if args[1] == prefix or args[1].startswith(prefix + "/"):
                parent_name = args[1][len(prefix) :].lstrip("/") or "."
                return [
                    {**entry, "Name": PurePosixPath(entry["Path"]).name}
                    for entry in self.entries
                    if str(PurePosixPath(entry["Path"]).parent) == parent_name
                ]
            raise AssertionError(f"Unexpected listing: {args}")

        def stat(self, location: str, *, hashes: bool = False) -> dict[str, Any]:
            self.commands.append(["lsjson", location, "--stat"])
            prefix = self.remote_path(TREE_SOURCE) + "/"
            content = (
                self.files[location[len(prefix) :]]
                if location.startswith(prefix)
                else Path(location).read_bytes()
            )
            return {
                "IsDir": False,
                "Size": len(content),
                "Hashes": {"MD5": hashlib.md5(content).hexdigest()},
            }

        def run(self, args: list[str], **kwargs: Any) -> None:
            self.commands.append(args)
            assert args[0] in {"copy", "copyto"}, args
            target = Path(args[2])
            if args[0] == "copyto":
                name = args[1][len(self.remote_path(TREE_SOURCE)) + 1 :]
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(self.files[name])
                return
            for name, content in self.files.items():
                path = target / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
            if self.fault == "corrupt-transfer":
                (target / "domain/sample.png").write_bytes(b"other")
            kwargs["progress"](
                {
                    "transfers": len(self.files),
                    "bytes": sum(map(len, self.files.values())),
                }
            )

    return RecordingBackend()
