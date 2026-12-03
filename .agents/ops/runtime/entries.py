"""Read the launcher entry table shared with the Rust stable core."""

import json
import re
from pathlib import Path
from typing import Any

MODULE_NAME = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", re.ASCII)


def _table(code_root: Path) -> dict[str, Any]:
    path = code_root / ".agents/ops/runtime/entries.json"
    data = json.loads(path.read_bytes())
    if (
        not isinstance(data, dict)
        or type(data.get("schema_version")) is not int
        or data["schema_version"] != 1
        or not isinstance(data.get("entries"), dict)
        or not data["entries"]
    ):
        raise ValueError("invalid runtime entries schema")
    return data


def session_migration_enabled(code_root: Path) -> bool:
    target = _table(code_root).get("board_session_migration", False)
    if type(target) is not bool:
        raise ValueError("invalid board session migration setting")
    return target


def read(code_root: Path) -> dict[str, str]:
    data = _table(code_root)
    entries = {}
    for name, entry in data["entries"].items():
        if (
            not re.fullmatch(r"[a-z][a-z0-9-]*", name)
            or not isinstance(entry, dict)
            or not isinstance(entry.get("module"), str)
            or not MODULE_NAME.fullmatch(entry["module"])
        ):
            raise ValueError(f"invalid runtime entry: {name}")
        entries[name] = entry["module"]
    return entries


def runnable_source(code_root: Path, module: str) -> Path:
    """Resolve a runnable file using the stable core's two search paths."""
    if not MODULE_NAME.fullmatch(module):
        raise ValueError(f"invalid Python module {module!r}")
    root = code_root.resolve(strict=True)

    def file_in_tree(path: Path) -> Path | None:
        if not path.is_file():
            return None
        source = path.resolve(strict=True)
        if not source.is_relative_to(root):
            raise ValueError(f"module source escapes {root}: {path}")
        return source

    parents = [root / ".agents/ops", root]
    parts = module.split(".")
    for index, part in enumerate(parts):
        portions = []
        for directory in parents:
            stem = directory / part
            if file_in_tree(stem / "__init__.py") is not None:
                # A regular package takes priority over earlier namespace portions.
                portions = [stem]
                break
            if source := file_in_tree(stem.with_suffix(".py")):
                if index + 1 != len(parts):
                    raise ValueError(f"module {module!r} has a non-package parent")
                return source
            portions.append(stem)
        parents = portions
    for package in parents:
        if source := file_in_tree(package / "__main__.py"):
            return source
    raise ValueError(f"module {module!r} has no runnable source in {root}")
