"""Read the launcher entry table shared with the Rust stable core."""

import json
import re
from pathlib import Path


def read(code_root: Path) -> dict[str, str]:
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
    entries = {}
    for name, entry in data["entries"].items():
        if (
            not re.fullmatch(r"[a-z][a-z0-9-]*", name)
            or not isinstance(entry, dict)
            or not isinstance(entry.get("module"), str)
            or not re.fullmatch(
                r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", entry["module"], re.ASCII
            )
        ):
            raise ValueError(f"invalid runtime entry: {name}")
        entries[name] = entry["module"]
    return entries
