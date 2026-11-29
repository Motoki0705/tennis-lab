"""Tell an agent session which Skill references changed since it last looked.

A session reads its Skills when it starts, while ``tl`` runs each CLI call
from the newest active generation. A parent CLI response therefore carries
``runtime.skill_notice`` when the generation's Skill references differ from
the snapshot this session last acknowledged.

* The first observation of a session records a baseline and reports nothing.
* A notice is acknowledged by delivering it: the new snapshot is saved before
  the response is printed, so the same change is reported once per session.
* Only local files are read. A response from the acknowledged generation
  reads one state file. Another generation with the same ``.agents/skills``
  tree ID in its manifest also needs one manifest read. Only a changed tree is
  hashed, section by section, to name what changed.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from .context import RuntimeContext, RuntimeContextError, current

SCHEMA_VERSION = 1
SKILLS = ".agents/skills"
MANIFEST = ".tl-generation.json"
DIRECTORY = "skill-notices"
HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
FENCE = re.compile(r"^\s*(```|~~~)")

Snapshot = dict[str, dict[str, str]]


def sections(text: str) -> dict[str, str]:
    """Digest each Markdown section by its heading path."""
    bodies: dict[str, list[str]] = {"": []}
    path: list[str] = []
    key, fenced = "", False
    for line in text.splitlines():
        if FENCE.match(line):
            fenced = not fenced
        heading = None if fenced else HEADING.match(line)
        if heading:
            level, title = len(heading.group(1)), heading.group(2)
            path = [*path[: level - 1], title]
            key = " > ".join(path)
            base, count = key, 2
            while key in bodies:  # Repeated headings keep separate digests.
                key, count = f"{base} ({count})", count + 1
            bodies[key] = []
        bodies[key].append(line)
    return {
        name: hashlib.sha256("\n".join(body).encode()).hexdigest()
        for name, body in bodies.items()
        if name or any(line.strip() for line in body)
    }


def snapshot(root: Path) -> Snapshot:
    return {
        str(path.relative_to(root)): sections(path.read_text(encoding="utf-8"))
        for path in sorted((root / SKILLS).rglob("*.md"))
        if path.is_file()
    }


def changes(before: Snapshot, after: Snapshot) -> list[dict[str, Any]]:
    result = []
    for path in sorted(before.keys() | after.keys()):
        old, new = before.get(path), after.get(path)
        if old == new:
            continue
        if old is None:
            assert new is not None
            result.append({"path": path, "change": "added", "sections": [s for s in new if s]})
        elif new is None:
            result.append({"path": path, "change": "removed", "sections": []})
        else:
            changed = [name for name, digest in new.items() if old.get(name) != digest]
            removed = [name for name in old if name not in new]
            result.append(
                {
                    "path": path,
                    "change": "modified",
                    "sections": [name or "(preamble)" for name in changed]
                    + [f"{name} (removed)" for name in removed],
                }
            )
    return result


def _summary(generation: str, rows: list[dict[str, Any]]) -> str:
    parts = []
    for row in rows:
        name = row["path"].removeprefix(SKILLS + "/")
        if row["change"] != "modified":
            parts.append(f"{name} ({row['change']})")
        else:
            shown = row["sections"][:3]
            more = len(row["sections"]) - len(shown)
            parts.append(
                f"{name}: " + ", ".join(shown) + (f" +{more}" if more > 0 else "")
            )
    return (
        f"Skill references changed in runtime generation {generation}; "
        "re-read them before the next step: " + "; ".join(parts)
    )


def _skills_tree(root: Path) -> str | None:
    path = root / MANIFEST
    try:
        manifest = json.loads(path.read_bytes())
        tree = manifest["tree_ids"].get(SKILLS)
    except (OSError, ValueError, KeyError, AttributeError) as exc:
        raise RuntimeContextError("generation_manifest_invalid", str(path)) from exc
    if tree is not None and not isinstance(tree, str):
        raise RuntimeContextError("generation_manifest_invalid", str(path))
    return tree


def _state_path(state_dir: Path, session: str) -> Path:
    name = hashlib.sha256(session.encode()).hexdigest()[:32]
    return state_dir / DIRECTORY / f"{name}.json"


def _read(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_bytes())
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise RuntimeContextError("skill_notice_state_invalid", str(path)) from exc
    if (
        not isinstance(data, dict)
        or data.get("schema_version") != SCHEMA_VERSION
        or not isinstance(data.get("generation"), str)
        or not isinstance(data.get("sections"), dict)
    ):
        raise RuntimeContextError("skill_notice_state_invalid", str(path))
    return data


def _write(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=".notice-")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, sort_keys=True)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def observe(
    state_dir: Path, session: str, context: RuntimeContext | None = None
) -> dict[str, Any] | None:
    """Return the unseen Skill changes of this generation, acknowledging them."""
    context = current() if context is None else context
    if context.generation is None:
        return None  # Development launches read the Skills of their own tree.
    path = _state_path(state_dir, session)
    saved = _read(path)
    if saved is not None and saved["generation"] == context.generation:
        return None
    tree = _skills_tree(context.code_root)
    record = {
        "schema_version": SCHEMA_VERSION,
        "generation": context.generation,
        "source_sha": context.source_sha,
        "skills_tree": tree,
    }
    if saved is not None and tree is not None and saved.get("skills_tree") == tree:
        _write(path, {**record, "sections": saved["sections"]})
        return None
    current_sections = snapshot(context.code_root)
    _write(path, {**record, "sections": current_sections})
    if saved is None:
        return None
    rows = changes(saved["sections"], current_sections)
    if not rows:
        return None
    return {
        "generation": context.generation,
        "since_generation": saved["generation"],
        "summary": _summary(context.generation, rows),
        "changes": rows,
        "reread": [row["path"] for row in rows if row["change"] != "removed"],
    }
