"""Save one match's edit state as four JSON documents."""

from __future__ import annotations

import json
import os
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from src.tennis_scene.human_annotation.project import (
    Clip,
    ClipScore,
    ClipSource,
    HumanAnnotationProject,
    MatchSettings,
    _require_exact_keys,
)
from src.tennis_scene.match_layout import HUMAN_AUTHOR, MatchLayout, match_lock
from src.utils.io import load_json, sync_directory, write_json_atomic

ANNOTATION_SCHEMA_VERSION = 1
_HEADER = {"schema_version": ANNOTATION_SCHEMA_VERSION, "created_by": HUMAN_AUTHOR}
_MATCH_SETTINGS = {"sides", "rules", "first_server"}
_PENDING = ".pending.json"


class StaleAnnotationError(ValueError):
    """The saved match changed since it was opened."""


def annotation_documents(
    layout: MatchLayout, project: HumanAnnotationProject
) -> dict[Path, dict[str, Any]]:
    errors = project.validate()
    if project.match_id != layout.match_id or errors:
        raise ValueError(f"Invalid annotation for {layout.match_id}: {errors}")
    settings = (
        project.match.to_dict() if project.match else dict.fromkeys(_MATCH_SETTINGS)
    )
    cameras = []
    for source in project.sources:
        path = layout.raw_video(source.camera_id)
        if source.path.resolve() != path.resolve():
            raise ValueError(
                f"{source.camera_id}: source must be the registered raw video"
            )
        cameras.append({"camera_id": source.camera_id, "path": layout.relative(path)})
    return {
        layout.match_json: {
            **_HEADER,
            "match_id": project.match_id,
            "cameras": cameras,
            **settings,
            "recorded_on": project.recorded_on,
            "venue": project.venue,
        },
        layout.sync_json: {
            **_HEADER,
            "offsets_sec": {
                source.camera_id: float(source.offset_sec) for source in project.sources
            },
        },
        layout.clips_json: {
            **_HEADER,
            "clips": [
                {
                    "clip_key": clip.clip_key,
                    "name": clip.name,
                    "start_sec": float(clip.start_sec),
                    "end_sec": float(clip.end_sec),
                }
                for clip in project.clips
            ],
        },
        layout.score_json: {
            **_HEADER,
            "scores": {
                clip.clip_key: clip.score.to_dict()
                for clip in project.clips
                if clip.score is not None
            },
        },
    }


def _parse_documents(
    layout: MatchLayout, documents: dict[Path, dict[str, Any]]
) -> HumanAnnotationProject:
    registration, sync, timeline, ledger = (
        documents[path] for path in layout.annotation_files
    )
    for path, document in documents.items():
        if (
            not isinstance(document, dict)
            or type(document.get("schema_version")) is not int
            or any(document.get(key) != value for key, value in _HEADER.items())
        ):
            raise ValueError(f"{path.name}: unsupported annotation schema or author")
    fields = set(_HEADER) | _MATCH_SETTINGS | {"match_id", "cameras"}
    fields.update({"recorded_on", "venue"} & registration.keys())
    _require_exact_keys(registration, fields, name="match")
    _require_exact_keys(sync, set(_HEADER) | {"offsets_sec"}, name="camera sync")
    _require_exact_keys(timeline, set(_HEADER) | {"clips"}, name="rally intervals")
    _require_exact_keys(ledger, set(_HEADER) | {"scores"}, name="point ledger")
    if registration["match_id"] != layout.match_id:
        raise ValueError("match_id disagrees with the match directory")

    offsets, scores = sync["offsets_sec"], ledger["scores"]
    if (
        not isinstance(offsets, dict)
        or not isinstance(scores, dict)
        or not isinstance(registration["cameras"], list)
        or not isinstance(timeline["clips"], list)
    ):
        raise ValueError("Invalid cameras, offsets, intervals or score collection")
    sources = []
    for camera in registration["cameras"]:
        _require_exact_keys(camera, {"camera_id", "path"}, name="camera")
        camera_id = camera["camera_id"]
        path = layout.raw_video(camera_id)
        if camera["path"] != layout.relative(path):
            raise ValueError(f"{camera_id}: invalid raw camera path")
        offset = offsets.get(camera_id)
        if not isinstance(offset, (int, float)) or isinstance(offset, bool):
            raise ValueError(f"{camera_id}: missing or invalid offset")
        sources.append(ClipSource(path, camera_id, float(offset)))
    if offsets.keys() != {source.camera_id for source in sources}:
        raise ValueError("Sync entries must match the registered cameras")

    clips = []
    for item in timeline["clips"]:
        _require_exact_keys(
            item, {"clip_key", "name", "start_sec", "end_sec"}, name="clip"
        )
        key = item["clip_key"]
        if not isinstance(key, str) or not isinstance(item["name"], str):
            raise ValueError("A rally interval requires a string clip key and name")
        start, end = item["start_sec"], item["end_sec"]
        if type(start) not in (int, float) or type(end) not in (int, float):
            raise ValueError("Rally times must be numbers")
        try:
            score = ClipScore.from_dict(scores[key]) if key in scores else None
        except ValueError as error:
            raise ValueError(f"clip '{item['name']}': {error}") from error
        clips.append(Clip(item["name"], start, end, score, key))
    if scores.keys() - {clip.clip_key for clip in clips}:
        raise ValueError("Score entries must refer to saved intervals")
    settings = {key: registration[key] for key in _MATCH_SETTINGS}
    for field in ("recorded_on", "venue"):
        value = registration.get(field)
        if value is not None and not isinstance(value, str):
            raise ValueError(f"{field} must be a string or null")
    project = HumanAnnotationProject(
        match_id=layout.match_id,
        sources=sources,
        clips=clips,
        match=MatchSettings.from_dict(settings)
        if any(value is not None for value in settings.values())
        else None,
        recorded_on=registration.get("recorded_on"),
        venue=registration.get("venue"),
    )
    errors = project.validate()
    if errors:
        raise ValueError(f"Invalid annotation for {layout.match_id}: {errors}")
    return project


def _read_documents(
    layout: MatchLayout,
) -> tuple[dict[Path, dict[str, Any]], str, dict[Path, str]]:
    documents = {}
    digests = {}
    previous = {}
    for path in layout.annotation_files:
        name = layout.relative(path)
        raw = path.read_bytes()
        previous[path] = raw.decode("utf-8")
        documents[path] = json.loads(raw)
        digests[name] = sha256(raw).hexdigest()
    digest = sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()
    return documents, digest, previous


def _restore_file(path: Path, content: str) -> None:
    # The saved digest also covers whitespace in a manually formatted JSON file.
    with NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content.encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _recover(layout: MatchLayout, pending: Path) -> None:
    if not pending.exists():
        return
    previous = load_json(pending)
    allowed = {layout.relative(path): path for path in layout.annotation_files}
    if (
        not isinstance(previous, dict)
        or previous.keys() - allowed.keys()
        or any(
            value is not None and not isinstance(value, str)
            for value in previous.values()
        )
    ):
        raise ValueError(f"Invalid pending annotation save for {layout.match_id}")
    restored_directories: set[Path] = set()
    for name, content in previous.items():
        path = allowed[name]
        if content is None:
            path.unlink(missing_ok=True)
        else:
            _restore_file(path, content)
        restored_directories.add(path.parent)
    for directory in sorted(restored_directories):
        sync_directory(directory)
    pending.unlink()
    sync_directory(pending.parent)


def load_annotation(
    layout: MatchLayout, *, recover: bool = False
) -> tuple[HumanAnnotationProject, str]:
    """Read all four files under one lock and return their combined SHA-256."""
    with match_lock(layout, exclusive=recover):
        pending = layout.annotation_dir / _PENDING
        layout.relative(pending)
        if recover:
            _recover(layout, pending)
        elif pending.exists():
            raise ValueError(
                f"{layout.match_id}: reopen the editor to recover an interrupted annotation save"
            )
        documents, digest, _ = _read_documents(layout)
        return _parse_documents(layout, documents), digest


def save_annotation(
    layout: MatchLayout,
    project: HumanAnnotationProject,
    *,
    expected_digest: str | None = None,
    reuse_identical: bool = False,
) -> str:
    """Commit the edits together, with exact snapshot reuse for a resumed build."""
    updated = annotation_documents(layout, project)
    with match_lock(layout):
        layout.relative(layout.annotation_dir)
        pending = layout.annotation_dir / _PENDING
        layout.relative(pending)
        _recover(layout, pending)
        current, digest, previous_text = (
            _read_documents(layout)
            if any(path.exists() for path in updated)
            else ({}, None, {})
        )
        if expected_digest != digest and not (reuse_identical and current == updated):
            raise StaleAnnotationError(
                f"{layout.match_id}: the saved annotation changed, reload it"
            )
        changed = {
            path: value for path, value in updated.items() if current.get(path) != value
        }
        if changed:
            previous = {
                layout.relative(path): previous_text.get(path) for path in changed
            }
            layout.annotation_dir.mkdir(exist_ok=True)
            # Persist the directory entry and rollback record before replacing
            # any of the files it covers.
            sync_directory(layout.root)
            write_json_atomic(pending, previous)
            sync_directory(pending.parent)
            try:
                for path, value in changed.items():
                    write_json_atomic(path, value)
                for directory in sorted({path.parent for path in changed}):
                    sync_directory(directory)
                _, digest, _ = _read_documents(layout)
                pending.unlink()
            except Exception:
                _recover(layout, pending)
                raise
            # The absence of the rollback record is the durable commit point.
            sync_directory(pending.parent)
        assert digest is not None
        return digest
