"""Encode and resolve media references stored in a scene index."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.pipeline.contracts import ClipSource
from src.tennis_scene.pipeline.storage.codec import restore_type
from src.utils.io import json_value


def match_for_scene(directory: Path) -> MatchLayout | None:
    if directory.name != "scene" or directory.parent.parent.name != "clips":
        return None
    layout = MatchLayout(directory.parent.parent.parent)
    if layout.clip_scene_dir(directory.parent.name) != directory:
        raise ValueError("Invalid match scene directory")
    layout.relative(directory)
    return layout


def scene_source_document(directory: Path, source: ClipSource | Mapping[str, Any]) -> dict[str, Any]:
    document: dict[str, Any] = json_value(source)
    layout = match_for_scene(directory)
    if layout is None:
        return document
    name = layout.clip_name(document["clip_id"])
    if directory != layout.clip_scene_dir(name):
        raise ValueError("Scene source ID does not match the clip directory")
    for video in document["videos"]:
        path = layout.clip_video(name, video["camera_id"])
        relative = layout.relative(path)
        if video["path"] not in (relative, str(path.resolve())):
            raise ValueError(f"{document['clip_id']}: media is outside the registered clip")
        video["path"] = relative
    return document


def scene_video_path(directory: Path, clip_id: str, camera_id: str, value: str) -> Path:
    layout = match_for_scene(directory)
    if layout is None:
        return Path(value)
    name = layout.clip_name(clip_id)
    path: Path = layout.clip_video(name, camera_id)
    if layout.clip_scene_dir(name) != directory or value != layout.relative(path):
        raise ValueError(f"{clip_id}: scene media must be match-relative")
    return path


def scene_videos(directory: Path, source: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return the saved video records with paths that open; a match store keeps them match-relative."""
    return [
        {**video, "path": str(scene_video_path(directory, source["clip_id"], video["camera_id"], video["path"]))}
        for video in source["videos"]
    ]


def read_scene_source(directory: Path, document: dict[str, Any]) -> ClipSource:
    values = {**document, "videos": scene_videos(directory, document)}
    source: ClipSource = restore_type(values, ClipSource)
    return source
