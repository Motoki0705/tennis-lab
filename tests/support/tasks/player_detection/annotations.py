"""Construct player annotations for prepared clips."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.tasks.annotation.prepared.contracts import (
    PLAYER_SCHEMA_VERSION,
    ClipManifest,
    PlayerAnnotation,
    PlayerFrameAnnotation,
    annotation_clip_id,
)

KIT_VERSION = "5.0.0"


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def make_template(manifest: ClipManifest) -> PlayerAnnotation:
    common: dict[str, Any] = {
        "clip_id": annotation_clip_id(manifest),
        "width": manifest.width,
        "height": manifest.height,
        "frame_count": len(manifest.frames),
        "status": "partial",
        "issues": [],
    }
    return PlayerAnnotation(
        schema_version=PLAYER_SCHEMA_VERSION,
        **common,
        frames=[
            PlayerFrameAnnotation(
                frame_index=frame.frame_index,
                reviewed=False,
                players=[],
                notes="",
            )
            for frame in manifest.frames
        ],
    )
