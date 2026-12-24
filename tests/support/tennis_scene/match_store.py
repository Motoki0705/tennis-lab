"""Place a fixture store where a published match keeps it."""

from __future__ import annotations

import json
import shutil
from pathlib import Path


def move_into_match(store: Path, match: Path) -> Path:
    """Move a store to ``clips/clip_000/scene`` and make its media match-relative, as a published match does."""
    clip = match / "clips/clip_000"
    (clip / "media").mkdir(parents=True)
    document = json.loads((store / "scene.json").read_text())
    for video in document["source"]["videos"]:
        media = clip / "media" / f"{video['camera_id']}.mp4"
        shutil.move(video["path"], media)
        video["path"] = media.relative_to(match).as_posix()
    document["source"]["clip_id"] = f"{match.name}/clip_000"
    (store / "scene.json").write_text(json.dumps(document))
    shutil.move(store, clip / "scene")
    return clip / "scene"
