"""The versions that the review page of the three-camera clips puts together."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.tasks.mono_scene_fm.multiview.inspect_meiji3 import MOTION_VERSION, Versions


def versions(tmp_path: Path, **record: Any) -> Versions:
    path = tmp_path / "motion.json"
    path.write_text(json.dumps(record))
    videos: Any = SimpleNamespace(sha256="these videos")
    other: Any = None  # not read here
    return Versions(videos, other, other, other, other, other, {}, [], motion=path)


def test_the_motion_must_be_that_of_the_same_videos(tmp_path: Path) -> None:
    clips = {"video_000-clip_001": dict(cam0=dict(frame=[0], px=[0.1]))}
    good = dict(version=MOTION_VERSION, videos_sha256="these videos", clips=clips)
    assert versions(tmp_path, **good).moved == clips
    for wrong in (dict(version="v0"), dict(videos_sha256="others")):
        with pytest.raises(ValueError, match="not the motion of these videos"):
            _ = versions(tmp_path, **{**good, **wrong}).moved
