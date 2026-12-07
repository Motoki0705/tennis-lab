"""Canonical match layout and camera discovery."""

import pytest

from src.tennis_scene.match_layout import MatchLayout, split_match_clip_id


def test_discovers_ordered_cameras_and_derives_match_paths(match_layout: MatchLayout):
    for camera in ("cam2", "cam0", "cam1"):
        match_layout.raw_video(camera).touch()
    assert [path.name for path in match_layout.discover_camera_paths()] == ["cam0.mp4", "cam1.mp4", "cam2.mp4"]
    assert match_layout.relative(match_layout.sync_json) == "human_annotation/sync.json"
    assert match_layout.relative(match_layout.clip_json("clip_009")) == "clips/clip_009/clip.json"
    assert split_match_clip_id("match_1000/clip_1001") == ("match_1000", "clip_1001")


@pytest.mark.parametrize("extra", ["cam2.mp4", "preview.mp4", "cam01.mp4"])
def test_rejects_noncanonical_camera_collection(match_layout: MatchLayout, extra: str):
    (match_layout.raw_dir / "cam0.mp4").touch()
    (match_layout.raw_dir / extra).touch()
    with pytest.raises(ValueError, match="contiguous"):
        match_layout.discover_camera_paths()


def test_missing_cameras_are_explicit(match_layout: MatchLayout):
    with pytest.raises(FileNotFoundError, match="No camera videos"):
        match_layout.discover_camera_paths()
