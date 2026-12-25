"""Video target preflight rejects every malformed selection before output creation."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.tennis_scene.pipeline.orchestration.clip_inputs import prepare_video_inputs
from src.utils import checksum
from src.utils.video import VideoInfo
from tests.support.tennis_scene.video_dataset import add_clip


@pytest.fixture
def dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "match_001"
    for key in ("match_001/clip_000", "match_001/clip_001"):
        add_clip(root, key)
    monkeypatch.setattr("src.tennis_scene.pipeline.orchestration.source.probe_video_info", lambda _: VideoInfo(30., 1280, 720, 24))
    return root


@pytest.mark.parametrize("selection,expected", [(None, ("match_001/clip_000", "match_001/clip_001")),
    (("match_001/clip_001",), ("match_001/clip_001",))])
def test_video_all_and_explicit_subset_are_frozen(dataset: Path, selection, expected) -> None:
    prepared = prepare_video_inputs(dataset, selection)
    add_clip(dataset, "match_001/clip_002")
    assert tuple(clip.inputs.record.clip_id for clip in prepared) == expected
    assert all(clip.media.source.camera_ids == ("cam0", "cam1", "cam2") for clip in prepared)


def test_all_checks_of_one_file_share_one_read(dataset: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    files = {path for path in (dataset / "clips").rglob("*") if path.is_file()}
    newest = max(path.stat().st_ctime_ns for path in files)
    monkeypatch.setattr(checksum.time, "time_ns", lambda: newest + 10**9)
    read = MagicMock(wraps=checksum._read_and_hash)
    monkeypatch.setattr(checksum, "_read_and_hash", read)
    prepare_video_inputs(dataset)
    assert sorted(call.args[0] for call in read.call_args_list) == sorted(files)


@pytest.mark.parametrize("selection,error,message", [
    (("match_002/clip_000",), KeyError, "Unknown"),
    (("match_001/unknown",), KeyError, "Unknown"),
    (("match_001/clip_000", "match_001/clip_000"), ValueError, "unique"),
    ((), ValueError, "nonempty"),
])
def test_invalid_targets_create_no_outputs(dataset: Path, selection, error, message: str) -> None:
    with pytest.raises(error, match=message):
        prepare_video_inputs(dataset, selection)
    assert not list(dataset.rglob("annotations"))


@pytest.mark.parametrize("change,message", [
    ({"num_frames": 23}, "timeline"), ({"video_paths": ["cam0.mp4"] * 3}, "invalid paths"),
    ({"camera_ids": ["cam0", "cam0", "cam2"]}, "must align"),
    ({"clip_id": "match_002/clip_001"}, "disagrees with directory"), ({"video_paths": ["cam0.mp4", "cam1.mp4", "missing.mp4"]}, "invalid paths"),
])
def test_invalid_clip_manifest_stops_preflight(dataset: Path, change: dict, message: str) -> None:
    path = dataset / "clips/clip_001/clip.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **change}))
    with pytest.raises(ValueError, match=message):
        prepare_video_inputs(dataset)
    assert not list(dataset.rglob("annotations"))


@pytest.mark.parametrize("info,message", [
    (VideoInfo(30., 1280, 720, 23), "frame count"),
    (VideoInfo(29., 1280, 720, 24), "FPS"),
    (VideoInfo(30., 640, 360, 24), "image size"),
])
def test_actual_camera_media_must_be_synchronized(dataset: Path, monkeypatch: pytest.MonkeyPatch, info: VideoInfo, message: str) -> None:
    monkeypatch.setattr("src.tennis_scene.pipeline.orchestration.source.probe_video_info",
        lambda path: info if path.parent.parent.name == "clip_001" and path.stem == "cam2" else VideoInfo(30., 1280, 720, 24))
    with pytest.raises(ValueError, match=message):
        prepare_video_inputs(dataset)
    assert not list(dataset.rglob("annotations"))


def test_actual_media_must_match_registered_timeline(dataset: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.tennis_scene.pipeline.orchestration.source.probe_video_info", lambda _: VideoInfo(30., 1280, 720, 25))
    with pytest.raises(ValueError, match="Actual media timeline"):
        prepare_video_inputs(dataset)
