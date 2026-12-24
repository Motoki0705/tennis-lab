"""Generate a Meiji dataset from one synchronized match without a scene run."""

from __future__ import annotations

import hashlib
import json
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest

from src.tasks.ball_detection.data.datasets.contracts import MeijiFrame
from src.tasks.ball_detection.generate_dataset.generation import Generation, Meiji
from src.tasks.ball_detection.visualization.io.store_frames import StoreSceneFrames
from src.tasks.base.annotation.media import encode_video
from src.utils.io import save_json_atomic
from tests.support.tasks.ball_detection.meiji import match_events
from tests.support.tennis_scene.video_dataset import write_clip_metadata


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def recording(tmp_path: Path) -> Generation:
    root = tmp_path / "match_007"
    name = "match_007/clip_001"
    fps = Fraction(60000, 1001)
    directory = write_clip_metadata(
        root,
        name,
        cameras=4,
        frames=2,
        fps=float(fps),
        width=1920,
        height=1080,
    )
    (directory / "media").mkdir()
    cameras = {}
    hashes = {}
    for index in range(4):
        camera = f"cam{index}"
        media = directory / "media" / f"{camera}.mp4"
        encode_video(
            media,
            width=1920,
            height=1080,
            time_base=Fraction(1, 60000),
            rate=fps,
            crf=0,
            preset="ultrafast",
            frames=(
                (
                    av.VideoFrame.from_ndarray(
                        np.full((24, 32, 3), 40 * index + frame * 10, np.uint8),
                        format="rgb24",
                    ),
                    frame * 1001,
                    1001,
                )
                for frame in range(2)
            ),
        )
        hashes[camera] = _sha(media)
        cameras[camera] = dict(
            input_file=media.name,
            metadata=None,
            source=None,
            target=None,
            frames=[
                dict(
                    frame=frame,
                    state="observed" if frame == 0 else "estimated",
                    xy=[1919.0, 1079.0] if frame == 0 else [-1.5, 8.0],
                    confidence=None,
                    reported_visibility=None,
                    support_frames=None,
                    time_seconds=None,
                    pts=None,
                    occlusion=None if frame == 0 else "occluded",
                    break_before=None,
                    notes=None,
                )
                for frame in range(2)
            ],
        )
    events = match_events(name, float(fps), hashes)
    events["schema_version"] = 1
    save_json_atomic(events, root / "ai_annotation/ball_events/clip_001.json")
    save_json_atomic(
        dict(
            schema_version=1,
            clip_id=name,
            created_by="fixture",
            coordinate_system="native_pixels_top_left",
            width=1920,
            height=1080,
            num_frames=2,
            fps=float(fps),
            cameras=cameras,
            metadata=dict(media_sha256=hashes),
        ),
        root / "ai_annotation/ball_positions/clip_001.json",
    )
    save_json_atomic(
        dict(created_by="human", offsets_sec={cam: 0.0 for cam in cameras}),
        root / "human_annotation/sync.json",
    )
    save_json_atomic(
        dict(match_id=root.name, splits=dict(train=[], val=["clip_001"], test=[])),
        root / "evaluation/splits.json",
    )
    clip = directory / "clip.json"
    save_json_atomic(
        dict(
            match_id=root.name,
            clips=[
                dict(
                    clip_id=name,
                    clip=dict(
                        path=clip.relative_to(root).as_posix(), sha256=_sha(clip)
                    ),
                )
            ],
        ),
        root / "manifest.json",
    )
    return Generation(
        Meiji(dataset="meiji", root=root.name, workers=1),
        root,
        tmp_path / "published/meiji",
    )


@pytest.mark.parametrize("fault", [None, "media", "pts", "no_point"])
def test_recording_binds_native_points_to_decoded_camera_frames(
    recording: Generation, fault: str | None
) -> None:
    root = recording.path
    path = root / "ai_annotation/ball_positions/clip_001.json"
    positions = json.loads(path.read_bytes())
    second = positions["cameras"]["cam1"]["frames"]
    if fault == "media":
        positions["metadata"]["media_sha256"]["cam1"] = positions["metadata"][
            "media_sha256"
        ]["cam2"]
    elif fault == "pts":
        second[0]["pts"], second[1]["pts"] = 0, 1000
    elif fault == "no_point":
        second[0].update(xy=None, state="unknown")
    save_json_atomic(positions, path)
    (root / "SHA256SUMS").write_text(
        "".join(
            f"{_sha(file)}  {file.relative_to(root).as_posix()}\n"
            for file in sorted(root.rglob("*"))
            if file.is_file()
        )
    )
    if fault is not None:
        message = {
            "media": "media SHA-256",
            "pts": "annotation PTS",
            "no_point": "requires a coordinate",
        }
        with pytest.raises(ValueError, match=message[fault]):
            recording.build()
        assert not recording.destination.exists()
        return
    dataset = recording.build()
    dataset.verify()
    assert [m.camera_id for m in dataset.split_clips("val")] == [
        "cam0",
        "cam1",
        "cam2",
        "cam3",
    ]
    clip = dataset.read_clip("meiji/match_007/clip_001/cam1")
    assert [row.pts for row in clip] == [0, 1001]
    assert clip[1].time_base == Fraction(1, 60000)
    assert clip[1].annotation_pts is None and clip[1].annotation_time_seconds is None
    assert clip[0].balls[0].xy_native == (1919.0, 1079.0)
    assert clip[0].balls[0].xy_image == (1279.0, 719.0)
    assert clip[1].balls[0].xy_native == (-1.5, 8.0)
    assert isinstance(clip.rows[1], MeijiFrame)
    assert clip.rows[1].reported_occlusion == "occluded"
    assert clip[1].balls[0].occluded is True
    assert clip[1].absence_reason is None
    frames = StoreSceneFrames(dataset, clip)
    assert frames.read_rgb(0).shape == (720, 1280, 3)
    assert frames.labels(1)[0].state == "estimated"
