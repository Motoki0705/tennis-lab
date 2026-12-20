"""Original-coordinate bounds and a completed saved annotation round trip."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.tennis_scene.ball_positions import (
    read_ball_positions,
)
from src.tennis_scene.generate_dataset.manifest import ClipManifest
from src.tennis_scene.match_layout import MatchLayout
from src.utils.io import write_json_atomic
from tests.support.tennis_scene.video_dataset import write_clip_metadata


def test_match_ball_positions_use_half_open_image_bounds_before_float32(tmp_path: Path) -> None:
    layout = MatchLayout(tmp_path / "match_001")
    clip = ClipManifest.load(write_clip_metadata(layout.root, "match_001/clip_012", frames=4, cameras=1, width=20, height=10))
    coords = [(19.9999999, 9.9999999), (20.0, 2.0), (-0.1, 1.0), None]
    rows = [
        {
            "state": state, "frame": i, "xy": coordinate, "reported_visibility": visibility,
            "confidence": .3 if coordinate is not None else None, "support_frames": None,
            "time_seconds": None, "pts": None, "occlusion": None, "break_before": None, "notes": None,
        }
        for i, (state, coordinate, visibility) in enumerate(zip(
            ("candidate_supported", "observed", "interpolated", "unknown"),
            coords, (False, "verified", "unverified", None), strict=True,
        ))
    ]
    payload = {
        "clip_id": clip.clip_id, "created_by": "unknown_external_ai",
        "width": 20, "height": 10, "fps": 30.0, "num_frames": 4, "metadata": None,
        "coordinate_system": "native_pixels_top_left",
        "cameras": {"cam0": {"input_file": "cam0.mp4", "source": None, "target": None, "metadata": None, "frames": rows}},
    }
    pos = layout.ball_positions_json("clip_012")
    write_json_atomic(pos, payload)
    observations = read_ball_positions(pos, clip)
    assert observations.uv_px[0, 0].tolist() == list(coords[0] or ())
    assert observations.rejection.tolist() == [[0, 1, 1, 2]]
    assert observations.triangulation_uv.tolist() == [[[20, 10], [0, 0], [0, 0], [0, 0]]]
    rows[1]["frame"] = 2
    write_json_atomic(pos, payload)
    with pytest.raises(ValueError, match="ordered clip frame"):
        read_ball_positions(pos, clip)


def test_match_ball_positions_reject_swapped_outside_camera_streams(tmp_path: Path) -> None:
    layout = MatchLayout(tmp_path / "match_001")
    clip = ClipManifest.load(write_clip_metadata(layout.root, "match_001/clip_012", frames=1, cameras=2))
    stream = {
        "source": None, "target": None, "metadata": None,
        "frames": [{
            "frame": 0, "xy": (17.5, 25.25), "state": "observed", "confidence": None,
            "reported_visibility": None, "support_frames": None, "time_seconds": None,
            "pts": None, "occlusion": None, "break_before": None, "notes": None,
        }],
    }
    document = {
        "clip_id": clip.clip_id, "created_by": "fixture",
        "coordinate_system": "native_pixels_top_left", "width": clip.width, "height": clip.height,
        "fps": clip.fps, "num_frames": clip.num_frames, "metadata": None,
        "cameras": {
            "cam0": {**stream, "input_file": "clip_012_cam0(1).mp4"},
            "cam1": {**stream, "input_file": "clip_012_cam1.mp4"},
        },
    }
    path = layout.ball_positions_json(clip.clip_name)
    write_json_atomic(path, document)
    assert read_ball_positions(path, clip).camera_ids == ("cam0", "cam1")
    cameras = document["cameras"]
    cameras["cam0"], cameras["cam1"] = cameras["cam1"], cameras["cam0"]
    write_json_atomic(path, document)
    with pytest.raises(ValueError, match="cam0: input filename disagrees"):
        read_ball_positions(path, clip)
