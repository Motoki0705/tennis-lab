"""Original-coordinate bounds and a completed saved annotation round trip."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.tasks.ball_detection.annotation.video import read_annotation, usage_masks
from src.tennis_scene.ball_positions import (
    MatchBallPositions,
    export_video_ball_positions,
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
        "schema_version": 1, "clip_id": clip.clip_id, "created_by": "unknown_external_ai",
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


def test_saved_video_annotation_round_trip_keeps_usage_and_provenance(tmp_path: Path) -> None:
    layout = MatchLayout(tmp_path / "match_001")
    clip = ClipManifest.load(write_clip_metadata(layout.root, "match_001/clip_010", frames=5, cameras=1, width=20, height=10))
    frames: list[dict[str, Any]] = [
        {"frame_index": 0, "pts": 3, "state": "out_of_frame", "occlusion": "not_applicable", "position": None},
        {"frame_index": 1, "pts": 5, "state": "in_frame", "occlusion": "not_occluded", "position": {
            "x": 4.5, "y": 2.75, "provenance": {"kind": "observed", "support_frames": []},
        }},
        {"frame_index": 2, "pts": 8, "state": "in_frame", "occlusion": "occluded", "position": {
            "x": 6.4, "y": 3.5, "provenance": {"kind": "interpolated", "support_frames": [1, 3]},
        }},
        {"frame_index": 3, "pts": 13, "state": "in_frame", "occlusion": "occluded", "position": None, "notes": "Hidden", "break_before": True},
        {"frame_index": 4, "pts": 21, "state": "unknown", "occlusion": "unknown", "position": None},
    ]
    revision = tmp_path / "cam0.json"
    write_json_atomic(revision, {
        "schema_version": "video_ball_annotation.v3",
        "coordinate_system": "native_pixels_top_left_endpoint",
        "source": {
            "camera_id": "cam0", "recording_id": "match-fixture", "file_name": "cam0.mp4",
            "media_sha256": "9"*64, "size_bytes": 10, "width": 20, "height": 10,
            "frame_count": 5, "time_base": "1/110", "nominal_fps": "30/1",
        },
        "target": {"target_semantics": "active_ball", "track_id": "ball"},
        "frame_range": {"start": 0, "stop": 5}, "frames": frames,
    })
    path = export_video_ball_positions(layout, "clip_010", {"cam0": revision}, created_by="Codex fixture")
    assert export_video_ball_positions(layout, "clip_010", {"cam0": revision}, created_by="Codex fixture") == path
    observed = read_ball_positions(path, clip, media_sha256={"cam0": "9"*64})
    assert observed.usable[0].tolist() == list(usage_masks(read_annotation(revision)).position_usable)
    assert observed.triangulation_uv[0, 1:3].tolist() == np.asarray([[4.5, 2.75], [6.4, 3.5]], np.float32).tolist()
    saved = MatchBallPositions.model_validate_json(path.read_bytes()).cameras["cam0"].frames
    assert [row.pts for row in saved] == [3, 5, 8, 13, 21]
    assert saved[2].support_frames == (1, 3)
    assert saved[3].occlusion == "occluded" and saved[3].break_before and saved[3].notes == "Hidden"
    assert saved[1].confidence is None and saved[1].reported_visibility is None
    with pytest.raises(ValueError, match="media SHA-256"):
        read_ball_positions(path, clip, media_sha256={"cam0": "8"*64})
    with pytest.raises(ValueError, match="different ball position document"):
        export_video_ball_positions(layout, "clip_010", {"cam0": revision}, created_by="different fixture")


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
        "schema_version": 1, "clip_id": clip.clip_id, "created_by": "fixture",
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
