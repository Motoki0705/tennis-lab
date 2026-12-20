from __future__ import annotations

from pathlib import Path
from typing import Any

import av
import numpy as np
import pytest

from src.tasks.event_vlm.db_qa import (
    decode_raw_video_payloads,
    sha256_file_stream,
)
from tests.support.tasks.event_qa import (
    _FAKE_SHA,
    _minimal_snapshot,
)
from tests.support.tasks.event_vlm.db_qa_inputs import _generate


def _write_color_mp4(
    path: Path, frame_colors: list[tuple[int, int, int]], fps: int = 10
) -> None:
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width = 16
        stream.height = 16
        stream.pix_fmt = "yuv420p"
        for rgb in frame_colors:
            arr: np.ndarray[Any, Any] = np.zeros((16, 16, 3), dtype=np.uint8)
            arr[:, :, 0] = rgb[0]
            arr[:, :, 1] = rgb[1]
            arr[:, :, 2] = rgb[2]
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def test_major2_camera_sync_offset_media_hash_and_eof_rejection(tmp_path: Path) -> None:
    # cam0 starts at physical frame 0 (offset 0s), cam1 starts at physical frame 10 (offset 1s at 10fps).
    # Put bright red (220, 20, 20) at synced clip frames 0..9 -> cam0 frames 0..9, cam1 frames 10..19.
    # Put blue (20, 20, 220) at cam1 frames 0..9 so unsynced decoding would read blue instead of red!
    red = (220, 20, 20)
    blue = (20, 20, 220)
    _write_color_mp4(tmp_path / "cam0.mp4", [red] * 12, fps=10)
    _write_color_mp4(tmp_path / "cam1.mp4", [blue] * 10 + [red] * 12, fps=10)
    sha0 = sha256_file_stream(tmp_path / "cam0.mp4")
    sha1 = sha256_file_stream(tmp_path / "cam1.mp4")

    snap = _minimal_snapshot()
    snap["clips"] = [
        {
            "id": 10,
            "clip_id": "video_000/clip_000",
            "split": "train",
            "global_start_sec": 0.0,
            "global_end_sec": 1.0,
            "fps": 10.0,
            "num_frames": 10,
            "metadata_json": {
                "camera_origins": [
                    {
                        "camera_id": "cam0",
                        "offset_sec": 0.0,
                        "source_fps": 10.0,
                        "source_frame_start": 0,
                        "source_frame_end": 9,
                    },
                    {
                        "camera_id": "cam1",
                        "offset_sec": 1.0,
                        "source_fps": 10.0,
                        "source_frame_start": 10,
                        "source_frame_end": 19,
                    },
                ],
                "unlabelable_intervals": [],
            },
        }
    ]
    snap["points"] = [snap["points"][0]]
    snap["ball_events"] = [
        {
            "id": 1001,
            "clip_id": 10,
            "source_event_id": "e001",
            "frame": 5,
            "time_s": 0.5,
            "kind": "shot",
            "subtype": "serve_overhead",
            "status": "certain",
            "court_side": 1,
            "adopted": True,
            "in_point": True,
        }
    ]
    for name in (
        "shot_hitter_estimates",
        "shot_geometry_features",
        "net_plane_crossings",
        "player_position_samples",
    ):
        snap[name] = []
    snap["point_outcome_gt_labels"] = []
    snap["point_outcome_gt_serve_attempts"] = []

    recs, _ = _generate(
        snap,
        snapshot_sha256=_FAKE_SHA,
        available_cameras=("cam0", "cam1"),
        min_cameras=2,
        max_cameras=2,
        media_sha256_by_camera={"cam0": sha0, "cam1": sha1},
    )
    rec = next(r for r in recs if r.question_type == "contact_classification")
    payloads = decode_raw_video_payloads(rec, tmp_path)
    assert len(payloads) == 2
    # Both cam0 and cam1 must decode RED (R > 150, B < 80), proving offset sync works!
    for p in payloads:
        assert float(p.frames[:, :, :, 0].mean()) > 150.0
        assert float(p.frames[:, :, :, 2].mean()) < 80.0

    # Tampered media SHA-256 must fail loudly.
    bad_rec = rec.model_copy(
        update={"media_sha256": {**rec.media_sha256, "cam0": "0" * 64}}
    )
    with pytest.raises(ValueError, match="Media SHA-256 mismatch"):
        decode_raw_video_payloads(bad_rec, tmp_path)

    # Premature EOF must raise RuntimeError instead of duplicating the last frame.
    _write_color_mp4(tmp_path / "cam0.mp4", [red] * 3, fps=10)
    with pytest.raises(RuntimeError, match="Premature EOF"):
        decode_raw_video_payloads(rec, tmp_path, verify_media_sha256=False)
