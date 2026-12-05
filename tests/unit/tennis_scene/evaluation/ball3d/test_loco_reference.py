from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.tennis_scene.ball_events.meiji_benchmark import CLIP_IDS
from src.tennis_scene.evaluation.ball3d.loco_reference import (
    AUDIT_REFERENCE,
    EXTERNAL_REFERENCE,
    load_audit_reference,
    load_external_reference,
    load_meiji_benchmark,
)
from src.tennis_scene.generate_dataset.manifest import ClipManifest
from src.tennis_scene.ground_truth.contracts import ReferenceIdentity
from src.utils.checksum import dual_sha256
from src.utils.io import write_json_atomic


def test_meiji_reader_accepts_released_v6_with_scene_schema_v5(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    doc = {
        "schema": "tennis_multiview_benchmark_v1",
        "benchmark_id": "meiji_4cam/multiview-v6",
        "scene_schema_version": 5,
        "pilot": False,
        "clips": [{"clip_id": clip} for clip in CLIP_IDS],
        "splits": {
            "train": {"clip_ids": CLIP_IDS[:47]},
            "val": {"clip_ids": CLIP_IDS[47:58]},
            "test": {"clip_ids": CLIP_IDS[58:]},
        },
    }
    write_json_atomic(path, doc)
    reference = load_meiji_benchmark(path, expected_sha256=dual_sha256(path))
    assert reference.scene_version == 5
    assert reference.splits["video_000/clip_062"] == "test"
    write_json_atomic(path, {**doc, "pilot": True})
    with pytest.raises(ValueError, match="published v6"):
        load_meiji_benchmark(path, expected_sha256=dual_sha256(path))


def _identity(frames: int) -> ReferenceIdentity:
    return ReferenceIdentity(
        "video_000/clip_000",
        ("cam0", "cam1", "cam2", "cam3"),
        frames,
        50.0,
        (960, 540),
        {f"cam{i}": str(i) * 64 for i in range(4)},
    )


def test_visual_audit_uses_only_verified_visible_and_absent_rows(
    tmp_path: Path,
) -> None:
    identity = _identity(6)
    path = tmp_path / "audit.json"
    rows = [
        {"camera_id": "cam2", "frame_index": i, "state": state, "center_px": center}
        for i, (state, center) in enumerate(
            [
                ("visible", [13.25, 5.5]),
                ("occluded", None),
                ("unknown", None),
                ("confirmed_absent", None),
                ("out_of_frame", None),
            ]
        )
    ]
    write_json_atomic(
        path, {"schema": "ball_2d_visual_audit.v1", "identity": identity, "rows": rows}
    )
    checksum = dual_sha256(path)
    reference = load_audit_reference(path, identity, expected_sha256=checksum)
    assert reference.source == AUDIT_REFERENCE
    np.testing.assert_array_equal(np.argwhere(reference.present["observed"]), [[2, 0]])
    np.testing.assert_array_equal(
        np.argwhere(reference.confirmed_absent), [[2, 3], [2, 4]]
    )
    assert reference.uv_px[2, 0].tolist() == [13.25, 5.5]
    assert np.isnan(reference.uv_px[2, 1:]).all()
    wrong = replace(identity, video_sha256={**identity.video_sha256, "cam2": "a" * 64})
    with pytest.raises(ValueError, match="video identity"):
        load_audit_reference(path, wrong, expected_sha256=checksum)


def test_external_2d_reference_statuses_and_unknown_visibility(tmp_path: Path) -> None:
    identity = _identity(6)
    clip = ClipManifest(
        tmp_path,
        "meiji_4cam",
        identity.clip_id,
        "video_000",
        "clip_000",
        identity.fps,
        identity.num_frames,
        *identity.source_size_wh,
        identity.camera_ids,
        (),
        (),
    )
    write_json_atomic(clip.manifest_path, {"fixture": True})
    rows = [
        {"frame": i, "x": x, "y": 200.0, "status": status, "visible_in_frame": visible}
        for i, (x, status, visible) in enumerate(
            [
                (100.0, "observed", "yes"),
                (100.0, "observed", "unverified"),
                (300.0, "estimated", "no"),
                (300.0, "interpolated", "unverified"),
                (400.0, "candidate_supported", "yes"),
                (960.0, "observed", "out_of_frame"),
            ]
        )
    ]
    path = tmp_path / "clip_000_ball_positions.json"
    write_json_atomic(
        path,
        {
            "metadata": {"total_cameras": 4, "frames_per_camera": 6, "fps": 50.0},
            "cameras": {
                f"clip_000_{camera}": {
                    "input_file": f"clip_000_{camera}.mp4",
                    "width": 960,
                    "height": 540,
                    "fps": 50.0,
                    "frame_count": 6,
                    "frames": rows,
                }
                for camera in identity.camera_ids
            },
        },
    )
    checksum = dual_sha256(path)
    reference = load_external_reference(
        path,
        clip,
        identity,
        expected_sha256=checksum,
        expected_clip_sha256=clip.digest(),
    )
    assert reference.source == EXTERNAL_REFERENCE
    assert not reference.confirmed_absent.any()
    assert {
        kind: np.flatnonzero(mask[0]).tolist()
        for kind, mask in reference.present.items()
    } == {
        "observed": [0],
        "estimated": [2],
        "interpolated": [3],
        "candidate_supported": [4],
        "approved_all": [0, 1, 2, 3, 4],
    }
    with pytest.raises(ValueError, match="checksum"):
        load_external_reference(
            path,
            clip,
            identity,
            expected_sha256="0" * 64,
            expected_clip_sha256=clip.digest(),
        )
