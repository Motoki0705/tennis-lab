"""Bodies on cam0's clock, and the numbers that expose a bad clip."""

from pathlib import Path

import numpy as np
import pytest

from src.tasks.mono_scene_fm.multiview.placement import (
    body_checks,
    on_reference_clock,
    recorded,
)
from src.tennis_scene.pipeline.components.body.gvhmr import RecoveredBodySegment
from src.tennis_scene.pipeline.components.body.types import BodyParameters
from src.utils.io import save_json


def segment() -> RecoveredBodySegment:
    """Samples at the view's frames 10, 12 and 14. The root turns about z."""
    turn: np.ndarray = np.zeros((3, 3), np.float32)
    turn[:, 2] = np.radians([170, 190, 210])
    pose: np.ndarray = np.zeros((3, 63), np.float32)
    pose[:, 6] = [0.0, 0.4, 0.4]
    return RecoveredBodySegment(
        np.array([10, 12, 14]),
        BodyParameters(
            pose,
            turn,
            np.zeros((3, 10), np.float32),
            np.array([[1, 0, 5], [3, 0, 5], [4, 2, 5]], np.float32),
        ),
        3,
    )


def test_parameters_move_to_the_reference_clock_without_extrapolation() -> None:
    # Frame F of the view is frame F + 0.5 of cam0, so cam0's t is at t - 0.5.
    moved = on_reference_clock(segment(), np.arange(30.0) - 0.5)
    assert moved is not None
    assert moved.source_frames.tolist() == [11, 12, 13, 14]
    p = moved.parameters
    assert p.transl[0] == pytest.approx([1.5, 0, 5])
    assert p.transl[3] == pytest.approx([3.75, 1.5, 5])
    # 170 to 190 degrees passes 180. It does not swing back through zero.
    turned = np.degrees(p.global_orient[:, 2]) % 360
    assert turned == pytest.approx([175, 185, 195, 205], abs=1e-3)
    assert p.body_pose[:, 6] == pytest.approx([0.1, 0.3, 0.4, 0.4])
    assert moved.observed_samples == 3


def test_a_segment_outside_the_clip_is_dropped() -> None:
    assert on_reference_clock(segment(), np.arange(8.0)) is None


def test_checks_report_feet_and_uneven_bones() -> None:
    joints = np.zeros((4, 17, 3))
    joints[:, 15:, 2] = [[0.10, 0.30], [-0.02, 0.10], [0.08, 0.08], [9, 9]]
    joints[:, 13, 2] = joints[:, 15, 2] + 0.40
    joints[:, 14, 2] = joints[:, 16, 2] + 0.44
    joints[:, 7:9, 2], joints[:, 9:11, 2] = 0.3, 0.55  # arms of 0.30 and 0.25 m
    joints[:, 11:13, 2] = 2
    valid: np.ndarray = np.ones((4, 17), bool)
    valid[3] = False  # excluded: ankles at 9 m
    report = body_checks(joints, valid)
    assert report["ankle_height_m"]["median"] == pytest.approx(0.08)
    assert report["ankle_height_m"]["below_ground"] == pytest.approx(1 / 3)
    shin = report["bones"]["shin"]
    assert (shin["left_m"], shin["right_m"]) == pytest.approx((0.40, 0.44))
    assert shin["asymmetry"] == pytest.approx(0.04 / 0.42)
    assert shin["spread_m"] == pytest.approx(0, abs=1e-9)


def test_bodies_of_another_version_of_the_players_are_refused(tmp_path: Path) -> None:
    clips = [dict(clip="video_001-clip_000", sha256="3" * 64)]
    save_json(dict(players_sha256="1" * 64, clips=clips), tmp_path / "manifest.json")
    assert recorded(tmp_path, "1" * 64) == {"video_001-clip_000": "3" * 64}
    with pytest.raises(ValueError, match="another version of the players"):
        recorded(tmp_path, "2" * 64)
