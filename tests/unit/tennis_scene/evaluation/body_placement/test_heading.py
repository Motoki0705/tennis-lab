from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from src.tennis_scene.evaluation.body_placement.heading import (
    FaceRule,
    HeadingReason,
    heading_reference_columns,
    physical_heading_rad,
    player_frame_keys,
)
from src.utils.geometry.triangulation import PinholeCamera


def _set_pair(
    xyz: NDArray[np.float64], left: int, right: int, front_deg: float, width: float
) -> None:
    angle = np.deg2rad(front_deg)
    offset = width / 2 * np.array([np.sin(angle), -np.cos(angle)])
    xyz[..., left, :2] = -offset
    xyz[..., right, :2] = offset


def _observations(
    size: int,
) -> tuple[dict[str, NDArray[Any]], tuple[PinholeCamera, ...]]:
    xyz = np.zeros((1, size, 17, 3))
    _set_pair(xyz, 11, 12, 10, 0.30)
    _set_pair(xyz, 5, 6, 40, 0.44)
    xyz[..., 0, :2] = [0.094, 0.034]
    xyz[..., [1, 2], :2] = [[0.05, 0.04], [0.07, 0.004]]
    xyz[..., [3, 4], :2] = [[-0.03, 0.09], [0.03, -0.09]]
    cameras = tuple(
        PinholeCamera(
            f"cam{view}",
            np.diag([1000.0, 1200.0, 1.0]),
            np.eye(3),
            np.array([view * 0.75, 0.1, 5.0]),
        )
        for view in range(3)
    )
    pixels = np.stack([camera.project(xyz)[0] for camera in cameras], axis=2)
    camera_shape = pixels.shape[:-1]
    return {
        "camera_ids": np.array(["cam0", "cam1", "cam2"]),
        "measured_joints_court_m": xyz,
        "measured_joints_valid": np.ones((1, size, 17), bool),
        "triangulation_inliers": np.ones(camera_shape, bool),
        "triangulation_reprojection_px": np.full(camera_shape, 2.0),
        "observations_px": pixels,
        "observation_visibility": np.ones(camera_shape, bool),
        "observation_confidence": np.full(camera_shape, 0.9),
        "frame_ambiguous": np.zeros((1, size), bool),
        "id_ambiguous": np.zeros((1, size), bool),
    }, cameras


def test_face_resolves_torso_twist_and_whole_body_label_reversal() -> None:
    trace, cameras = _observations(4)
    xyz = trace["measured_joints_court_m"]
    xyz[0, 1, [5, 6, 11, 12]] = xyz[0, 1, [6, 5, 12, 11]]
    xyz[0, 2, [5, 6]] = xyz[0, 2, [6, 5]]
    trace["id_ambiguous"][0, 3] = True
    trace["triangulation_inliers"][0, 0, 2, 4] = False
    trace["observation_confidence"][0, 0, :, 4] = [0.6, 0.8, 0.1]
    # The observation cohort includes rows with no recovered segment or final output.
    trace["body_segment_id"] = np.full((1, 4), -1, np.int64)
    trace["root_valid"] = np.zeros((1, 4), bool)
    result = heading_reference_columns(trace, cameras)
    for name, degrees in (
        ("reference", 25),
        ("reference_hip", 10),
        ("reference_shoulder", 40),
    ):
        np.testing.assert_allclose(np.rad2deg(result[f"{name}_heading_rad"]), degrees)
    np.testing.assert_array_equal(
        result["reference_torso_label_conflict"], [[False, False, True, False]]
    )
    np.testing.assert_array_equal(
        result["heading_score_mask"], [[True, True, False, False]]
    )
    np.testing.assert_array_equal(
        result["reference_heading_support_views"], [[2, 3, 3, 3]]
    )
    np.testing.assert_array_equal(
        result["reference_heading_face_keypoints"][0, 0], [0, 3, 4]
    )
    np.testing.assert_allclose(
        result["reference_heading_face_confidence"][0, 0], [0.9, 0.9, 0.7]
    )


def test_reference_explains_missing_geometry_without_filling_from_adjacent_frames() -> (
    None
):
    trace, cameras = _observations(9)
    xyz, measured = trace["measured_joints_court_m"], trace["measured_joints_valid"]
    measured[0, 1, [5, 11]] = False
    _set_pair(xyz[0, 2], 11, 12, 10, 0.04)
    _set_pair(xyz[0, 2], 5, 6, 40, 0.11)
    _set_pair(xyz[0, 3], 5, 6, 50, 0.44)
    measured[0, 4, 3] = False
    trace["triangulation_inliers"][0, 5, 1, 3] = False
    trace["triangulation_inliers"][0, 5, 2, 4] = False
    xyz[0, 6, 0, :2] = [0.001, 0.002]
    xyz[0, 7, 0, :2] = [
        0.16,
        -0.18,
    ]  # Large cue with a low fraction along the torso normal.
    measured[0, 8, 11] = False
    result = heading_reference_columns(trace, cameras)
    np.testing.assert_array_equal(
        result["reference_heading_reason"][0],
        [
            HeadingReason.VALID,
            HeadingReason.TORSO_MISSING,
            HeadingReason.TORSO_TOO_NARROW,
            HeadingReason.TORSO_DISAGREEMENT,
            HeadingReason.FACE_MISSING,
            HeadingReason.FACE_INSUFFICIENT_SHARED_VIEWS,
            HeadingReason.FACE_INDETERMINATE,
            HeadingReason.FACE_INDETERMINATE,
            HeadingReason.VALID,
        ],
    )
    assert np.isnan(result["reference_heading_rad"][0, 1:8]).all()
    assert np.isnan(result["reference_heading_face_confidence"][0, 1:8]).all()
    assert (result["reference_heading_face_keypoints"][0, 1:8] == -1).all()
    assert (result["reference_heading_support_views"][0, 1:8] == 0).all()
    assert result["reference_shoulder_width_m"][0, 2] == pytest.approx(0.11)
    assert np.isnan(result["reference_hip_width_m"][0, 8])
    assert result["reference_hip_heading_rad"][0, 3] == pytest.approx(np.deg2rad(10))
    assert result["reference_shoulder_heading_rad"][0, 3] == pytest.approx(
        np.deg2rad(50)
    )
    assert result["reference_heading_rad"][0, 8] == pytest.approx(np.deg2rad(40))
    assert not result["heading_score_mask"][0, 8]


def test_d0_adds_eyes_but_abstains_on_inconsistent_face_cues() -> None:
    trace, cameras = _observations(3)
    trace["measured_joints_valid"][0, 0, 3] = False
    trace["observation_confidence"][0, 1, :, 3] = 0.49
    trace["measured_joints_court_m"][0, 2, [1, 2], 0] += 0.1
    primary = heading_reference_columns(trace, cameras)
    d0 = heading_reference_columns(trace, cameras, face_rule=FaceRule.NOSE_EARS_OR_EYES)
    np.testing.assert_array_equal(
        primary["reference_heading_reason"], [[HeadingReason.FACE_MISSING, 0, 0]]
    )
    np.testing.assert_array_equal(primary["heading_score_mask"], [[False, False, True]])
    np.testing.assert_array_equal(
        d0["reference_heading_reason"], [[0, 0, HeadingReason.FACE_CONFLICT]]
    )
    np.testing.assert_array_equal(
        d0["reference_heading_face_keypoints"][0], [[0, 1, 2], [0, 3, 4], [-1, -1, -1]]
    )
    np.testing.assert_array_equal(d0["reference_heading_strong"], [[True, True, False]])
    np.testing.assert_allclose(np.rad2deg(d0["reference_heading_rad"][0, :2]), [25, 25])
    assert np.isnan(d0["reference_heading_rad"][0, 2])


def test_left_right_swap_uses_the_held_out_view_and_keeps_the_angle() -> None:
    trace, cameras = _observations(4)
    trace["triangulation_inliers"][0, :, 2] = False
    trace["triangulation_inliers"][0, 1, 2, 5] = True
    trace["observation_visibility"][0, 2, 2, 5] = False
    pixels = trace["observations_px"]
    pixels[0, :3, 2, [5, 6]] = pixels[0, :3, 2, [6, 5]]
    pixels[0, 0, 0, [5, 6]] = pixels[
        0, 0, 0, [6, 5]
    ]  # Inlier view is excluded from the test.
    result = heading_reference_columns(trace, cameras)
    np.testing.assert_array_equal(
        result["reference_lr_swap_tested"][0, :, 2, 0], [True, False, False, True]
    )
    np.testing.assert_array_equal(
        np.argwhere(result["reference_lr_swap_suspect"]), [[0, 0, 2, 0]]
    )
    np.testing.assert_array_equal(
        result["reference_lr_swap_suspected"], [[True, False, False, False]]
    )
    np.testing.assert_array_equal(result["reference_heading_strong"], [[True] * 4])
    np.testing.assert_array_equal(
        result["heading_score_mask"], [[False, True, True, True]]
    )
    np.testing.assert_allclose(np.rad2deg(result["reference_heading_rad"]), 25)


def test_reference_rejects_camera_reordering_and_unknown_face_rule() -> None:
    trace, cameras = _observations(2)
    with pytest.raises(ValueError, match="camera axes"):
        heading_reference_columns(trace, cameras[::-1])
    with pytest.raises(ValueError, match="Unknown face evidence"):
        heading_reference_columns(trace, cameras, face_rule=cast(FaceRule, "ears"))


def test_physical_heading_uses_smpl_front_and_abstains_for_vertical_front() -> None:
    neutral_to_court = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    rotations = np.stack(
        (
            Rotation.from_euler("z", 25, degrees=True).as_matrix() @ neutral_to_court,
            np.eye(3),
            np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]]),
            neutral_to_court,
        )
    )
    angles = physical_heading_rad(rotations, np.array([True, True, True, False]))
    np.testing.assert_allclose(
        np.rad2deg(angles), [-65, np.nan, -180, np.nan], atol=1e-10
    )


def test_native_keys_join_shuffled_heading_rows_to_saved_rotations(
    tmp_path: Path,
) -> None:
    trace = {
        "player_ids": np.array([83, 17]),
        "frame": np.array([101, 102, 109]),
        "time_s": np.array([101, 102, 109]) / 59.94,
        "body_segment_id": np.array([[4, 4, -1], [0, 3, 3]]),
    }
    neutral_to_court = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    rotation = Rotation.from_euler(
        "z", np.array([13, 24, 38, 46, 50, 68])[:, None], degrees=True
    ).as_matrix()
    supported = trace["body_segment_id"] >= 0
    trace["final_root_body_to_court"] = np.where(
        supported[..., None, None],
        (rotation @ neutral_to_court).reshape(2, 3, 3, 3),
        np.nan,
    )
    trace["reference_heading_rad"] = np.deg2rad([[-77, -66, -52], [-44, -40, -22]])
    path = tmp_path / "stages.npz"
    np.savez(path, **trace)
    with np.load(path, allow_pickle=False) as archive:
        keys = player_frame_keys(archive)
        row = keys[1, 1]
        assert row.item() == (102, pytest.approx(102 / 59.94), 17, 3)
        permutation = [4, 2, 5, 0, 1, 3]
        angles = archive["reference_heading_rad"].ravel()[permutation]
        reversed_keys = keys.ravel()[permutation]
        match = np.searchsorted(reversed_keys, keys, sorter=np.argsort(reversed_keys))
        joined = angles[np.argsort(reversed_keys)[match]]
        final = physical_heading_rad(archive["final_root_body_to_court"], supported)
        np.testing.assert_allclose(joined[supported], final[supported])
        assert joined[0, 2] == pytest.approx(np.deg2rad(-52))
        assert np.isnan(final[0, 2])
