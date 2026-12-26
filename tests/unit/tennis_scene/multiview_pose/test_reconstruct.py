from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.optimize import least_squares

from src.tennis_scene.multiview_pose import assignment
from src.tennis_scene.multiview_pose.assignment import assign
from src.tennis_scene.multiview_pose.inputs import PoseInputs
from src.tennis_scene.multiview_pose.reconstruct import reconstruct
from src.tennis_scene.multiview_pose.schema import RowRejection
from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionOutput,
)
from src.tennis_scene.pipeline.components.people.person_features import (
    PersonPoseFeaturesOutput,
)
from src.tennis_scene.pipeline.contracts import ClipSource, SourceVideo
from src.utils.geometry.triangulation import PointRejection
from tests.support.tennis_scene.pipeline.auto_pipeline import _camera


def person() -> NDArray[np.float64]:
    joints: NDArray[np.float64] = np.array(
        [
            [0.0, 0.0, 1.68],
            [-0.03, 0.0, 1.70],
            [0.03, 0.0, 1.70],
            [-0.09, 0.02, 1.69],
            [0.09, 0.02, 1.69],
            [-0.19, 0.0, 1.49],
            [0.19, 0.0, 1.49],
            [-0.39, -0.06, 1.30],
            [0.36, 0.06, 1.31],
            [-0.54, -0.14, 1.17],
            [0.52, 0.09, 1.22],
            [-0.14, 0.0, 1.02],
            [0.14, 0.0, 1.02],
            [-0.17, 0.06, 0.58],
            [0.15, -0.08, 0.54],
            [-0.18, 0.10, 0.12],
            [0.18, -0.13, 0.10],
        ]
    )
    return joints


def cameras():
    return tuple(
        _camera(f"cam{i}", center)
        for i, center in enumerate(
            ([-8.0, -16.0, 9.0], [8.0, -16.0, 9.0], [5.0, 16.0, 9.0])
        )
    )


def observed_inputs(cameras, frames_by_view) -> PoseInputs:
    detections, poses, videos = [], [], []
    for camera, frames in zip(cameras, frames_by_view, strict=True):
        xyz = np.concatenate(frames, axis=0)
        uv, front = camera.project(xyz)
        assert front.all()
        assert np.all((uv >= 0) & (uv < [1280, 720]))
        boxes = np.concatenate((uv.min(axis=1) - 4, uv.max(axis=1) + 4), axis=1).astype(
            np.float32
        )
        offsets = np.cumsum([0, *map(len, frames)], dtype=np.int64)
        rows: NDArray[np.int64] = np.arange(len(uv), dtype=np.int64)
        scores: NDArray[np.float32] = np.full(len(uv), 0.9, np.float32)
        keypoints = np.concatenate(
            (uv, np.full(uv.shape[:-1] + (1,), 0.92)), axis=-1
        ).astype(np.float32)
        videos.append(
            SourceVideo(
                camera.camera_id,
                Path(f"{camera.camera_id}.mp4"),
                "a" * 64,
                len(frames),
                30.0,
                1280,
                720,
            )
        )
        detections.append(
            PersonDetectionOutput(camera.camera_id, offsets, boxes, scores, rows)
        )
        poses.append(
            PersonPoseFeaturesOutput(
                camera.camera_id, offsets, rows, keypoints, "b" * 64, "c" * 64
            )
        )
    return PoseInputs(
        ClipSource("video_000/clip_000", tuple(videos)),
        cameras,
        tuple(detections),
        tuple(poses),
    )


def test_sparse_native_timeline_reconstructs_all_people_with_stable_source_rows():
    first, second = person() + [0.0, -3.0, 0.0], person() + [6.0, 0.7, 0.0]
    group = np.stack((first, second))
    empty = np.zeros((0, 17, 3))
    inputs = observed_inputs(cameras(), [[group, empty, group[:1]]] * 3)
    result = reconstruct(inputs)
    np.testing.assert_array_equal(result.frame_offsets, [0, 2, 2, 3])
    np.testing.assert_array_equal(result.source_rows, [[0, 0, 0], [1, 1, 1], [2, 2, 2]])
    np.testing.assert_allclose(
        result.positions_m, np.stack((first, second, first)), atol=1e-5
    )
    assert result.joint_valid.all() and result.inlier_mask.all()
    assert result.reprojection_px.max() < 1e-4
    for row_codes in result.row_rejection_codes:
        np.testing.assert_array_equal(row_codes, [RowRejection.ASSIGNED] * 3)

    duplicate = result.source_rows.copy()
    duplicate[1, 0] = duplicate[0, 0]
    with pytest.raises(ValueError, match="source row is reused"):
        replace(result, source_rows=duplicate)
    wrong_frame = result.source_rows.copy()
    wrong_frame[-1, 1] = 0
    with pytest.raises(ValueError, match="belongs to another frame"):
        replace(result, source_rows=wrong_frame)


@pytest.mark.parametrize("mixed_joints", [(9,), (7, 9)])
def test_localized_mix_keeps_the_person_rows_and_masks_the_affected_joints(
    mixed_joints,
):
    first, second = person() + [-1.2, -3.0, 0.0], person() + [2.3, 3.2, 0.0]
    people = np.stack((first, second))
    mixed = people.copy()
    mixed[0, list(mixed_joints)] = second[list(mixed_joints)]
    result = reconstruct(observed_inputs(cameras(), [[people], [mixed], [people]]))
    matches = {tuple(rows): i for i, rows in enumerate(result.source_rows)}
    assert set(matches) == {(0, 0, 0), (1, 1, 1)}
    index = matches[0, 0, 0]
    expected: NDArray[np.bool_] = np.ones(17, bool)
    expected[list(mixed_joints)] = False
    np.testing.assert_array_equal(result.joint_valid[index], expected)
    np.testing.assert_allclose(
        result.positions_m[index, expected], first[expected], atol=1e-5
    )
    np.testing.assert_array_equal(result.positions_m[index, ~expected], 0)
    assert not result.inlier_mask[index, :, ~expected].any()
    assert not result.reprojection_valid[index, :, ~expected].any()
    np.testing.assert_array_equal(
        result.joint_rejection_codes[index, ~expected], PointRejection.REPROJECTION
    )


def test_agreeing_wrong_arm_is_rejected_by_bone_length_even_with_low_pixel_error():
    first = person() + [-1.2, -3.0, 0.0]
    second = person() + [2.3, -3.0, 0.0]
    mix = first.copy()
    mix[[7, 9]] = second[[7, 9]]
    result = reconstruct(observed_inputs(cameras(), [[mix[None]]] * 3))
    np.testing.assert_array_equal(result.frame_offsets, [0, 0])
    for code in result.row_rejection_codes:
        np.testing.assert_array_equal(code, [RowRejection.MIXED_POSE])


def test_excessive_torso_bones_mask_the_shared_endpoint_and_preserve_other_anchors():
    same_side = (
        _camera("cam0", [-0.75, -32.0, 6.0]),
        _camera("cam1", [0.75, -32.0, 6.0]),
    )
    actual = person()
    uncertain = actual.copy()
    uncertain[12, 1] += 2.5  # Right hip moves along the nearly parallel viewing rays.
    result = reconstruct(observed_inputs(same_side, [[uncertain[None]]] * 2))
    np.testing.assert_array_equal(result.source_rows, [[0, 0]])
    assert not result.joint_valid[0, 12]
    assert result.joint_rejection_codes[0, 12] == PointRejection.OUTSIDE_BOUNDS
    # Both shoulder joints and the left hip remain measured from both cameras.
    anchors = [5, 6, 11]
    assert result.inlier_mask[0, :, anchors].all()
    np.testing.assert_allclose(
        result.positions_m[0, anchors], actual[anchors], atol=1e-4
    )


def test_joint_dropout_keeps_other_joints_and_marks_the_missing_joint():
    xyz = person()[None] + [0.0, -3.0, 0.0]
    inputs = observed_inputs(cameras(), [[xyz]] * 3)
    weak = []
    for pose in inputs.poses[:2]:
        keypoints = pose.keypoints.copy()
        keypoints[0, 9, 2] = 0.0
        weak.append(replace(pose, keypoints=keypoints))
    result = reconstruct(replace(inputs, poses=(*weak, inputs.poses[2])))
    np.testing.assert_array_equal(result.source_rows, [[0, 0, 0]])
    assert result.joint_valid.sum() == 16 and not result.joint_valid[0, 9]
    assert result.joint_rejection_codes[0, 9] == PointRejection.INSUFFICIENT_VIEWS
    np.testing.assert_array_equal(result.positions_m[0, 9], np.zeros(3))
    assert not result.reprojection_valid[0, :, 9].any()


@pytest.mark.parametrize("zoom", [1.0, 0.5])
def test_joint_position_minimizes_pixel_error_between_different_cameras(zoom):
    # The player stands 13 m from two cameras and 27 m from the third, so one
    # pixel of the far camera covers twice the distance in metres, and four times
    # when that camera also has half the focal length.
    *near, far = cameras()
    intrinsic = far.intrinsic.copy()
    intrinsic[[0, 1], [0, 1]] *= zoom
    rig = (*near, replace(far, intrinsic=intrinsic))
    xyz = person()[None] + [0.5, -9.0, 0.0]
    inputs = observed_inputs(rig, [[xyz]] * 3)
    rng = np.random.default_rng(0)
    poses = []
    for pose in inputs.poses:
        keypoints = pose.keypoints.copy()
        keypoints[..., :2] += rng.normal(0.0, 3.0, keypoints[..., :2].shape)
        poses.append(replace(pose, keypoints=keypoints))
    result = reconstruct(replace(inputs, poses=tuple(poses)))
    assert result.joint_valid.all() and result.inlier_mask.all()

    matrices = [camera.matrix for camera in rig]

    def pixel_error(point: NDArray[np.float64], joint: int) -> NDArray[np.float64]:
        projected = [matrix @ [*point, 1.0] for matrix in matrices]
        return np.concatenate(
            [
                image[:2] / image[2] - pose.keypoints[0, joint, :2]
                for image, pose in zip(projected, poses, strict=True)
            ]
        )

    expected = [
        least_squares(pixel_error, xyz[0, joint], args=(joint,)).x
        for joint in range(17)
    ]
    # Weights without the range or without the focal length miss it by several cm.
    np.testing.assert_allclose(result.positions_m[0], expected, atol=0.01)


def test_single_view_and_parallel_rays_have_distinct_diagnostics():
    camera = cameras()[0]
    parallel = replace(camera, camera_id="cam1")
    xyz = person()[None] + [0.0, -3.0, 0.0]
    empty = np.zeros((0, 17, 3))
    result = reconstruct(
        observed_inputs((camera, parallel), [[xyz, xyz], [empty, xyz]])
    )
    np.testing.assert_array_equal(result.frame_offsets, [0, 0, 0])
    np.testing.assert_array_equal(
        result.row_rejection_codes[0],
        [RowRejection.INSUFFICIENT_VIEWS, RowRejection.DEGENERATE_RAYS],
    )
    np.testing.assert_array_equal(
        result.row_rejection_codes[1], [RowRejection.DEGENERATE_RAYS]
    )


def test_milp_finds_global_group_optimum_and_records_close_competition():
    groups = np.array(
        [[0, 0, -1], [0, 1, -1], [1, 0, -1], [2, -1, 0], [2, -1, 1], [-1, 2, 2]],
        np.int64,
    )
    scores = np.array([1.0, 0.7, 0.7, 1.0, 0.98, 0.9])
    selected = assign(groups, scores, 0.05)
    np.testing.assert_array_equal(selected.selected, [1, 2, 3, 5])
    np.testing.assert_array_equal(selected.competing, [True, True, True, False])
    np.testing.assert_array_equal(selected.ambiguous, [False, False, True, False])
    np.testing.assert_allclose(
        selected.relative_gap, [(1.4 - 1) / 1.4, (1.4 - 1) / 1.4, 0.02, 0.0]
    )


@pytest.mark.parametrize("better", [5e-7, 2e-6])
def test_the_better_assignment_wins_inside_the_gap_of_the_solver(
    monkeypatch: pytest.MonkeyPatch, better: float
) -> None:
    """The solver may first return an assignment that is worse by up to 1e-6."""
    groups: NDArray[np.int64] = np.array([[0, 0], [0, 1]], np.int64)
    scores = np.array([1.0, 1.0 + better])
    answers = iter(([True, False], [False, True]))
    monkeypatch.setattr(
        assignment, "_optimize", lambda *_: np.array(next(answers), bool)
    )
    if better > 1e-6:
        with pytest.raises(RuntimeError, match="objectives disagree"):
            assign(groups, scores, 0.05)
        return
    result = assign(groups, scores, 0.05)
    assert result.selected.tolist() == [1]
    assert result.relative_gap == pytest.approx([better], rel=1e-3)
    assert result.ambiguous.tolist() == [True]
