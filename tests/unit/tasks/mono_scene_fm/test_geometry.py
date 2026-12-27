"""Hand-computable court-plane controls for E009."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from src.tasks.mono_scene_fm.evaluation.geometry import (
    estimate,
    evaluate,
    on_ball_ray,
    read_run,
    train_offset,
)
from src.tasks.mono_scene_fm.skeleton.store import Skeleton
from src.tasks.mono_scene_fm.training.data import Dataset, Example


def sample() -> Example:
    # A camera looking down from 10 m. One pixel on the floor is one metre.
    k, r, t = (
        np.diag([10.0, 10.0, 1.0]),
        np.diag([1.0, -1.0, -1.0]),
        np.array([0.0, 0.0, 10.0]),
    )
    joints = torch.zeros(5, 4, 17, 4)
    joints[:, :, 15:, 3] = 1
    joints[:, :, 15:, 0] = torch.tensor([0.0, 10.0, 20.0, 30.0])[:, None]
    pose = Skeleton(
        joints, torch.tensor(np.column_stack((k, r, t)), dtype=torch.float32)
    )
    xyz = np.zeros((5, 4, 3))
    xyz[:, :, 0] = [0, 10, 20, 30]
    xyz[:, :, 2] = 1
    return Example(
        dict(clip="clip_000", camera="cam0", split="train"),
        dict(K=k, R=r, t=t, frame=np.arange(5)),
        dict(
            player_position=xyz,
            player_smpl_valid=np.ones((5, 4), bool),
            player_kp_3d=np.zeros((5, 4, 17, 3)),
            player_kp_3d_vis=np.ones((5, 4, 17), bool),
        ),
        (),
        pose,
    )


def test_ray_is_closest_in_world_coordinates_with_misses_and_negative_depth() -> None:
    from src.tasks.mono_scene_fm.evaluation.metrics import ball_axes

    camera = sample().camera()
    points = np.array([[10, 0, 1, 1], [0, 0, 0, 0], [0, 0, 1, 1]])
    pred = np.array([[2, 1, 2], [2, 1, 2], [1, 2, 12]])
    # Origin (0,0,10), direction (1,0,-1). Orthogonal projection is (5,0,5).
    corrected = on_ball_ray(camera, points, pred)
    np.testing.assert_allclose(corrected, [[5, 0, 5], [2, 1, 2], [0, 0, 10]])
    assert ball_axes(
        camera, corrected, pred, np.array([True, False, False])
    ) == pytest.approx({"ball_height_m": 3.0, "ball_depth_m": 3.0})
    side = replace(
        camera, rotation=np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    )
    assert ball_axes(side, corrected, pred, np.array([False, False, True])) == {
        "ball_height_m": 2.0,
        "ball_depth_m": 1.0,
    }


def test_train_only_and_visible_ankles() -> None:
    e = sample()
    t = e.teacher
    t["player_smpl_valid"][:] = False
    t["player_smpl_valid"][:3, 0] = True
    t["player_position"][:3, 0] = [[1, 3, 1], [3, 7, 3], [20, 20, 2]]
    t["player_kp_3d"][0, 0, 15:, :2] = [[1, 2], [3, 0]]
    t["player_kp_3d"][1, 0, 15:, :2] = [[0, 1], [100, 100]]
    t["player_kp_3d_vis"][1, 0, 16] = False
    t["player_kp_3d_vis"][2, 0, 15:] = False
    np.testing.assert_allclose(train_offset([e]), [1, 4, 2])
    with pytest.raises(ValueError, match="train"):
        train_offset([replace(e, row={"split": "val"})])


def test_plane_interpolation_and_both_boundaries() -> None:
    pose = sample().pose
    assert pose is not None
    a = pose.joints[:, 0, 15:]
    a[:, :, 3] = 0
    a[1, :, :2] = torch.tensor([[1, 4], [3, 2]])
    a[1, :, 3] = 1
    a[3, 1] = torch.tensor([6, 1, 1, 1])
    p, seen = estimate(pose, np.array([1.0, 2.0, 0.9]))
    np.testing.assert_array_equal(seen[:, 0], [False, True, False, True, False])
    np.testing.assert_allclose(p[:, 0, 0], [3, 3, 5, 7, 7])
    np.testing.assert_allclose(p[:, 0, 1], [-1, -1, 0, 1, 1])
    np.testing.assert_allclose(p[:, :, 2], 0.9)
    a[:, :, 3] = 0
    with pytest.raises(ValueError, match="ankle"):
        estimate(pose, np.zeros(3))


def test_common_masks_follow_correspondence_and_bootstrap_sign() -> None:
    e = sample()
    assert e.pose is not None
    e.pose.joints[:, [0, 1]] = e.pose.joints[:, [1, 0]]
    e.pose.joints[1:4, 1, 15:, 3] = 0  # teacher slot 0 after matching
    val = [
        replace(e, row=dict(clip=f"clip_{i:03}", camera="cam0", split="val"))
        for i in range(11)
    ]
    e.teacher["player_kp_3d"][0, 1, 15:, 2] = 0.25
    k = e.teacher["player_position"].copy()
    k[2, 0, 0] = 3
    k[:, 2:, 0] += 2
    e.teacher["player_smpl_valid"][0, 2] = False
    result = evaluate(
        val, np.array([0.0, 0.0, 1.0]), {"e009k": {x.name: k for x in val}}
    )
    groups = result["groups"]
    assert groups["near/observed"]["e009k"]["mean"]["pelvis_m"] == 0
    near = groups["near/interpolated"]
    assert near["e009k"]["mean"]["pelvis_m"] == 1
    assert near["e009k"]["mean"]["pelvis_accel_mm"] == 6000
    assert near["geometry"]["minus_k"]["pelvis_m"]["ci95"] == [-1, -1]
    assert groups["far/all"]["geometry"]["minus_k"]["pelvis_m"]["mean"] == -2
    assert groups["far/interpolated"]["geometry"]["minus_k"]["pelvis_m"]["ci95"] is None
    assert result["counts"]["both_above_20cm"] == 11
    assert result["counts"]["valid"] == 19 * 11
    assert result["counts"]["interpolated"] == 3 * 11


def test_read_matched_seed_zero_and_reject_stale_predictions(tmp_path: Path) -> None:
    e = replace(sample(), row=dict(clip="clip_000", camera="cam0", split="val"))
    identity = dict(
        inputs_sha256="inputs", teacher_sha256="teacher", skeleton_sha256="pose"
    )
    data = Dataset([], [e], identity)
    summary = dict(
        experiment="e009k",
        result=dict(development_only=True),
        generation_weights="ema",
        dataset=identity,
    )
    report = dict(examples=[dict(**e.row, metrics=dict(pelvis_m=0.0))])
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    (tmp_path / "seed0.json").write_text(json.dumps(report))
    (tmp_path / "predictions").mkdir()
    path = tmp_path / "predictions" / f"{e.name}.npz"
    xyz = e.teacher["player_position"]
    np.savez(path, player_position=xyz[:, [0, 1, 3, 2]])
    np.testing.assert_array_equal(read_run(data, "e009k", tmp_path)[e.name], xyz)
    np.savez(path, player_position=xyz + 0.01)
    with pytest.raises(ValueError, match="seed 0"):
        read_run(data, "e009k", tmp_path)
    with pytest.raises(ValueError, match="Incompatible"):
        read_run(
            replace(data, identity={**identity, "skeleton_sha256": "other"}),
            "e009k",
            tmp_path,
        )


def test_ball_control_uses_all_valid_frames_and_all_predeclared_pairs(
    tmp_path: Path,
) -> None:
    from src.tasks.mono_scene_fm.evaluation.ball import PAIRS, compare

    # The valid second frame has no detection. The last three are outside play.
    e = sample()
    meas = torch.tensor(
        [[0.0, 0.0, 1.0, 1.0], [0.0] * 4, *([[0.0, 0.0, 1.0, 1.0]] * 3)]
    )
    val = [
        replace(
            e,
            row=dict(clip=f"clip_{j:03d}", camera=f"cam{cam}", split="val"),
            ball_2d=meas,
            teacher=dict(
                ball_weight=np.array([1, 1, 0, 0, 0]), ball_3d=np.zeros((5, 3))
            ),
        )
        for j in range(11)
        for cam in range(4)
    ]
    identity = dict(
        inputs_sha256="a", teacher_sha256="b", skeleton_sha256="c", ball_sha256="d"
    )
    data = Dataset([], val, identity)
    roots = []
    for name in sorted({name for pair in PAIRS for name in pair}):
        root = tmp_path / name
        (root / "predictions").mkdir(parents=True)
        summary = dict(
            experiment=name,
            result=dict(development_only=True),
            generation_weights="ema",
            dataset=identity,
        )
        (root / "summary.json").write_text(json.dumps(summary))
        rows = []
        for view in val:
            rows.append(dict(**view.row, metrics=dict(ball_m=1.0)))
            np.savez(
                root / "predictions" / f"{view.name}.npz",
                ball_3d=np.array([[1, 0, 0]] * 2 + [[100, 0, 0]] * 3),
            )
        (root / "seed0.json").write_text(json.dumps(dict(examples=rows)))
        if name != "e009k":
            roots.append(root)
    out = compare(data, tmp_path / "e009k", roots)
    assert out["reports"]["ray"]["mean"]["ball_m"] == 0.5
    assert out["comparisons"]["ray minus e009k"]["ball_m"]["ci95"] == [-0.5, -0.5]
    assert len(out["comparisons"]) == 6
    with pytest.raises(ValueError, match="all six"):
        compare(data, tmp_path / "e009k", roots[:-1])
    with pytest.raises(ValueError, match="Incompatible"):
        read_run(
            replace(data, identity={**identity, "ball_sha256": "other"}),
            "e012a-fm",
            tmp_path / "e012a-fm",
            ball=True,
        )
