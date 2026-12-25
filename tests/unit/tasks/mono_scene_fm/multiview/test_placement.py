"""Bodies on cam0's clock, and the numbers that expose a bad clip."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from src.tasks.mono_scene_fm.multiview import placement
from src.tasks.mono_scene_fm.multiview.placement import (
    body_checks,
    located,
    on_reference_clock,
    recorded,
    root_positions,
    same_request,
    turned,
)
from src.tasks.mono_scene_fm.multiview.source import FPS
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


def test_bodies_stay_usable_only_for_the_same_pictures_and_2d_joints() -> None:
    old = {
        "body_camera": np.array([0, 2], np.int8),
        "view/0/0/frames": np.arange(4),
        "view/0/0/keypoints": np.ones((4, 17, 3), np.float32),
        "joints": np.zeros(3),
    }
    same_request("clip", old | dict(joints=np.ones(3)), old)
    changes: tuple[dict[str, np.ndarray], ...] = (
        {"body_camera": np.array([1, 2], np.int8)},
        {"view/0/0/keypoints": np.zeros((4, 17, 3), np.float32)},
        {"view/0/1/frames": np.arange(2)},
    )
    for change in changes:
        with pytest.raises(ValueError, match="other observations"):
            same_request("clip", old | change, old)


def test_the_root_follows_the_hips_where_there_is_no_body() -> None:
    frames = 11
    hip: np.ndarray = np.zeros((frames, 3), np.float32)
    hip[:, 0] = 0.1 * np.arange(frames)
    valid = np.isin(np.arange(frames), [2, 8])
    position: np.ndarray = np.full((frames, 3), 77, np.float32)  # never read elsewhere
    position[2] = hip[2] + [0, 0, 0.10]
    position[8] = hip[8] + [0.06, 0, 0.04]
    # Never three in a row, which leaves nothing to smooth.
    seen = np.isin(np.arange(frames), [0, 2, 3, 5, 6, 8, 10])
    root, found = root_positions(position, valid, hip, seen)
    assert np.array_equal(found, seen)
    offset = (root - hip)[[0, 2, 3, 5, 6, 8, 10]]
    # Linear between the bodies, and constant outside.
    share = np.array([0, 0, 1, 3, 4, 6, 6]) / 6
    assert offset[:, 0] == pytest.approx(0.06 * share, abs=1e-6)
    assert offset[:, 2] == pytest.approx(0.10 - 0.06 * share, abs=1e-6)
    assert not root[~seen].any()
    # Without any body there is no offset, and no position.
    nothing, found = root_positions(position, valid & False, hip, seen)
    assert not found.any()


def test_noise_between_two_bodies_is_smoothed_and_a_run_is_not() -> None:
    frames, time = 32, np.arange(32) / FPS
    run: np.ndarray = np.zeros((frames, 3), np.float32)
    run[:, 0] = 6 * time - 0.5 * 8 * time**2  # 6 m/s, braking at 8 m/s2
    run[:, 2] = 1
    valid = np.isin(np.arange(frames), [*range(6), *range(18, 24)])
    seen: np.ndarray = np.ones(frames, bool)
    noise: np.ndarray = np.zeros((frames, 3), np.float32)
    noise[6:18, 1] = 0.05 * np.tile([1, -1], 6)
    root, found = root_positions(run, valid, run + noise, seen)
    assert found.all()
    assert np.array_equal(root[valid], run[valid])
    assert np.abs(root - run)[6:18].max() < 0.005
    # The run itself stays. After the last body only one side holds the path.
    root, _ = root_positions(run, valid, run, seen)
    assert np.abs(root - run)[:24].max() < 0.005
    assert np.abs(root - run)[24:].max() < placement.HIP_NOISE_M
    # Nothing passes over a missing time: what follows it cannot matter before.
    seen[12] = False
    moved = noise.copy()
    moved[13:18, 1] += 0.1
    before = root_positions(run, valid, run + noise, seen)[0]
    after = root_positions(run, valid, run + moved, seen)[0]
    assert np.array_equal(before[:12], after[:12])
    assert abs(before - after)[13, 1] > 0.02
    assert not before[12].any()


def test_a_jump_ends_the_position_and_never_the_body() -> None:
    frames = 8
    hip: np.ndarray = np.zeros((frames, 3), np.float32)
    hip[3, 0] = 13 / FPS  # 13 m/s, there and back
    hip[6, 0] = 11 / FPS
    valid = np.isin(np.arange(frames), [0, 1, 2, 7])
    position = np.where(valid[:, None], hip, 0).astype(np.float32)
    root, found = root_positions(position, valid, hip, np.ones(frames, bool))
    assert found.tolist() == [True, True, True, False, False, True, True, True]
    assert np.array_equal(root[valid], position[valid])


def test_the_body_and_the_joints_are_compared_by_their_heading() -> None:
    def torso(degrees: float) -> np.ndarray:
        joints = np.zeros((17, 3))
        side = np.array([np.cos(np.radians(degrees)), np.sin(np.radians(degrees)), 0])
        joints[[5, 11]], joints[[6, 12]] = 0.2 * side, -0.2 * side
        joints[[5, 6], 2] = 0.5
        return joints

    target = np.stack([torso(a) for a in (30, -170, 0, 0)])
    target[2, 12] = np.nan
    trace = SimpleNamespace(
        joints_local=np.stack([torso(0), torso(170), torso(0), np.zeros((17, 3))]),
        target_joints=target,
    )
    found = turned(cast(Any, trace))
    assert found == pytest.approx([30, 20, 180, 180])


def fitted(view: placement.Located, shift: float) -> tuple[Any, list[Any]]:
    """Every time with joints gets a body, and a value that names the pass."""
    valid = view.skeleton.valid.any(-1)
    shape = valid.shape
    ones: np.ndarray = np.ones((*shape, 3), np.float32)
    result = SimpleNamespace(
        position=ones * shift,
        yaw=ones[..., 0] * shift,
        global_orient=ones * shift,
        body_pose=np.repeat(ones, 21, -1) * shift,
        betas=np.zeros((2, 10), np.float32),
        smpl_valid=valid,
        mesh_reprojection_px=ones[..., 0] * shift,
    )
    traces = [SimpleNamespace(frames=np.arange(shape[1]), scale=shift) for _ in valid]
    return result, traces


def test_gained_times_are_added_without_moving_any_other_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frames = 8
    shape = (2, frames)
    passes: list[np.ndarray] = []

    def reconstruct(
        grouped: Any, raw: Any, skeleton: Any, *_: Any, **settings: Any
    ) -> Any:
        passes.append(skeleton.valid.any(-1))
        result, traces = fitted(
            cast(Any, SimpleNamespace(skeleton=skeleton)), len(passes) / 100
        )
        for player, trace in enumerate(traces):
            settings["trace_sink"](player, trace)
        return result

    def heading(trace: Any) -> np.ndarray:
        # The body model disagrees at frame 5 of both players.
        degrees: np.ndarray = np.where(np.arange(frames) == 5, 46.0, 44.0)
        return degrees

    monkeypatch.setattr(placement, "reconstruct_player_bodies", reconstruct)
    monkeypatch.setattr(placement, "recovered", lambda *_: {})
    monkeypatch.setattr(placement, "turned", heading)
    monkeypatch.setattr(placement, "check_player", lambda *_: {})
    undecided: np.ndarray = np.zeros(shape, bool)
    undecided[1, 7] = True
    side_on: np.ndarray = np.full(shape, -1, np.int8)
    side_on[1, 4:6] = 1
    gained = side_on >= 0
    joint_valid = np.repeat(~undecided[..., None], 17, 2)
    middle: np.ndarray = np.ones(shape, bool)
    uv: np.ndarray = np.zeros((3, frames, 2, 17, 2), np.float32)
    uv[..., 1] = np.linspace(0, 100, 17)  # a player 100 px tall
    data = dict(
        uv=uv,
        confidence=np.full((3, frames, 2, 17), 0.9, np.float32),
        observed=np.ones((3, frames, 2), bool),
        boxes=np.full((3, frames, 2, 3), 50, np.float32),
        joints=np.ones((*shape, 17, 3), np.float32),
        joint_valid=joint_valid,
        joint_reasons=np.zeros((*shape, 17), np.uint8),
        inliers=np.ones((2, 3, frames, 17), bool),
        reprojection_px=np.ones((2, 3, frames, 17), np.float32),
        body_camera=np.zeros(2, np.int8),
        undecided=undecided,
        side_on=side_on,
        gained=gained,
        hip=np.zeros((*shape, 3), np.float32),
        middle_valid=middle,
    )
    found, row = placement.place(
        data,
        {},
        np.zeros((3, frames)),
        (),
        cast(placement.BodyGeometryModel, None),
    )
    # The first pass never sees the gained times.
    assert np.flatnonzero(~passes[0][1]).tolist() == [4, 5, 7]
    assert np.flatnonzero(~passes[1][1]).tolist() == [7]
    assert found["valid"][0].all()
    assert np.flatnonzero(~found["valid"][1]).tolist() == [5, 7]
    pass_of = (found["yaw"] * 100).round().astype(int)
    assert (pass_of[0] == 1).all()
    assert pass_of[1, found["valid"][1]].tolist() == [1, 1, 1, 1, 2, 1]
    assert found["scale"].tolist() == pytest.approx([0.01, 0.01])
    assert np.argwhere(found["gained"]).tolist() == [[1, 4]]
    # Refused by the body model: the position stays, the joints go.
    assert found["position_valid"].all()
    assert not found["joint_valid"][1, [5, 7]].any()
    assert found["joint_valid"][1, 4].all()
    second = row["players"][1]
    assert (second["gained"], second["refused"], second["position_only"]) == (1, 1, 2)


def test_a_joint_that_lies_off_one_view_is_dropped_alone() -> None:
    frames, height = 6, 100.0
    seen: np.ndarray = np.ones((3, frames, 2), bool)
    seen[2, 4, 1] = False
    upright = np.linspace(0, height, 17, dtype=np.float32)
    uv: np.ndarray = np.zeros((3, frames, 2, 17, 2), np.float32)
    uv[..., 1] = upright
    uv[0, :, 1, :, 1] = 4 * upright  # the far player is four times as tall there
    confidence: np.ndarray = np.full((3, frames, 2, 17), 0.9, np.float32)
    error: np.ndarray = np.ones((2, 3, frames, 17), np.float32)
    used: np.ndarray = np.ones((2, 3, frames, 17), bool)
    # Near player. View 2 was not used for its ankle, and says that it is elsewhere.
    error[0, 2, 1, 15], used[0, 2, 1, 15] = 11, False
    error[0, 1, 2, 9] = 11  # used, and still off
    confidence[1, 2, 0, 9] = 0.2  # unsure, but the triangulation did read it
    error[0, 1, 3, 9], confidence[1, 3, 0, 9] = 90, 0.1  # below what it reads
    error[0, 1, 5, 9] = 9.9
    error[1, 0, 1, 5] = 39  # 11 px would be too much in the other views
    joint_valid: np.ndarray = np.ones((2, frames, 17), bool)
    joint_valid[0, 0, 3], error[0, 0, 0, 3] = False, 50  # no 3D joint to drop
    view = located(
        dict(
            uv=uv,
            confidence=np.where(seen[..., None], confidence, 0).astype(np.float32),
            observed=seen,
            boxes=np.full((3, frames, 2, 3), 50, np.float32),
            joints=np.ones((2, frames, 17, 3), np.float32),
            joint_valid=joint_valid,
            joint_reasons=np.zeros((2, frames, 17), np.uint8),
            inliers=used,
            reprojection_px=error,
            body_camera=np.zeros(2, np.int8),
        )
    )
    assert np.argwhere(view.dropped).tolist() == [[0, 1, 15], [0, 2, 9]]
    lost = joint_valid & ~view.skeleton.valid
    assert np.argwhere(lost).tolist() == [[0, 1, 15], [0, 2, 9]]
    assert not view.skeleton.inliers[0, :, 1, 15].any()
    assert view.skeleton.inliers[0, :, 1, 16].all()
    assert view.grouped.visibility[0, 2, 1, 15]  # the 2D joint itself was right
