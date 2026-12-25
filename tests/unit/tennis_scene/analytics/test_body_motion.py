"""Body motion v1: the stored rotations pose the renderer's body, and the block layout is fixed."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from src.tennis_scene.analytics.body_motion import (
    BodyMotion,
    RestSkeleton,
    clip_body_motion,
    compress_blocks,
)
from src.tennis_scene.visualization.rendering.smpl_court import smpl_vertices_to_court

PLAYERS, FRAMES = 2, 5
TRACKS = (3, 8)
SCALES = {"3": {"scale": 1.1}, "8": {"scale": 0.95}}


def _skeleton() -> RestSkeleton:
    joints = np.zeros((22, 3))
    joints[0] = (0.0, 0.1, 0.0)
    joints[1] = (0.06, 0.0, -0.01)
    joints[4] = (0.10, -0.38, 0.0)
    directions = np.zeros((22, 3, 10))
    directions[1, 1, 0] = 0.02  # the first coefficient raises the left hip,
    directions[4, 1, 0] = -0.03  # and lowers the left knee
    parents = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19)
    return RestSkeleton(joints, directions, parents)


def _arrays() -> dict[str, Any]:
    rng = np.random.default_rng(7)
    valid: NDArray[np.bool_] = np.ones((PLAYERS, FRAMES), np.bool_)
    valid[1, 2] = False
    ball_valid = np.array([True, True, False, True, True])
    ball = rng.uniform(-12, 12, (FRAMES, 3)).astype(np.float32)
    ball[4] = (-3.4, -43.0, -1.3)
    return {
        "player_track_ids": np.array(TRACKS, np.int32),
        "player_position": rng.uniform(-14, 14, (PLAYERS, FRAMES, 3)).astype(np.float32),
        "player_yaw": rng.uniform(-3, 3, (PLAYERS, FRAMES)).astype(np.float32),
        "player_smpl_valid": valid,
        "smpl_global_orient": rng.uniform(-1.5, 1.5, (PLAYERS, FRAMES, 3)).astype(np.float32),
        "smpl_body_pose": rng.uniform(-2.5, 2.5, (PLAYERS, FRAMES, 63)).astype(np.float32),
        "smpl_betas": np.array([[1.0, *[0.0] * 9], [0.0] * 10], np.float32),
        "ball_3d": ball,
        "ball_3d_valid": ball_valid,
    }


def _extract(arrays: dict[str, Any], scales: dict[str, Any] = SCALES) -> Any:
    return clip_body_motion(arrays, {"body_placement": {"players": scales}}, _skeleton())


def test_stored_pelvis_poses_the_body_like_the_scene_renderer() -> None:
    arrays = _arrays()
    motion = _extract(arrays).motion
    # Two surface points around a root that the regressor reads from the first vertex.
    local = np.array([[0.0, 0.0, 0.0], [0.3, -0.7, 0.2], [-0.1, 0.9, 0.05]], np.float32)
    vertices = np.broadcast_to(local, (PLAYERS, FRAMES, 3, 3)).copy()
    expected = smpl_vertices_to_court(
        vertices, arrays["smpl_global_orient"], arrays["player_position"], arrays["player_yaw"],
        np.array([[1.0, 0.0, 0.0]], np.float32),
    )
    for slot in range(PLAYERS):
        for frame in np.flatnonzero(motion.valid[slot]):
            pelvis = Rotation.from_rotvec(motion.rotations[slot, frame, 0] / 4096).as_matrix()
            posed = local @ pelvis.T + motion.root[slot, frame] / 1000
            assert posed == pytest.approx(expected[slot, frame], abs=2e-3)
    joints = Rotation.from_rotvec(motion.rotations[0, 3, 1:] / 4096).as_matrix()
    assert joints == pytest.approx(
        Rotation.from_rotvec(arrays["smpl_body_pose"][0, 3].reshape(21, 3)).as_matrix(), abs=5e-4
    )


def test_masked_frames_hold_no_values_and_the_ball_keeps_far_samples() -> None:
    motion = _extract(_arrays()).motion
    assert motion.valid.tolist() == [[True] * 5, [True, True, False, True, True]]
    assert not motion.root[1, 2].any() and not motion.rotations[1, 2].any()
    assert motion.ball_valid.tolist() == [True, True, False, True, True] and not motion.ball[2].any()
    assert (motion.ball[4] / 500).tolist() == pytest.approx([-3.4, -43.0, -1.3], abs=1e-3)


def test_tracks_carry_the_scaled_bones_of_their_own_shape() -> None:
    first, second = _extract(_arrays()).tracks
    assert (first["slot"], first["track_id"], first["scale"]) == (0, 3, 1.1)
    assert (second["slot"], second["track_id"], second["scale"]) == (1, 8, 0.95)
    assert first["joint_offsets_m"][0] == [0, 0, 0]
    # Hip (0.06, 0.02, -0.01) from the pelvis (0, 0.1, 0), then the knee (0.10, -0.41, 0) from the hip, times 1.1.
    assert first["joint_offsets_m"][1] == pytest.approx([0.066, -0.088, -0.011])
    assert first["joint_offsets_m"][4] == pytest.approx([0.044, -0.473, 0.011])
    assert second["joint_offsets_m"][4] == pytest.approx([0.038, -0.361, 0.0095])


def _motion(root: list[list[int]], ball: list[list[int]]) -> BodyMotion:
    frames = len(root)
    return BodyMotion(
        np.array([root], np.int16), np.zeros((1, frames, 22, 3), np.int16), np.ones((1, frames), np.bool_),
        np.array(ball, np.int16), np.array([True, *[False] * (frames - 1)]),
    )


def test_block_layout_is_the_documented_one() -> None:
    """Each channel is a run of zigzag frame differences; all low bytes precede all high bytes."""
    block = _motion([[1, 300, -2], [-2, 300, 511]], [[-5, 0, 0], [0, 0, 0]]).block()
    channels, frames = 69, 2
    low, high, mask = block[: channels * frames], block[channels * frames : 2 * channels * frames], block[276:278]
    # x: 1, then -3; y: 300, then 0; z: -2, then 513. Zigzag doubles, and maps -n to 2n - 1.
    assert list(low[:6]) == [2, 5, 600 & 255, 0, 3, 1026 & 255]
    assert list(high[:6]) == [0, 0, 600 >> 8, 0, 0, 1026 >> 8]
    assert not any(low[6:]) and not any(high[6:]) and list(mask) == [1, 1]
    ball_low, ball_high, ball_mask = block[278:284], block[284:290], block[290:]
    assert list(ball_low) == [9, 10, 0, 0, 0, 0] and not any(ball_high) and list(ball_mask) == [1, 0]


def _same(first: BodyMotion, second: BodyMotion) -> bool:
    fields: tuple[NDArray[Any], ...] = (first.root, first.rotations, first.valid, first.ball, first.ball_valid)
    others: tuple[NDArray[Any], ...] = (second.root, second.rotations, second.valid, second.ball, second.ball_valid)
    return all(np.array_equal(a, b) for a, b in zip(fields, others, strict=True))


def test_every_int16_series_survives_the_block() -> None:
    rng = np.random.default_rng(3)
    limits = np.iinfo(np.int16)
    motion = BodyMotion(
        rng.integers(limits.min, limits.max, (3, 40, 3), np.int16, endpoint=True),
        rng.integers(limits.min, limits.max, (3, 40, 22, 3), np.int16, endpoint=True),
        rng.random((3, 40)) < 0.5, np.tile(np.array([[limits.min], [limits.max]], np.int16), (20, 3)),
        rng.random(40) < 0.5,
    )
    assert _same(BodyMotion.from_block(motion.block(), 3, 40), motion)
    window = motion.window(1, 7, 19)
    assert (window.players, window.frames) == (1, 12)
    assert np.array_equal(window.rotations[0], motion.rotations[1, 7:19])
    assert np.array_equal(window.ball, motion.ball[7:19])
    with pytest.raises(ValueError, match="outside the clip"):
        motion.window(0, 30, 41)
    with pytest.raises(ValueError, match="length"):
        BodyMotion.from_block(motion.block(), 3, 39)


def test_blocks_share_one_stream_in_order() -> None:
    from zlib import decompress

    first, second = _motion([[1, 2, 3]], [[4, 5, 6]]), _motion([[7, 8, 9]] * 2, [[1, 1, 1]] * 2)
    assert decompress(compress_blocks([first, second])) == first.block() + second.block()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda arrays: arrays["ball_3d"].__setitem__((0, 1), 70.0), "ball position"),
        (lambda arrays: arrays["player_position"].__setitem__((0, 0, 2), np.nan), "root position"),
        (lambda arrays: arrays["smpl_body_pose"].__setitem__((0, 0, 4), 9.0), "rotation"),
        (lambda arrays: arrays.update(player_track_ids=np.array([3, 3], np.int32)), "unique"),
        (lambda arrays: arrays.update(player_yaw=np.zeros((FRAMES, PLAYERS), np.float32)), "player_yaw"),
        (lambda arrays: arrays.update(player_smpl_valid=np.ones((PLAYERS, FRAMES))), "body mask"),
    ],
)
def test_arrays_outside_the_contract_are_rejected(change: Any, message: str) -> None:
    arrays = _arrays()
    change(arrays)
    with pytest.raises(ValueError, match=message):
        _extract(arrays)


def test_a_track_that_was_never_placed_has_no_body_size() -> None:
    # The scene records a null scale when no reliable size was found, and then places the body on no frame.
    arrays, scales = _arrays(), {**SCALES, "8": {"scale": None}}
    arrays["player_smpl_valid"][1] = False
    first, second = _extract(arrays, scales).tracks
    assert first["scale"] == 1.1
    assert second == {"slot": 1, "track_id": 8, "scale": None, "joint_offsets_m": None}


@pytest.mark.parametrize("scale", [None, 0, float("nan"), True])
def test_a_placed_track_requires_a_recorded_scale(scale: Any) -> None:
    with pytest.raises(KeyError, match="8"):
        _extract(_arrays(), {"3": {"scale": 1.0}})
    with pytest.raises(ValueError, match="positive body scale"):
        _extract(_arrays(), {**SCALES, "8": {"scale": scale}})
