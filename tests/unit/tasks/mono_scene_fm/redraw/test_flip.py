"""A mirrored example is seen by its mirrored camera at column 767 - u."""

from typing import Any

import numpy as np
import pytest
import torch

from src.tasks.mono_scene_fm.redraw.flip import (
    MirroredInputs,
    flip_frames,
    flip_labels,
    flip_table,
)

F = 3
TABLE = dict(
    K=np.array([[640.0, 0, 401.25], [0, 610.0, 230.5], [0, 0, 1]]),
    R=np.array([[0.96, 0.28, 0], [0.0, 0.0, -1], [-0.28, 0.96, 0]]),
    t=np.array([1.5, 2.0, 19.0]),
    pts=np.arange(F),
)


def labels() -> dict[str, Any]:
    rng = np.random.default_rng(3)
    six = np.tile(np.array([1, 0, 0, 0, 1, 0], np.float32), (F, 4, 22, 1))
    # The left hip of slot 0 turns by 30 degrees about z, its left knee about x.
    c, s = np.float32(np.cos(np.pi / 6)), np.float32(0.5)
    six[:, 0, 1] = [c, -s, 0, s, c, 0]
    six[:, 0, 4] = [1, 0, 0, 0, c, -s]
    return dict(
        ball_3d=rng.normal(size=(F, 3)).astype(np.float32),
        ball_weight=np.ones(F, np.float32),
        player_position=rng.normal(size=(F, 4, 3)).astype(np.float32),
        root_6d=six[:, :, 0],
        body_6d=six[:, :, 1:],
        player_weight=np.arange(4 * F, dtype=np.float32).reshape(F, 4),
        player_kp_3d=rng.normal(size=(F, 4, 17, 3)).astype(np.float32),
        player_kp_3d_vis=rng.random((F, 4, 17)) > 0.5,
        smpl_betas=np.arange(40, dtype=np.float32).reshape(4, 10),
        scale=np.array([1.0, 1.1, 0.9, 1.2], np.float32),
        player_track_ids=np.array([7, 5, 3, 9]),
    )


def pixels(points: np.ndarray, table: dict[str, np.ndarray]) -> np.ndarray:
    image = (points @ table["R"].T + table["t"]) @ table["K"].T
    return np.asarray(image[..., :2] / image[..., 2:])


def test_every_point_moves_to_the_mirrored_column() -> None:
    before, after = labels(), flip_labels(labels(), 2)
    mirrored = flip_table(TABLE)
    np.testing.assert_allclose(np.linalg.det(mirrored["R"]), 1)
    np.testing.assert_allclose(mirrored["K"][[0, 1, 0], [0, 1, 2]], [640, 610, 365.75])
    partner = [1, 0, 3, 2]
    # Nose, left and right eye, ..., left and right ankle of COCO.
    sides = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
    for name, pick in (
        ("ball_3d", ()),
        ("player_position", (slice(None), partner)),
        ("player_kp_3d", np.ix_(range(F), partner, sides)),
    ):
        old = pixels(before[name][pick], TABLE)
        new = pixels(after[name], mirrored)
        np.testing.assert_allclose(new[..., 0], 767 - old[..., 0], atol=1e-3)
        np.testing.assert_allclose(new[..., 1], old[..., 1], atol=1e-3)
    np.testing.assert_array_equal(
        after["player_kp_3d_vis"],
        before["player_kp_3d_vis"][np.ix_(range(F), partner, sides)],
    )
    assert after["player_weight"][0].tolist() == [1, 0, 3, 2]
    assert after["player_track_ids"].tolist() == [5, 7, 9, 3]
    assert after["smpl_betas"][:, 0].tolist() == [10, 0, 30, 20]


def test_a_turned_left_leg_becomes_the_right_leg_of_the_partner_slot() -> None:
    body = flip_labels(labels(), 2)["body_6d"]
    c, s = np.cos(np.pi / 6), 0.5
    # About z the turn changes its sense, about x (across the mirror) it stays.
    np.testing.assert_allclose(body[0, 1, 1], [c, s, 0, -s, c, 0], atol=1e-6)
    np.testing.assert_allclose(body[0, 1, 4], [1, 0, 0, 0, c, -s], atol=1e-6)
    np.testing.assert_allclose(body[0, 1, [0, 3]], [[1, 0, 0, 0, 1, 0]] * 2)
    np.testing.assert_allclose(body[0, 0], np.tile([1, 0, 0, 0, 1, 0], (21, 1)))


@pytest.mark.parametrize("players_per_side", [1, 2])
def test_twice_is_the_original(players_per_side: int) -> None:
    original = labels()
    once = flip_labels(original, players_per_side)
    if players_per_side == 1:  # a single player stays in the first slot of the side
        assert once["player_track_ids"].tolist() == [7, 5, 3, 9]
    for name, value in flip_labels(once, players_per_side).items():
        np.testing.assert_array_equal(value, original[name])
        assert value.dtype == original[name].dtype
    for name, value in flip_table(flip_table(TABLE)).items():
        np.testing.assert_allclose(value, TABLE[name], atol=1e-12)


def test_an_array_without_a_rule_stops() -> None:
    with pytest.raises(ValueError, match="racket"):
        flip_labels(dict(labels(), racket=np.zeros(3)), 2)


def test_frames_and_training_views_alone() -> None:
    rgb: np.ndarray = np.zeros((2, 448, 768, 3), np.uint8)
    rgb[1, 5, 10] = [1, 2, 3]
    assert flip_frames(rgb)[1, 5, 757].tolist() == [1, 2, 3]
    assert flip_frames(torch.from_numpy(rgb))[1, 5, 757].tolist() == [1, 2, 3]

    class Source:
        manifest_sha = "a" * 64
        rows = [dict(split="train"), dict(split="val")]

        def read(self, row: Any) -> Any:
            return TABLE

        def decode(self, row: Any, table: Any) -> Any:
            return rgb

    mirrored = MirroredInputs(Source())
    assert mirrored.rows == [dict(split="train")]
    assert mirrored.read(mirrored.rows[0])["K"][0, 2] == 365.75
    assert mirrored.decode(mirrored.rows[0], TABLE)[1, 5, 757].tolist() == [1, 2, 3]
