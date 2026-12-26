"""Hand-computable cases for the fixed post2 recipe."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from src.tasks.mono_scene_fm.evaluation.postprocess import load_prediction
from src.tasks.mono_scene_fm.models.state import Scene
from src.tasks.mono_scene_fm.postprocess.ankles import AnkleModel, features, normalize
from src.tasks.mono_scene_fm.postprocess.ball import correct_ball, shots
from src.tasks.mono_scene_fm.postprocess.fit import samples
from src.tasks.mono_scene_fm.skeleton.store import Skeleton
from src.tasks.mono_scene_fm.training.data import Example
from src.utils.geometry.triangulation import PinholeCamera


def camera() -> PinholeCamera:
    return PinholeCamera("cam0", np.diag([100.0, 100.0, 1.0]), np.eye(3), np.zeros(3))


def test_only_valid_inliers_shift_the_projection_at_unchanged_depth() -> None:
    path = np.tile([0.0, 0.0, 10.0], (51, 1))
    wrists = np.zeros((51, 4, 2, 3))
    points = np.zeros((51, 4))
    points[24] = [8, 0, 1, 0]  # masked
    points[25] = [32, 0, 1, 1]  # inclusive
    points[26] = [33, 0, 1, 1]  # too far
    result = correct_ball(camera(), path, points, wrists)
    np.testing.assert_array_equal(
        correct_ball(camera(), path, points, wrists, anchor=False), result
    )
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result[:, 1:], path[:, 1:])
    for i in (0, 5, -5):
        w = np.exp(-0.5 * (i / 5) ** 2)
        assert result[25 + i, 0] == pytest.approx(3.2 * w / (w + 0.3))
    assert result[0, 0] == 0
    with pytest.raises(ValueError, match="behind"):
        correct_ball(camera(), -path, points, wrists)


@pytest.mark.parametrize(("slot", "side"), [(0, 0.3), (3, -0.3)])
def test_shot_requires_support_and_uses_wrist_on_the_correct_side(
    slot: int, side: float
) -> None:
    path = np.tile([0.0, 0.0, 10.0], (31, 1))
    path[:, 0] = np.abs(np.arange(31) - 15)
    assert shots(path) == [15]
    wrists = np.full((31, 4, 2, 3), 100.0)
    wrists[15, slot, 1] = [0, 0, 11]
    points = np.zeros((31, 4))
    np.testing.assert_allclose(correct_ball(camera(), path, points, wrists), path)
    points[15] = [0, 0, 1, 1]
    result = correct_ball(camera(), path, points, wrists)
    np.testing.assert_allclose(
        correct_ball(camera(), path, points, wrists, anchor=False), path
    )
    shift = 0.6 * (1 + side)
    np.testing.assert_allclose(result[:, 2], 10 + shift * (1 - path[:, 0] / 10).clip(0))
    np.testing.assert_allclose(result[:, :2], path[:, :2], atol=1e-6)
    path[:, 2] = 0.3 + path[:, 0] * 0.2
    assert shots(path) == []  # a nearby low point takes precedence


def test_ankle_plane_interpolation_train_only_and_fixed_team_assignment() -> None:
    # At ankle height 0.12 m, image u equals world x.
    table = dict(
        K=np.diag([10.0, 10.0, 1.0]),
        R=np.diag([1.0, -1.0, -1.0]),
        t=np.array([0.0, 0.0, 10.12]),
    )
    joints = torch.zeros(5, 4, 17, 4)
    joints[1, 0, 15:] = torch.tensor([[1.0, 0.0, 1.0, 1.0], [3.0, 0.0, 1.0, 1.0]])
    joints[3, 0, 15] = torch.tensor([6.0, 0.0, 1.0, 1.0])
    joints[:, 1, 16] = torch.tensor([12.0, 0.0, 1.0, 1.0])
    pose = Skeleton(
        joints, torch.tensor(np.column_stack(tuple(table.values()))).float()
    )
    pelvis = np.zeros((5, 4, 3))
    pelvis[:, 0, 0] = 13.0
    pelvis[:, 1, 0] = [2.0, 2.0, 4.0, 6.0, 6.0]
    valid: np.ndarray = np.ones((5, 4), bool)
    valid[-1, 0] = False
    teacher = dict(player_position=pelvis, player_smpl_valid=valid)
    e = Example(dict(camera="cam0", split="train"), table, teacher, (), pose)
    f = features(e.camera(), joints.numpy())
    np.testing.assert_allclose(f.xy[:, 0, 0], [2.0, 2.0, 4.0, 6.0, 6.0])
    assert f.seen.tolist() == [True, True, False, False]
    x, y = samples(e)
    assert x.shape == (9, 83)
    np.testing.assert_allclose(y[:, 0], [1.0, 0.0] * 4 + [0.0], atol=1e-6)
    normalized = normalize(x, np.zeros(83), np.ones(83))
    assert torch.isfinite(normalized).all() and normalized.abs().max() == 6
    with pytest.raises(ValueError, match="train"):
        samples(replace(e, row=dict(split="val")))


def test_reject_wrong_weight_identity_and_malformed_predictions(tmp_path: Path) -> None:
    path = tmp_path / "x.npz"
    scene = Scene(torch.zeros(3, 3), torch.zeros(3, 4, 135), torch.zeros(4, 11))
    np.savez(path, **scene.arrays())
    with pytest.raises(ValueError, match="SHA-256"):
        AnkleModel(path)
    with pytest.raises(ValueError, match="timeline"):
        load_prediction(path, 4)
    np.savez(path, **scene.arrays(), ball_weight=np.ones(3))
    with pytest.raises(ValueError, match="six prediction fields"):
        load_prediction(path, 3)


def test_pose_fit_uses_one_within_team_assignment_and_ignores_missing_joints() -> None:
    from unittest.mock import Mock

    from src.tasks.mono_scene_fm.postprocess.players import fit_pose

    # Co-located joints isolate translation from orientation and the shape model.
    fk = Mock(
        template=torch.zeros(22, 3),
        dirs=torch.zeros(22, 3, 10),
        levels=torch.zeros((1, 22), dtype=torch.long),
    )
    players = torch.zeros(5, 4, 135)
    players[..., 0] = torch.tensor([-2.0, 2.0, -5.0, 5.0])
    players[..., 2] = 10
    players[..., 3:] = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).repeat(22)
    scene = Scene(torch.zeros(5, 3), players, torch.ones(4, 11))
    joints = torch.ones(5, 4, 17, 4)
    joints[..., 0] = torch.tensor([22.0, -18.0, 100.0, 100.0])[:, None]
    joints[..., 1] = 0
    joints[:, 2:, :, 3] = 0
    pose = Skeleton(
        joints,
        torch.cat(
            (
                torch.diag(torch.tensor([100.0, 100.0, 1.0])),
                torch.eye(3),
                torch.zeros(3, 1),
            ),
            dim=-1,
        ),
    )
    result = fit_pose(scene, pose, fk)
    pixels = 100 * result[..., 0] / result[..., 2]
    assert (pixels[:, 0] + 18).abs().max() < 1
    assert (pixels[:, 1] - 22).abs().max() < 1
    torch.testing.assert_close(result[:, 2:], players[:, 2:])
    torch.testing.assert_close(result[..., 3:], players[..., 3:])


def test_an_empty_slot_never_takes_the_place_of_the_player() -> None:
    from unittest.mock import Mock

    from src.tasks.mono_scene_fm.postprocess.players import fit_pose

    # The player stands in slot 0. The empty slot 1 happens to lie on the joints.
    fk = Mock(
        template=torch.zeros(22, 3),
        dirs=torch.zeros(22, 3, 10),
        levels=torch.zeros((1, 22), dtype=torch.long),
    )
    players = torch.zeros(5, 4, 135)
    players[..., 0] = torch.tensor([-0.5, 0.0, -5.0, 5.0])
    players[..., 2] = 10
    players[..., 3:] = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).repeat(22)
    scene = Scene(torch.zeros(5, 3), players, torch.ones(4, 11))
    joints = torch.zeros(5, 4, 17, 4)
    joints[:, 0, :, 2:] = 1
    lens = torch.diag(torch.tensor([100.0, 100.0, 1.0]))
    pose = Skeleton(joints, torch.cat((lens, torch.eye(3), torch.zeros(3, 1)), -1))
    alone = fit_pose(scene, pose, fk, (True, False, True, True))
    assert alone[:, 0, 0].abs().max() < 0.1
    torch.testing.assert_close(alone[:, 1], players[:, 1])
    # Four players: the closer one of the side is taken, as before.
    both = fit_pose(scene, pose, fk)
    torch.testing.assert_close(both, fit_pose(scene, pose, fk, (True,) * 4))
    torch.testing.assert_close(both[:, 0], players[:, 0])


def test_ankles_of_a_single_player_stay_in_the_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.tasks.mono_scene_fm.postprocess import ankles

    values = ankles.Features(
        np.zeros((9, 4, 83)),
        np.zeros((9, 4, 2)),
        np.zeros((9, 4, 2)),
        np.zeros((9, 4, 2)),
        np.array([True, False, True, True]),
    )
    values.xy[:, 0] = [3, 3]
    monkeypatch.setattr(ankles, "features", lambda *_: values)
    model = object.__new__(AnkleModel)
    model.mu, model.sd, model.models = np.zeros(83), np.ones(83), [lambda x: x[..., :2]]
    # The empty slot was predicted where the ankles are.
    reference = np.zeros((9, 4, 2))
    reference[:, 1] = [3, 3]
    slots = (True, False, True, True)
    found = model.estimate(camera(), np.zeros((9, 4, 17, 4)), reference, slots)
    np.testing.assert_allclose(found[:, 0], 3)
    np.testing.assert_allclose(found[:, 1], reference[:, 1])


def test_side_by_side_reports_are_paired_after_view_averaging(tmp_path: Path) -> None:
    from src.tasks.mono_scene_fm.evaluation.postprocess import summarize
    from src.tasks.mono_scene_fm.features.inputs import Row

    raw: list[Row] = [
        dict(
            clip=f"clip_{c:03}",
            camera=f"cam{v}",
            frames=30,
            body_match={},
            body_other={},
            metrics={"ball_m": float(v + c + 1)},
        )
        for c in range(11)
        for v in range(4)
    ]
    refined = [
        dict(row, metrics={"ball_m": row["metrics"]["ball_m"] - 1}) for row in raw
    ]
    result = summarize(tmp_path, raw, refined, {}, {})
    assert result["stage"] == "post2"
    diagnostic = summarize(tmp_path, raw, refined, {}, {}, anchor=False)
    assert diagnostic["stage"] == "post2_no_anchor"
    assert result["before"]["ball_m"] == 7.5
    assert result["after"]["ball_m"] == 6.5
    diff = result["post2_minus_raw"]["ball_m"]
    assert len(diff["clips"]) == 11
    assert diff["ci95"] == [-1.0, -1.0]
    assert {p.name for p in tmp_path.iterdir()} == {
        "before.json",
        "seed0.json",
        "summary.json",
    }
