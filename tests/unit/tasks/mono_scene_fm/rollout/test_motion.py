"""The losses of the players by hand, and that only the teacher says what counts."""

import math
from typing import Any

import numpy as np
import pytest
import torch
from numpy.typing import NDArray
from torch import Tensor

from src.tasks.mono_scene_fm.models.state import Scene
from src.tasks.mono_scene_fm.rollout.feet import POINTS
from src.tasks.mono_scene_fm.rollout.foot_teacher import (
    SLIDING,
    STILL,
    UNKNOWN,
    Feet,
    Mask,
)
from src.tasks.mono_scene_fm.rollout.motion import (
    STEP,
    PlayerSettings,
    PlayerTargets,
    ReachTargets,
    foot_state_loss,
    player_losses,
    player_targets,
    reach_loss,
    reach_targets,
    turning,
)
from src.tasks.mono_scene_fm.selfcorrect.contacts import RATE, Contact, Known, of_view
from src.tasks.mono_scene_fm.selfcorrect.physics import AtContacts, at_contacts
from src.tasks.mono_scene_fm.training.data import Example
from src.utils.geometry.rotation_conversions import (
    axis_angle_to_matrix,
    matrix_to_rotation_6d,
)
from tests.support.tasks.mono_scene_fm.rally import settings

F, K = 12, len(POINTS)
CFG = PlayerSettings(
    pelvis_scale=1.0,
    turn_scale=2.0,
    turn_change_scale=50.0,
    floor_allowance=0.02,
    floor_scale=0.05,
    slide_scale=0.5,
    reach_delta=0.1,
    reach_ball_gap=0.2,
    reach_wrist_gap=0.1,
)
EVERY = torch.ones(F, 1)
SECONDS = torch.arange(F) * STEP


def six(turns: Tensor) -> Tensor:
    return matrix_to_rotation_6d(axis_angle_to_matrix(turns))


def player(turns: Tensor | None = None, place: Tensor | None = None) -> Scene:
    """One player, with [F,22,3] axis angles."""
    angles = torch.zeros(F, 22, 3) if turns is None else turns
    at = torch.zeros(F, 3) if place is None else place
    players = torch.cat((at, six(angles).flatten(1)), -1)[:, None]
    return Scene(torch.zeros(F, 3), players, torch.ones(1, 11))


def feet(**changed: Any) -> Feet:
    """Four slots. Nothing is known but the height of the floor."""
    return Feet(
        np.full((F, 4, 2), UNKNOWN),
        np.zeros((F - 1, 4, 2, K), bool),
        np.zeros(4),
    )._replace(**changed)


def targets(truth: Scene, posed: Tensor = EVERY, **changed: Any) -> PlayerTargets:
    given: dict[str, Any] = dict(pelvis=posed, seconds=SECONDS, feet=feet()) | changed
    return player_targets(
        truth, posed, given["pelvis"], given["seconds"], given["feet"], [0]
    )


def standing(height: float = 0.0) -> Tensor:
    soles = torch.zeros(F, 1, 2, K, 3)
    soles[..., 2] = height
    return soles


# The rotations


def test_a_joint_that_turns_evenly_has_its_rate_around_its_own_axis() -> None:
    rate = torch.tensor([0.3, -2.0, 5.0])
    angles = torch.zeros(F, 22, 3)
    angles[:, 7] = SECONDS[:, None] * rate
    found = turning(player(angles).players)[:, 0]
    torch.testing.assert_close(found[:, 7], rate.expand(F - 1, 3), atol=2e-4, rtol=0)
    assert found[:, :7].abs().max() == 0


def test_the_rate_is_in_the_axes_of_the_joint_before_it_turns() -> None:
    first = axis_angle_to_matrix(torch.tensor([0.0, 0, math.pi / 2]))
    small = axis_angle_to_matrix(torch.tensor([0.1, 0, 0]))
    rotation = torch.eye(3).repeat(2, 1, 22, 1, 1)
    rotation[0, 0, 3], rotation[1, 0, 3] = first, first @ small  # R_k+1 = R_k small
    players = torch.cat(
        (torch.zeros(2, 1, 3), six(torch.zeros(2, 1, 22, 3)).flatten(2)), -1
    )
    players[..., 3:] = matrix_to_rotation_6d(rotation).flatten(2)
    expected = torch.tensor([0.1, 0, 0]) / STEP
    torch.testing.assert_close(
        turning(players)[0, 0, 3], expected, atol=1e-4, rtol=1e-4
    )


@pytest.mark.parametrize(
    "angle", [0.0, 1e-8, 1e-4, 1.0, math.pi - 1e-2, math.pi - 1e-4, math.pi]
)
def test_the_gradient_of_a_turn_is_finite_and_bounded(angle: float) -> None:
    axis = torch.tensor([0.6, 0.0, 0.8])
    x = torch.stack((torch.zeros(22, 3), (axis * angle).expand(22, 3)))
    rows = torch.cat((torch.zeros(2, 1, 3), six(x).flatten(1)[:, None]), -1)
    rows.requires_grad_()
    found = turning(rows)
    assert found.norm(dim=-1).max().item() * STEP == pytest.approx(angle, abs=1e-3)
    (found * torch.randn_like(found)).sum().backward()
    assert rows.grad is not None and rows.grad.isfinite().all()
    # One radian in, about one radian out, whatever the angle is.
    assert rows.grad.abs().max() * STEP < 30
    if angle <= 1:
        assert rows.grad.abs().max() * STEP > 0.1


# The five losses


def test_the_motion_of_the_teacher_costs_nothing_however_fast_it_is() -> None:
    rng = torch.Generator().manual_seed(0)
    angles = torch.randn(F, 22, 3, generator=rng)
    place = torch.randn(F, 3, generator=rng).cumsum(0)
    truth = player(angles, place)
    found = player_losses(truth, standing(), targets(truth), CFG)
    assert set(found) == {"pelvis", "turn", "turn_change", "floor", "slide"}
    assert all(x.value == 0 for x in found.values())
    numbers = {name: int(x.number) for name, x in found.items()}
    assert numbers == dict(
        pelvis=F - 1, turn=F - 1, turn_change=F - 2, floor=F, slide=0
    )
    # And it is no loss of what stands still.
    assert player_losses(player(), standing(), targets(truth), CFG)["turn"].value > 1


def test_each_loss_by_hand() -> None:
    truth = player()
    angles = torch.zeros(F, 22, 3)
    angles[:, 5, 0] = SECONDS * 6.0  # 6 rad/s: 3 scales
    moving = player(angles, SECONDS[:, None] * torch.tensor([0.5, 0, 0]))
    soles = standing(-0.05)
    soles[..., 0, 2] = -0.01  # one point of six within the allowance
    soles[:, 0, 0, :, 0] = SECONDS[:, None] * 0.25
    still: Mask = np.zeros((F - 1, 4, 2, K), bool)
    still[3:5, 0, 0, :2] = True
    still[4, 0, 1, 0] = True  # the other foot does not move
    found = player_losses(moving, soles, targets(truth, feet=feet(still=still)), CFG)
    assert found["pelvis"].value.item() == pytest.approx(0.5 * 0.5**2 / 3, rel=1e-3)
    assert found["turn"].value.item() == pytest.approx((3 - 0.5) / 66, rel=1e-3)
    assert found["turn_change"].value.item() == pytest.approx(0, abs=1e-5)
    # 3 cm beyond the allowance, of a scale of 5 cm.
    assert found["floor"].value.item() == pytest.approx(0.5 * 0.6**2 * 5 / 6, rel=1e-3)
    # Two steps of the one foot and one of the other, with the mean of x and y.
    assert found["slide"].value.item() == pytest.approx(
        2 / 3 * 0.5 * 0.5**2 / 2, rel=1e-3
    )
    assert found["slide"].number == 3


def test_a_change_of_the_rate_by_hand() -> None:
    angles = torch.zeros(F, 22, 3)
    angles[6:, 0, 2] = 1.0 * STEP  # one turn of 1 rad/s within one step
    found = player_losses(player(angles), standing(), targets(player()), CFG)
    # Up and down again, each 1 / STEP rad/s^2.
    one = 0.5 * (1 / STEP / CFG.turn_change_scale) ** 2 / 66
    assert found["turn_change"].value.item() == pytest.approx(
        2 * one / (F - 2), rel=1e-3
    )


def test_a_gap_of_the_teacher_is_not_bridged() -> None:
    posed = EVERY.clone()
    posed[5] = 0
    located = EVERY.clone()
    located[8] = 0
    t = targets(player(), posed, pelvis=located)
    assert torch.nonzero(~t.turn_use[:, 0])[:, 0].tolist() == [4, 5]
    assert torch.nonzero(~t.turn_change_use[:, 0])[:, 0].tolist() == [3, 4, 5]
    assert torch.nonzero(~t.pelvis_use[:, 0])[:, 0].tolist() == [7, 8]
    assert torch.nonzero(~t.floor_use[:, 0])[:, 0].tolist() == [5]


def test_two_frames_that_are_closer_are_no_neighbours() -> None:
    seconds = SECONDS.clone()
    seconds[7:] -= STEP / 2
    t = targets(player(), seconds=seconds)
    assert t.irregular == 1
    assert torch.nonzero(~t.turn_use[:, 0])[:, 0].tolist() == [6]
    assert torch.nonzero(~t.turn_change_use[:, 0])[:, 0].tolist() == [5, 6]


def test_without_a_body_a_foot_has_no_state_and_no_step() -> None:
    posed = EVERY.clone()
    posed[4] = 0
    states = np.full((F, 4, 2), SLIDING)
    still: Mask = np.ones((F - 1, 4, 2, K), bool)
    t = targets(player(), posed, feet=feet(states=states, still=still))
    assert torch.nonzero(t.states[:, 0, 0] == UNKNOWN)[:, 0].tolist() == [4]
    assert torch.nonzero(~t.still[:, 0, 0, 0])[:, 0].tolist() == [3, 4]


def test_the_floor_is_where_this_player_stands() -> None:
    truth = player()
    low = targets(truth, feet=feet(floor=np.full(4, -0.05)))
    high = targets(truth, feet=feet(floor=np.full(4, 0.05)))
    soles = standing(-0.05)
    assert player_losses(truth, soles, low, CFG)["floor"].value == 0
    assert player_losses(truth, soles, high, CFG)["floor"].value > 0
    unknown = targets(truth, feet=feet(floor=np.full(4, np.nan)))
    found = player_losses(truth, soles, unknown, CFG)["floor"]
    assert found.value == 0 and found.number == 0


def test_without_any_target_all_are_zero_with_a_gradient() -> None:
    none = targets(player(), EVERY * 0)
    guess = player(torch.randn(F, 22, 3)).players.requires_grad_()
    soles = standing(-1.0).requires_grad_()
    scene = Scene(torch.zeros(F, 3), guess, torch.ones(1, 11))
    found = player_losses(scene, soles, none, CFG)
    assert all(x.value == 0 and x.number == 0 for x in found.values())
    total = torch.stack([x.value for x in found.values()]).sum()
    for grad in torch.autograd.grad(total, (guess, soles)):
        assert grad.abs().max() == 0


# The states of the feet


def test_a_state_that_is_unknown_has_no_loss() -> None:
    logits = torch.zeros(F, 1, 2, 3)
    logits[0, 0, 0] = torch.tensor([0.0, 2.0, 0.0])
    logits[1:] = 50.0 * torch.randn(F - 1, 1, 2, 3)
    states = torch.full((F, 1, 2), UNKNOWN)
    states[0, 0, 0] = STILL
    found = foot_state_loss(logits, states)
    assert found.number == 1
    assert found.value.item() == pytest.approx(math.log(math.exp(2) + 2) - 2, rel=1e-5)
    empty = foot_state_loss(logits, torch.full_like(states, UNKNOWN))
    assert empty.value == 0 and empty.number == 0


# The reach


def reaches(distance: Tensor, measured: Tensor) -> ReachTargets:
    """Shots at frame 0 by the right hand of player 0, with a flight on both sides."""
    n = len(distance)
    wrist = torch.zeros(n, F)
    wrist[:, 0] = 1
    return ReachTargets(
        torch.arange(n),
        torch.zeros(n, dtype=torch.long),
        torch.ones(n, dtype=torch.long),
        wrist,
        torch.ones(n, 2, dtype=torch.bool),
        distance,
        measured,
        torch.tensor(2),
    )


def balls(x: Tensor) -> AtContacts:
    place = torch.zeros(len(x), 2, 3)
    place[..., 0] = x[:, None] + torch.tensor([-0.3, 0.3])  # the flights do not meet
    return AtContacts(place, torch.zeros_like(place))


def test_each_shot_has_one_of_the_two_losses() -> None:
    hands = torch.zeros(F, 1, 2, 3)
    hands[:, 0, 0] = 9.0  # the other hand
    at = balls(torch.tensor([0.70, 1.00, 0.70, 1.00, 0.20]))
    reach = reaches(
        torch.tensor([0.65, 0.60, 0.0, 0.0, 0.0]),
        torch.tensor([True, True, False, False, False]),
    )
    found = reach_loss(at, hands, reach, band=(0.35, 0.9), delta=0.1)
    # Squared and then linear to the teacher, also within the band. Else from its edge.
    expected = [0.5 * 0.05**2, 0.1 * (0.4 - 0.05), 0.0, 0.1**2, 0.15**2]
    assert found.value.item() == pytest.approx(sum(expected) / 5, rel=1e-4)
    numbers = found.number, found.by_distance, found.by_band, found.left_out
    assert [int(x) for x in numbers] == [5, 2, 3, 2]
    assert found.metres.item() == pytest.approx(0.72)


def test_no_shot_is_no_loss() -> None:
    hands = torch.zeros(F, 1, 2, 3, requires_grad=True)
    none = reaches(torch.zeros(0), torch.zeros(0, dtype=torch.bool))
    found = reach_loss(balls(torch.zeros(0)), hands, none, band=(0.35, 0.9), delta=0.1)
    assert found.value == 0 and found.number == 0 and found.metres == 0


def rally(
    hand: tuple[bool, bool] = (False, True),
    who: tuple[int, ...] = (0,),
    estimated: tuple[int, ...] = (),
    disorder: float | None = None,
    seen: bool = True,
    off: float = 0.0,
    jump: float = 0.0,
    serve: bool = False,
) -> ReachTargets:
    """A shot of slot 0 between the frames 15 and 16 of 30. The ball passes 0.6 m away."""
    frames = 30
    cam0 = np.arange(frames) * 2.0
    shot = 31.0 / RATE
    ball: NDArray[np.float32] = np.zeros((frames, 3), np.float32)
    ball[:, 0] = 0.6
    ball[:, 1] = np.abs(cam0 / RATE - shot) * 20
    ball[16:, 0] += jump
    points: NDArray[np.float32] = np.zeros((frames, 4, 17, 3), np.float32)
    points[:, :, 10, 2] = off
    visible: Mask = np.ones((frames, 4, 17), bool)
    visible[16, :, 10] = seen
    teacher = dict(
        cam0_frame=cam0,
        ball_3d=ball,
        ball_weight=np.ones(frames, np.float32),
        ball_in_play=np.ones(frames, bool),
        player_weight=np.ones((frames, 4), np.float32),
        player_kp_3d=points,
        player_kp_3d_vis=visible,
    )
    example = Example(
        dict(clip="a", camera="cam0", file="a.npz"), {}, teacher, torch.empty(0)
    )
    wrong = np.zeros((0, 2)) if disorder is None else np.array([[disorder, disorder]])
    every = np.array([[0.0, 1.0]])
    known = Known(
        (Contact("e1", 0, shot, who, hand),),
        (every, every, every),
        np.array([[shot, 1.0]]) if serve else np.array([[0.0, shot], [shot, 1.0]]),
        wrong,
        estimated,
    )
    cfg, _ = settings()
    device = torch.device("cpu")
    found = of_view(known, example, [0, 1, 2, 3], cfg, None, device)
    at = at_contacts(torch.from_numpy(ball), found, 0.0)
    wrists = torch.zeros(frames, 4, 2, 3)
    return reach_targets(example, known, found, at, wrists, [0, 1, 2, 3], CFG)


def test_the_distance_of_a_measured_shot_is_a_target() -> None:
    found = rally()
    assert found.measured.tolist() == [True] and found.left_out == 0
    assert found.hand.tolist() == [1] and found.who.tolist() == [0]
    assert found.distance.item() == pytest.approx(0.6, abs=0.03)


@pytest.mark.parametrize(
    "changed",
    [
        dict(estimated=(13,)),
        dict(disorder=34 / RATE),
        dict(seen=False),
        dict(off=0.15),
        dict(jump=0.3),
    ],
    ids=["a guessed ball", "a wrong ball", "no wrist", "another wrist", "no meeting"],
)
def test_a_doubtful_distance_leaves_the_band(changed: dict[str, Any]) -> None:
    found = rally(**changed)
    assert found.measured.tolist() == [False] and found.left_out == 0


@pytest.mark.parametrize("changed", [{}, dict(seen=False), dict(off=0.15)])
def test_a_serve_has_one_flight_and_is_measured_by_its_wrist(
    changed: dict[str, Any],
) -> None:
    """The ball before it jumps, and does not matter."""
    found = rally(serve=True, jump=0.3, **changed)
    assert found.measured.tolist() == [not changed] and found.left_out == 0
    assert found.distance.item() == pytest.approx(0.9, abs=0.03)


@pytest.mark.parametrize("changed", [dict(hand=(True, True)), dict(who=(0, 1))])
def test_a_shot_of_an_unknown_hand_or_hitter_is_left_out(
    changed: dict[str, Any],
) -> None:
    found = rally(**changed)
    assert len(found.at) == 0 and found.left_out == 1
