"""Feet that move in a known way, and what a view reads of them."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from src.tasks.mono_scene_fm.rollout.feet import POINTS
from src.tasks.mono_scene_fm.rollout.foot_teacher import (
    AIR,
    BETWEEN,
    DISAGREE,
    NO_ANKLE,
    NO_BODY,
    NO_HEIGHT,
    NOT_TRUSTED,
    REASONS,
    RULES,
    SHORT,
    SLIDING,
    STILL,
    UNKNOWN,
    VERSION,
    FootTable,
    Found,
    Mask,
    Rules,
    Tracks,
    Vector,
    as_seen,
    by_frame,
    described,
    foot_states,
    moved_soles,
    of_clip,
    parsed,
    summary,
)
from src.tasks.mono_scene_fm.selfcorrect.contacts import RATE
from src.tasks.mono_scene_fm.training.data import Example
from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.io import save_json

T, K = 120, len(POINTS)
HEEL, TOES = [0, 1], [2, 3, 4, 5]
TRUSTED = RULES.model_copy(update=dict(sliding_trusted=True))
FLOOR = 0.06  # the soles of this player stand too high
ALL: tuple[Mask, Mask] = np.ones(T, bool), np.ones((T, 2), bool)


def soles() -> Vector:
    """Both feet stand. Left is what the tests change."""
    found = np.zeros((T, 2, K, 3))
    found[..., 2] = FLOOR
    return found


def moving(speed: float, first: int, last: int) -> Vector:
    """[T]: metres, at this speed between two frames."""
    return (np.arange(T).clip(first, last) - first) * speed / RATE


def states(
    left: Vector,
    other: Vector | None = None,
    known: tuple[Mask, Mask] = ALL,
    rules: Rules = TRUSTED,
) -> tuple[Found, list[int]]:
    found = foot_states(left, left if other is None else other, *known, rules)
    return found, found.states[:, 0].tolist()


def reason(found: Found, frame: int) -> int:
    return int(found.reasons[frame, 0])


def test_a_foot_that_stands_lifts_off_and_slides() -> None:
    feet = soles()
    feet[40:60, 0, :, 2] += 0.15
    feet[:, 0, :, 0] += moving(2.0, 80, 100)[:, None]
    found, left = states(feet)
    assert left[1:40] == [STILL] * 39 and left[40:60] == [AIR] * 20
    assert left[61:80] == [STILL] * 19 and left[82:99] == [SLIDING] * 17
    assert found.still[10, 0].all() and not found.still[50].any(-1)[0]
    assert found.states[1:-1, 1].tolist() == [STILL] * (T - 2)


def test_a_foot_that_slides_is_unknown_by_its_own_reason_where_that_is_not_trusted() -> (
    None
):
    feet = soles()
    feet[:, 0, :, 0] += moving(2.0, 30, 60)[:, None]
    trusted, found = states(feet)[0], states(feet, rules=RULES)[0]
    slides = trusted.states == SLIDING
    assert slides.sum() == 31 and (found.states[slides] == UNKNOWN).all()
    assert ((found.reasons == NOT_TRUSTED) == slides).all()
    assert (found.states[~slides] == trusted.states[~slides]).all()
    assert (found.still == trusted.still).all()
    assert any("unknown sliding_not_trusted" in text for text in described(found)[0])


def test_a_short_slide_is_short() -> None:
    feet = soles()
    feet[:, 0, :, 0] += moving(2.0, 30, 32)[:, None]
    found, _ = states(feet, rules=RULES)
    assert SHORT in found.reasons and NOT_TRUSTED not in found.reasons


def test_a_pivot_stands_on_its_toes_alone() -> None:
    feet = soles()
    for point in HEEL:
        feet[:, 0, point, 1] += moving(1.0, 30, 60)
    found, left = states(feet)
    assert left[1:-1] == [STILL] * (T - 2)
    assert found.still[45, 0].tolist() == [i in TOES for i in range(K)]


def test_a_foot_with_low_toes_and_a_high_heel_is_not_in_the_air() -> None:
    feet = soles()
    feet[30:60, 0, :, 2] += np.where(np.isin(np.arange(K), HEEL), 0.15, 0.06)
    found, left = states(feet)
    assert set(left[30:60]) == {UNKNOWN} and reason(found, 45) == BETWEEN


def test_between_the_speeds_and_between_the_heights_nothing_is_known() -> None:
    feet = soles()
    feet[:, 0, :, 0] += moving(0.45, 20, 50)[:, None]
    feet[70:90, 0, :, 2] += 0.06
    found, left = states(feet)
    assert set(left[22:49]) == {UNKNOWN} and set(left[70:90]) == {UNKNOWN}
    assert reason(found, 30) == reason(found, 80) == BETWEEN


def test_a_foot_that_turns_fast_does_not_slide() -> None:
    feet = soles()
    way = moving(2.0, 30, 60)
    feet[:, 0, HEEL, 0] += way[:, None]
    feet[:, 0, TOES, 0] -= way[:, None]
    assert SLIDING not in states(feet)[1]


def test_a_sole_in_the_floor_is_not_on_it() -> None:
    feet = soles()
    feet[30:60, 0, :, 2] -= 0.1
    assert set(states(feet)[1][30:60]) == {UNKNOWN}


def test_the_height_is_that_of_each_of_the_two() -> None:
    """The ankles of the detector are higher in the body by a constant."""
    feet = soles()
    other = feet + np.array([0.02, 0, 0.07])
    assert states(feet, other)[1][1:-1] == [STILL] * (T - 2)


def test_two_different_answers_are_none() -> None:
    feet, other = soles(), soles()
    other[30:60, 0, :, 2] += 0.15
    found, left = states(feet, other)
    assert set(left[30:60]) == {UNKNOWN} and reason(found, 45) == DISAGREE
    other = soles()
    other[:, 0, TOES, 0] += moving(1.0, 20, 50)[:, None]
    feet[:, 0, HEEL, 0] += moving(1.0, 20, 50)[:, None]
    found, left = states(feet, other)  # still, but at different points
    assert set(left[22:49]) == {UNKNOWN} and reason(found, 35) == DISAGREE


def test_only_the_points_of_both_are_still() -> None:
    feet, other = soles(), soles()
    other[:, 0, HEEL, 0] += moving(1.0, 20, 50)[:, None]
    found, left = states(feet, other)
    assert left[22:49] == [STILL] * 27
    assert found.still[35, 0].tolist() == [i in TOES for i in range(K)]


def test_what_was_not_seen_is_unknown_beside_it_too() -> None:
    posed, seen = (x.copy() for x in ALL)
    posed[30], seen[60, 0] = False, False
    found, left = states(soles(), known=(posed, seen))
    assert left[29:32] == [UNKNOWN] * 3 and left[59:62] == [UNKNOWN] * 3
    assert left[28] == left[32] == left[58] == left[62] == STILL
    assert reason(found, 31) == NO_BODY and reason(found, 61) == NO_ANKLE
    assert found.states[60, 1] == STILL


def test_a_state_lasts() -> None:
    feet = soles()
    feet[40:43, 0, :, 2] += 0.15
    feet[60:64, 0, :, 2] += 0.15
    found, left = states(feet)
    assert set(left[40:43]) == {UNKNOWN} and reason(found, 41) == SHORT
    assert left[60:64] == [AIR] * 4


def test_without_a_height_nothing_is_known() -> None:
    feet = soles()
    feet[:, :, :, 0] += moving(3.0, 0, T)[:, None, None]
    found, left = states(feet)
    assert set(left) == {UNKNOWN} and reason(found, 50) == NO_HEIGHT
    assert reason(found, 0) == NO_BODY


# The file


def tracks(left: Vector | None = None) -> Tracks:
    """Players in the slots 0 and 2. That in slot 2 has the ``left`` foot of a test."""
    feet = np.zeros((T, 4, 2, K, 3))
    feet[:, 0], feet[:, 2] = soles() - [0, 0, 0.02], soles()
    if left is not None:
        feet[:, 2] = left
    ankles = feet.mean(-2) + [0, 0, 0.1]
    posed: Mask = np.zeros((T, 4), bool)
    posed[:, [0, 2]] = True
    return Tracks(feet, ankles, ankles + 0.01, np.ones((T, 4, 2), bool), posed)


def clip(left: Vector | None = None) -> dict[str, Any]:
    now = tracks(left)
    found: dict[str, Any] = of_clip(now, now.soles + [0, 0, 0.005], TRUSTED)
    return found


def example_feet() -> Vector:
    feet = soles()
    feet[40:60, 0, :, 2] += 0.15
    feet[:, 0, HEEL, 1] += moving(1.0, 80, 100)[:, None]
    return feet


def test_the_soles_are_moved_with_the_ankle() -> None:
    now = tracks()
    np.testing.assert_allclose(moved_soles(now), now.soles + 0.01, atol=1e-12)


def test_a_clip_has_every_frame_of_its_players_in_words() -> None:
    found = clip(example_feet())
    assert found["frames"] == T and set(found["players"]) == {"0", "2"}
    assert found["floor"] == [0.04, None, 0.06, None]
    assert found["floor_mirrored"] == [0.045, None, 0.065, None]
    left = found["players"]["2"]["left"]
    assert left[0] == "0-0 unknown no_body" and "40-59 air" in left
    assert any(
        x.endswith("still ball_inner ball_outer toe_inner toe_outer") for x in left
    )
    states, still = by_frame(found)
    now = tracks(example_feet())
    direct = foot_states(now.soles[:, 2], moved_soles(now)[:, 2], *ALL, TRUSTED)
    np.testing.assert_array_equal(states[:, 2], direct.states)
    np.testing.assert_array_equal(still[:, 2], direct.still)
    assert (states[:, [1, 3]] == UNKNOWN).all()
    assert sum(described(direct), []) == sum(found["players"]["2"].values(), [])


@pytest.mark.parametrize(
    "text", ["3-9 still", "3-9 air toe_inner", "3-9 unknown why", "3-9 lying"]
)
def test_words_without_a_meaning_are_refused(text: str) -> None:
    with pytest.raises(ValueError):
        parsed(text)


def test_a_lost_stretch_is_refused() -> None:
    found = clip()
    del found["players"]["0"]["right"][1]
    with pytest.raises(ValueError, match="slot 0 right are missing"):
        by_frame(found)


def test_the_counts_are_frames_of_a_foot() -> None:
    found = summary({"a": clip(example_feet()) | dict(split="train")})["train"]
    assert found["air"] == 20 and found["players"] == 2 and found["clips"] == 1
    total = sum(n for name, n in found.items() if not name.startswith(("clip", "play")))
    assert total == 4 * T
    assert {n.removeprefix("unknown_") for n in found if "unknown" in n} <= {*REASONS}


# A view


def seen(**changed: Any) -> Any:
    given: dict[str, Any] = (
        dict(half_turn=False, flipped=False, players_per_side=1)
        | dict(cam0_frame=np.arange(0, T, 2.0))
        | changed
    )
    return as_seen(clip(example_feet()), given.pop("cam0_frame"), **given)


def test_a_view_has_its_own_frames() -> None:
    now = seen()
    assert now.states[20:30, 2, 0].tolist() == [AIR] * 10
    assert now.states[19, 2, 0] == STILL
    assert now.still.shape == (T // 2 - 1, 4, 2, K)
    assert now.still[10, 2, 0].all() and now.still[10, 0].all()
    assert not now.still[19:30, 2, 0].any()  # it stays nowhere on the way up and down
    assert now.still[45, 2, 0].tolist() == [i in TOES for i in range(K)]
    assert not now.still[:, [1, 3]].any()


def test_between_two_frames_of_cam0_both_have_to_agree() -> None:
    at = np.array([20.5, 39.5, 41.5, 118.5, 119.4, 30.0])
    now = seen(cam0_frame=at)
    found = now.states[:, 2, 0].tolist()
    assert found == [STILL, UNKNOWN, AIR, UNKNOWN, UNKNOWN, STILL]


def test_a_point_that_leaves_between_two_frames_did_not_stay() -> None:
    feet = soles()
    table = clip(feet)
    table["players"]["2"]["left"] = [
        "0-50 still toe_inner toe_outer",
        "51-51 still toe_inner",
        "52-119 still toe_inner toe_outer",
    ]
    now = as_seen(
        table,
        np.arange(0, T, 2).astype(np.float64),
        half_turn=False,
        flipped=False,
        players_per_side=1,
    )
    stays = now.still[:, 2, 0]
    names = list(POINTS)
    assert stays[:, names.index("toe_inner")].all()
    lost = np.flatnonzero(~stays[:, names.index("toe_outer")])
    assert lost.tolist() == [25]


@pytest.mark.parametrize("shift", [-7.5, 7.5])
def test_a_camera_that_runs_when_cam0_does_not_sees_no_feet_there(shift: float) -> None:
    plain, now = seen(), seen(cam0_frame=np.arange(0, T, 2) + shift)
    outside = slice(0, 4) if shift < 0 else slice(-4, None)
    assert (now.states[outside] == UNKNOWN).all() and not now.still[outside].any()
    assert (now.states != UNKNOWN).any() and now.still.any()
    assert (
        now.states.shape == plain.states.shape and now.still.shape == plain.still.shape
    )


def test_from_the_other_side_of_the_net_near_is_far() -> None:
    plain, other = seen(), seen(half_turn=True)
    for i, name in enumerate(plain._fields[:2]):
        np.testing.assert_array_equal(
            getattr(other, name)[:, [0, 2]], plain[i][:, [2, 0]]
        )
    np.testing.assert_array_equal(other.floor[[0, 2]], plain.floor[[2, 0]])


def test_in_a_mirror_left_is_right_and_partners_change() -> None:
    plain, singles = seen(), seen(flipped=True)
    np.testing.assert_array_equal(singles.states, plain.states[:, :, ::-1])
    np.testing.assert_array_equal(singles.still, plain.still[:, :, ::-1])
    np.testing.assert_allclose(singles.floor, [0.045, np.nan, 0.065, np.nan])
    doubles = seen(flipped=True, players_per_side=2)
    order = [1, 0, 3, 2]
    np.testing.assert_array_equal(doubles.states, plain.states[:, order, ::-1])
    both = seen(flipped=True, half_turn=True, players_per_side=2)
    # Slot 2 of cam0 is slot 1 from the other side, and slot 0 in the mirror of that.
    np.testing.assert_array_equal(both.states[:, 0], plain.states[:, 2, ::-1])


def test_the_table_is_of_these_inputs_and_points(tmp_path: Path) -> None:
    points = {name: list(pair) for name, pair in POINTS.items()}
    doc = dict(version=VERSION, inputs_sha256="i", points=points, clips={"a": clip()})
    path = save_json(doc, tmp_path / "feet.json")
    table = FootTable(path, file_sha256(path), "i")
    table.require([dict(clip="a")])
    with pytest.raises(ValueError, match="lacks b"):
        table.require([dict(clip="a"), dict(clip="b")])
    example = Example(
        dict(clip="a", camera="cam0", players_per_side=1, flipped=True),
        dict(half_turn=np.array(False)),
        dict(cam0_frame=np.arange(0, T, 2.0)),
        torch.empty(0),
    )
    assert table.of(example).floor[2] == 0.065
    with pytest.raises(ValueError, match="same inputs"):
        FootTable(path, file_sha256(path), "other")
    path = save_json(doc | dict(points=points | dict(toe_outer=[1, 2])), path)
    with pytest.raises(ValueError, match="same inputs and points"):
        FootTable(path, file_sha256(path), "i")
