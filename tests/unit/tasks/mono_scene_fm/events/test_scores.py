"""The measures of a scene, on a rally whose truth is known and on errors put into it."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from src.tasks.mono_scene_fm.evaluation.body import Motion
from src.tasks.mono_scene_fm.events import scores
from src.tasks.mono_scene_fm.events.scores import rate, score_contacts, together
from src.tasks.mono_scene_fm.selfcorrect.config import CONDITIONS, load
from src.tasks.mono_scene_fm.selfcorrect.contacts import RATE
from tests.support.tasks.mono_scene_fm.rally import (
    DRAG,
    FIRST,
    KNOWN,
    RETURN,
    SECOND,
    SERVE,
    clip,
    clock,
    path,
    rally,
)

TIME = clock()
WRISTS = (20, 21)


@pytest.fixture(autouse=True)
def the_drag_of_the_rally(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scores, "DRAG", DRAG)


def view(match: str = "match_001") -> Any:
    e = rally()
    posed: np.ndarray = np.ones((len(TIME), 4), bool)
    return replace(
        e,
        teacher=e.teacher | dict(player_smpl_valid=posed),
        row=e.row | dict(match=match),
    )


def scene(ball: np.ndarray | None = None, reach: float = 0.6) -> Motion:
    """Every wrist is ``reach`` from where the ball is at the shot of its player."""
    frames = len(TIME)
    pelvis = np.zeros((frames, 4, 3))
    pelvis[:, 1], pelvis[:, 2] = path([SERVE])[0], path([RETURN])[0]
    relative = np.zeros((frames, 4, 22, 3))
    relative[:, :, WRISTS] = [reach, 0, 0]
    return Motion(
        path(TIME) if ball is None else ball,
        pelvis,
        np.tile(np.eye(3), (frames, 4, 1, 1)),
        relative,
        np.zeros((frames, 4, 17, 3)),
    )


def measure(prediction: Motion, e: Any = None, **changes: Any) -> dict[str, Any]:
    row = clip() | dict(disorder=[]) | changes
    metrics, counts, _ = score_contacts(e or view(), row, scene(), prediction)
    assert metrics.keys() == counts.keys()
    assert all((metrics[k] is None) == (counts[k] == 0) for k in counts)
    return metrics


@pytest.mark.parametrize("stride", [1, 3])
def test_a_rate_is_exact_for_uneven_frames(stride: int) -> None:
    t = TIME / RATE
    curve = np.stack((t, t**2, t**3), 1)
    first, second, third = (rate(t, curve, n, stride) for n in (1, 2, 3))
    np.testing.assert_allclose(first[:, 0], 1)
    np.testing.assert_allclose(
        second[:, :2], np.tile([0, 2.0], (len(second), 1)), atol=1e-7
    )
    np.testing.assert_allclose(third[:, 2], 6, rtol=1e-6)
    group: np.ndarray = np.repeat([0, 1], [50, 50])
    use = np.arange(100) != 10
    held = together(group, use, 2, stride)
    assert len(held) == len(second)
    assert np.flatnonzero(~held).tolist() == sorted(
        {10 - 2 * stride, 10 - stride, 10} | set(range(50 - 2 * stride, 50))
    )


def test_a_view_can_be_shorter_than_a_difference() -> None:
    t = TIME[:5] / RATE
    assert rate(t, np.zeros((5, 3)), 2, 3).shape == (0, 3)
    assert together(np.zeros(5, int), np.ones(5, bool), 2, 3).shape == (0,)
    assert rate(t, np.zeros((5, 3)), 1, 3).shape == (2, 3)


def test_the_truth_has_no_error() -> None:
    found = measure(scene())
    for name in ("ball_m/flight", "velocity_mps/shot", "change_mps/shot", "wrist_m"):
        assert found[name] == pytest.approx(0, abs=1e-6)
    assert found["change_kept/bounce"] == pytest.approx(1)
    assert found["motion_mps2"] == pytest.approx(0, abs=0.05)
    assert found["motion_mps2"] == found["motion_mps2_teacher"]
    # Another drag leaves what it does not explain.
    assert found["motion_own_drag_mps2"] > 1
    assert found["bounce_height_m"] == pytest.approx(0, abs=1e-6)
    assert found["bounce_off_floor_m"] == pytest.approx(0, abs=0.01)
    assert found["reach_m"] == pytest.approx(0.6, abs=0.01)
    assert found["reach_outside"] == 0
    # Neither the net nor a height that this ball never has.
    assert found["ball_m/net"] is None and found["change_mps/net"] is None


def test_a_ball_beside_its_path_moves_as_well_as_the_truth() -> None:
    found = measure(scene(path(TIME) + [0, 0, 0.5]))
    for name in ("flight", "shot", "bounce"):
        assert found[f"ball_m/{name}"] == pytest.approx(0.5)
        assert found[f"velocity_mps/{name}"] == pytest.approx(0, abs=1e-6)
    assert found["acceleration_mps2"] == pytest.approx(0, abs=1e-6)
    assert found["change_mps/bounce"] == pytest.approx(0, abs=1e-3)
    assert found["bounce_height_m"] == pytest.approx(0.5)
    low = measure(scene(path(TIME) - [0, 0, 20]))
    assert low["under_floor"] == 1 and low["under_floor_teacher"] < 0.05


def test_a_ball_that_flies_on_has_no_change_left() -> None:
    """The frames around the bounce lie on one parabola, as if nothing had been there."""
    ball, near = path(TIME), np.abs(TIME - FIRST) <= 0.27 * RATE
    t = (TIME - FIRST) / RATE
    a, b = path([FIRST - 6])[0], path([FIRST + 6])[0]
    line = (a + b) / 2 + t[:, None] * (b - a) / (12 / RATE)
    ball[near] = (line - 0.5 * 9.81 * t[:, None] ** 2 * [0, 0, 1])[near]
    found = measure(scene(ball))
    assert found["change_kept/bounce"] == pytest.approx(0, abs=0.12)
    assert found["change_mps/bounce"] > 4
    # The shot after it is another matter.
    assert found["change_kept/shot"] is not None


def test_every_scored_time_is_in_one_part_of_the_main_error() -> None:
    """Off by 1 m before the serve, 2 m beside contacts, 3 m in a flight, and 4 m where
    the teacher is wrong or the last contact is over."""
    e = view()
    e.teacher["ball_weight"] = np.ones(len(TIME), np.float32)
    apart = np.abs(TIME[:, None] - [SERVE, FIRST, RETURN, SECOND]).min(1)
    off = np.where((TIME > SERVE) & (TIME < SECOND), 3.0, 4.0)
    off[TIME < SERVE] = np.where(TIME[TIME < SERVE] >= KNOWN[0], 1.0, 4.0)
    off[apart <= 4] = 2
    wrong = (TIME >= 85) & (TIME <= 90)
    off[wrong] = 4
    disorder = [dict(first=85.0, last=90.0, reason="kink")]
    prediction = scene(path(TIME) + off[:, None] * [1, 0, 0])
    row = clip() | dict(disorder=disorder)
    found, counts, _ = score_contacts(e, row, scene(), prediction)
    for i, name in enumerate(("before", "contact", "flight", "other")):
        assert found[f"ball_m/{name}"] == pytest.approx(i + 1)
        assert counts[f"ball_m/{name}"] == (off == i + 1).sum() > 0
        share = (off == i + 1).mean()
        assert found[f"ball_part_m/{name}"] == pytest.approx((i + 1) * share)
    total = sum(float(found[f"ball_part_m/{name}"] or 0) for name in scores.PARTS)
    assert total == pytest.approx(off.mean())


def test_a_second_play_begins_with_a_toss_again() -> None:
    e, row = view(), clip() | dict(disorder=[])
    e.teacher["ball_weight"] = np.ones(len(TIME), np.float32)
    # The return serves another play. The ball is nobody's between 80 and 90.
    row["known"] = {k: [[KNOWN[0], 80.0], [90.0, KNOWN[1]]] for k in row["known"]}
    row["flights"] = [[SERVE, FIRST], [RETURN, SECOND]]
    counts = score_contacts(e, row, scene(), scene())[1]
    toss = ((KNOWN[0] <= TIME) & (TIME < SERVE - 4)) | (
        (TIME >= 90) & (TIME < RETURN - 4)
    )
    assert counts["ball_m/before"] == toss.sum()
    assert sum(counts[f"ball_m/{name}"] for name in scores.PARTS) == len(TIME)


def test_an_error_beside_a_contact_is_not_one_of_the_flight() -> None:
    at = int(np.abs(TIME - FIRST).argmin())
    ball = path(TIME)
    ball[at] += [0, 0, 1]
    found = measure(scene(ball))
    assert found["ball_m/bounce"] > 0.1 and found["velocity_mps/bounce"] > 1
    for name in ("ball_m/flight", "ball_m/shot", "velocity_mps/flight"):
        assert found[name] == pytest.approx(0, abs=1e-6)
    # The teacher is wrong there: nothing is measured at these frames.
    wrong = [dict(first=TIME[at] - 0.5, last=TIME[at] + 0.5, reason="kink")]
    assert measure(scene(ball), disorder=wrong)["ball_m/bounce"] == pytest.approx(0)


def test_no_step_goes_over_a_contact() -> None:
    """The ball is wrong by one metre before the bounce, and right after it."""
    ball = path(TIME) + np.where(TIME < FIRST, 1.0, 0.0)[:, None] * [1, 0, 0]
    found = measure(scene(ball))
    assert found["velocity_mps/bounce"] == pytest.approx(0, abs=1e-6)
    assert found["jerk_mps3"] == pytest.approx(found["jerk_mps3_teacher"], rel=1e-6)
    assert found["gap_m/bounce"] == pytest.approx(1, abs=0.02)
    assert found["gap_m/bounce_teacher"] < 0.02


def test_the_reach_of_every_shot_counts_with_a_label_or_without() -> None:
    e = view()
    weight = e.teacher["ball_weight"] * (TIME > FIRST)  # none beside the serve
    blind = replace(e, teacher=e.teacher | dict(ball_weight=weight))
    far = scene(reach=1.1)
    assert measure(far, e)["reach_outside"] == 1
    row = clip() | dict(disorder=[])
    metrics, counts, contacts = score_contacts(blind, row, scene(), far)
    assert counts["reach_outside"] == 2 and counts["reach_wrong_m"] == 1
    least, most = scores.REACH
    assert metrics["reach_beyond_m"] == pytest.approx(1.1 - most, abs=0.01)
    assert metrics["reach_wrong_m"] == pytest.approx(0.5, abs=0.01)
    assert metrics["hit_wrist_m"] == pytest.approx(0.5, abs=1e-3)
    assert metrics["reach_outside_measured_teacher"] == 0
    # The teacher has the return alone. Beside it stands the same shot of the prediction.
    for name in ("reach_m", "reach_beyond_m", "hitter_is_nearest", "others_m"):
        assert counts[f"{name}_measured"] == counts[f"{name}_teacher"] == 1
        assert counts[name] == 2
    assert metrics["reach_m_measured"] == pytest.approx(1.1, abs=0.01)
    assert metrics["reach_m_teacher"] == pytest.approx(0.6, abs=0.01)
    assert [c["id"] for c in contacts if "reach_m" in c] == ["serve", "return"]
    close = measure(scene(reach=0.1))
    assert close["reach_beyond_m"] == pytest.approx(least - 0.1, abs=0.01)


def test_the_hitter_need_not_have_the_nearest_hand() -> None:
    found = measure(scene())
    assert (found["hitter_is_nearest"], found["others_in_reach"]) == (1, 0)
    assert found["others_m"] == found["others_m_teacher"] > 3
    # The partner of the one who serves stands at the ball, the hitter 2 m from it.
    wrong = scene(reach=2.0)
    wrong.pelvis[:, 0] = wrong.pelvis[:, 1] - [1.5, 0, 0]
    found = measure(wrong)
    assert found["hitter_is_nearest"] == found["others_in_reach"] == 0.5
    assert found["hitter_is_nearest_teacher"] == 1


def test_an_unknown_hand_stops_the_scoring() -> None:
    row = clip() | dict(disorder=[])
    row["events"][0]["hand"] = "unknown"
    with pytest.raises(ValueError, match="hand of every scored shot"):
        score_contacts(view(), row, scene(), scene())


def test_the_scoring_measures_with_the_values_of_the_training(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Conditions without these losses are scored with the same values."""
    monkeypatch.undo()  # the drag of the scoring itself
    cfg = load(CONDITIONS["e036-e"])
    events, physics = cfg.events, cfg.physics
    assert events is not None and physics is not None
    assert load(CONDITIONS["e036-d"]).events == events
    assert (events.drag, events.reach) == (scores.DRAG, scores.REACH)
    assert {name: getattr(events, name) for name in scores.SIDE} == scores.SIDE
    assert (physics.stride, physics.clear) == (scores.STRIDE, scores.CLEAR)
    assert physics.radius == scores.RADIUS
