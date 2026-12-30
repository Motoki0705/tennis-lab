"""What is measured on a rally whose truth is known, and the rules that choose values."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pytest
import torch

from src.tasks.mono_scene_fm.events.measure import (
    Clip,
    contact_rows,
    differences,
    fit_flight,
    of_arrays,
    usable,
)
from src.tasks.mono_scene_fm.events.values import (
    choose_clear,
    choose_lags,
    choose_positive,
    choose_reach,
    choose_sides,
    choose_sigma,
    choose_stride,
    choose_window,
    intervals,
    velocity_noise,
)
from src.tasks.mono_scene_fm.selfcorrect.contacts import of_view
from src.tasks.mono_scene_fm.selfcorrect.physics import at_contacts, physics_losses
from tests.support.tasks.mono_scene_fm.rally import (
    BOUNCE,
    DRAG,
    FIRST,
    KNOWN,
    RADIUS,
    RETURN,
    SECOND,
    clip,
    clock,
    fly,
    path,
    rally,
    settings,
)
from tests.support.tasks.mono_scene_fm.selfcorrect import CPU

NOTHING: dict[str, Any] = dict(clips=[], flights=[])


def row() -> dict[str, Any]:
    more = dict(frame_sigma=0.5, recorded_as="ai", stroke="groundstroke")
    table = clip() | dict(match="match_001", players_per_side=2, disorder=[])
    table["events"] = [e | more | dict(hitter_source="ai") for e in table["events"]]
    return table


def a_clip(copied: Any = NOTHING, **changes: Any) -> Clip:
    """The hitters stand still, with every joint at one place but the wrists."""
    body = np.zeros((100, 4, 22, 3))
    body[:, 2] = path([RETURN])[0] + [0, 0.7, 0]
    body[:, 2, 20, 1] -= 0.2  # the left wrist, 0.5 m from the ball
    body[:, 3] = body[:, 2] + [0, 2, 0]
    teacher = rally().teacher
    teacher = teacher | dict(
        ball_direct=np.ones(100, bool),
        player_slots=np.ones(4, bool),
        player_kp_3d=np.zeros((100, 4, 17, 3), np.float32),
        player_kp_3d_vis=np.zeros((100, 4, 17), bool),
        scale=np.ones(4, np.float32),
    )
    return of_arrays("a", row() | changes, teacher, copied, body)


def test_the_contacts_of_a_known_rally() -> None:
    serve, first, back, second = contact_rows(a_clip(), settings()[0])
    assert (serve["before"], serve["after"]) == (False, True)
    assert np.isnan(serve["gap_m"]) and np.isnan(serve["vz_before"])
    # The fit of a quarter of a second takes the drag from the slope at the contact.
    assert first["gap_m"] < 4e-3
    assert first["height_m"] == pytest.approx(RADIUS, abs=4e-3)
    assert -first["vz_after"] / first["vz_before"] == pytest.approx(BOUNCE, abs=1e-2)
    assert not second["after"]
    # The left hand holds the racket of the return, the other player stands behind.
    assert back["reach_m"] == pytest.approx(0.5, abs=5e-3)
    assert back["other_hand_m"] == pytest.approx(0.7, abs=5e-3)
    assert back["others_m"] == pytest.approx(2.5, abs=5e-3)
    assert "reach_triangulated_m" not in back
    # Two frames after the contact, and nothing of the serve, whose hitter is at 0.
    hand = np.array([*path([RETURN])[0]]) + [0, 0.5, 0]
    at = clock()[clock() > RETURN][1]
    assert back["reach_+2_m"] == pytest.approx(
        np.linalg.norm(path([at])[0] - hand), abs=1e-3
    )
    at = clock()[clock() < RETURN][-1]
    assert back["reach_-1_m"] == pytest.approx(
        np.linalg.norm(path([at])[0] - hand), abs=1e-3
    )


def test_differences_are_those_of_the_loss() -> None:
    events, physics = settings()
    found, e = a_clip(), rally()
    e.teacher["ball_3d"][40, 2] += 0.05  # a wrong frame within the first flight
    found.ball[40, 2] += 0.05
    for stride in (1, 2, 3):
        mine = differences(found, stride, DRAG)
        cfg = physics.model_copy(update=dict(stride=stride))
        seen = found.known._replace(estimated=())
        targets = of_view(seen, e, (0, 1, 2, 3), events, cfg, CPU)
        ball = torch.tensor(e.teacher["ball_3d"])
        loss = physics_losses(
            ball, ball, at_contacts(ball, targets, DRAG), targets, cfg, DRAG
        )["dynamics"]
        x = np.abs(mine["residual"][mine["near"] >= cfg.clear - 1e-4])
        x /= cfg.dynamics_scale
        huber = np.where(x <= 1, x**2 / 2, x - 0.5)
        assert x.max() > 0.9
        assert float(loss) == pytest.approx(huber.mean(), rel=1e-3)


def test_what_is_no_measurement_is_left_out() -> None:
    frames = np.arange(200.0)
    wrong = [dict(first=30.0, last=32.0, reason="kink")]
    drawn = dict(clips=["b"], flights=[dict(clip="a", first=RETURN)])
    use = usable(row() | dict(disorder=wrong), "a", frames, drawn)
    out = set(np.flatnonzero(~use))
    assert out == {30, 31, 32, *range(99, 161)}
    assert not usable(row(), "b", frames, drawn).any()
    # The velocity loses the wrong frames, but its target may be drawn.
    found = a_clip(drawn, disorder=wrong)
    assert set(clock()[found.counted & ~found.moving]) == {30, 32}
    # The contacts at both ends of the drawn flight have no ball from there.
    _, _, back, second = contact_rows(a_clip(drawn), settings()[0])
    assert (back["before"], back["after"], second["before"]) == (True, False, False)


def test_a_flight_gives_its_drag_and_its_spin() -> None:
    start, velocity = np.array([0, -11.0, 1.0]), np.array([2.0, 28.0, 5.0])
    ball = np.stack([fly(start, velocity, f / (60000 / 1001))[0] for f in range(50)])
    seen: Any = np.ones(50, bool)
    seen[20:23] = False
    params, residual = fit_flight(ball, seen, "drag") or pytest.fail("no fit")
    assert params[6] == pytest.approx(DRAG, abs=1e-5)
    np.testing.assert_allclose(params[3:6], velocity, atol=1e-3)
    assert np.isnan(residual[21]).all() and np.nanmax(np.abs(residual)) < 1e-4
    # One bad point does not move it, and topspin is not taken for drag.
    ball[10] += 0.3
    params, _ = fit_flight(ball, seen, "drag") or pytest.fail("no fit")
    assert params[6] == pytest.approx(DRAG, abs=2e-3)
    params, _ = fit_flight(ball, seen, "spin") or pytest.fail("no fit")
    assert np.linalg.norm(np.cross(params[7:], velocity)) < 0.5
    _, still = fit_flight(ball, seen, "gravity") or pytest.fail("no fit")
    assert np.nanmax(np.abs(still)) > 0.05


def test_times() -> None:
    # 95% of a Gaussian lies within 1.96 sigmas, and 1.18 of 40 ms are 47 ms.
    assert choose_sigma(np.full(9, 0.02)) == (0.04, pytest.approx(0.0392, abs=1e-4))
    assert choose_sigma(np.full(9, 0.026))[0] == 0.05
    with pytest.raises(ValueError, match="too much"):
        choose_sigma(np.full(9, 0.05))
    assert [choose_window(np.full(5, x)) for x in (2.0, 0.47, 0.1)] == [0.3, 0.2, 0.15]
    heat = np.r_[np.ones(10), np.zeros(90)]
    assert choose_positive(heat) == (9.0, 0.5)
    assert choose_positive(np.r_[1.0, np.zeros(999)])[0] == 20
    table = row() | dict(known=dict(shot=[[0, FIRST + 5], [FIRST + 6, KNOWN[1]]]))
    # The two bounces belong to different plays.
    assert not len(intervals([table])["bounce"])
    table["known"] = dict(shot=[KNOWN])
    apart = (SECOND - FIRST) * 1001 / 60000
    assert intervals([table])["bounce"] == pytest.approx([apart])


def test_the_longest_of_the_good_windows() -> None:
    gaps = {
        (0.0, 0.10): np.full(10, 0.0105),
        (0.0, 0.17): np.full(10, 0.0108),
        (0.0, 0.25): np.full(10, 0.02),
        (0.034, 0.10): np.r_[0.001, np.full(9, np.nan)],  # too few frames
    }
    best, rows = choose_sides(gaps)
    assert best == (0.0, 0.17)
    assert rows[-1]["median_m"] is None and rows[0]["contacts"] == 10


def test_the_reach_holds_every_common_stroke_and_no_shot_of_the_rule() -> None:
    def shots(stroke: str, low: float, high: float, n: int, source: str) -> Any:
        reach = np.linspace(low, high, n)
        return pd.DataFrame(dict(stroke=stroke, reach_m=reach, hitter_source=source))

    table = pd.concat(
        [
            shots("serve", 0.5, 0.7, 101, "singles"),
            shots("volley", 0.62, 0.82, 101, "ai"),
            shots("smash", 0.1, 2.0, 29, "ai"),  # too few
            shots("volley", 3.0, 4.0, 500, "rule"),
        ]
    )
    # 5% of the serves are below 0.51 m, and 5% of the volleys above 0.81 m.
    reach, found = choose_reach(table)
    assert reach == (0.5, 0.85) and found["volley"]["n"] == 101


def test_differences_far_from_contacts_with_little_noise() -> None:
    def flights(noise: float, times: int) -> dict[str, Any]:
        near = np.tile([0.01, 0.02, 0.04, 0.06, 0.08, 0.2], times)
        size = np.where(near < 0.034, 10, 1) * noise * np.ones((3, 6 * times))
        return dict(
            near=near,
            acceleration=size.T,
            flight=np.arange(6 * times),
            measured=np.ones(6 * times),
        )

    by_stride = {1: flights(8, 100), 2: flights(2, 80), 3: flights(1, 40)}
    # The widest one leaves too few times.
    stride, rows = choose_stride(by_stride, [2, 3, 4, 5], 0.034)
    assert (stride, [r["share"] for r in rows]) == (2, [1, 0.8, 0.4])
    clear, bins = choose_clear(by_stride[2])
    assert clear == 0.034 and bins[0]["over_quiet"] == pytest.approx(10)
    quiet, loud = np.full(9, 0.5), np.full(9, 2.0)
    assert choose_lags({1: quiet}, {1: 100, 2: 80, 3: 70}) == [1, 3]
    assert choose_lags({1: loud}, {1: 100, 2: 80, 3: 69}) == [2]


def test_noise_of_a_velocity_is_that_of_frames_of_30_hz() -> None:
    residual = np.zeros((8, 3))
    residual[3] = 0.01  # frame 5 of cam0, which no frame of 30 Hz is
    assert not velocity_noise([(2, residual)], 1).any()
    found = velocity_noise([(3, residual)], 1)
    assert np.abs(found).max() == pytest.approx(0.01 * 60000 / 1001 / 2)
