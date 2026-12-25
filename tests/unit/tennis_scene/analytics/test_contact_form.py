"""Contact form v1: the ball relative to the hips and the hips' motion at the fitted contact time."""

from __future__ import annotations

from typing import Any

import pytest

from src.tennis_scene.analytics.contact_form import (
    contact_form,
    hip_speed_missing_reason,
)
from src.tennis_scene.analytics.statistics_attribution import Row

FPS = 60.0
FRAME = 100
CONTACT_FRAME = 101.5
BALL = (3.1, -10.4, 0.85)


def _geometry(ball: tuple[float, float, float] = BALL, reason: str | None = None) -> Row:
    held = reason is not None
    return {"quality_json": {"contact": {
        "fit_missing_reason": reason, "time_s": None if held else CONTACT_FRAME / FPS,
        "position_xyz_m": None if held else list(ball),
    }}}


def _hips(end: int = -1, start: int = 76, stop: int = 113) -> dict[str, Any]:
    """Hips 0.24 m apart whose midpoint is at (2.5, 11 * end, 0.9) at the contact.

    The midpoint moves 0.6 m/s along +x and 1.5 m/s towards the net and accelerates.
    """
    positions = []
    for frame in range(start, stop):
        t = (frame - CONTACT_FRAME) / FPS
        x, y = 2.5 + 0.6 * t + 4.0 * t * t, end * (11.0 - 1.5 * t - 3.0 * t * t)
        positions += [[x - 0.12, y, 0.95], [x + 0.12, y, 0.85]]
    return {"start_frame": start, "positions": positions}


def test_measures_come_from_the_fitted_contact_not_the_annotated_frame() -> None:
    form, reason = contact_form(_geometry(), _hips(), FRAME, FPS)
    assert reason is None and form is not None
    assert form.offset_s == pytest.approx(1.5 / FPS)
    assert form.hip == pytest.approx((2.5, -11.0, 0.9))
    assert (form.height_m, form.front_m, form.side_m) == pytest.approx((0.85, 0.6, 0.6))
    assert form.velocity == pytest.approx((0.6, 1.5))
    assert form.speed_mps == pytest.approx((0.6**2 + 1.5**2) ** 0.5)
    assert form.forward_speed_mps == pytest.approx(1.5)


def test_the_same_form_measures_the_same_from_the_far_end() -> None:
    far, _ = contact_form(_geometry((3.1, 10.4, 0.85)), _hips(end=1), FRAME, FPS)
    assert far is not None
    # The ball is still 0.6 m closer to the net, and the hips still move towards it.
    assert (far.front_m, far.side_m, far.forward_speed_mps) == pytest.approx((0.6, 0.6, 1.5))
    assert far.velocity == pytest.approx((0.6, -1.5))
    behind, _ = contact_form(_geometry((1.9, 11.3, 0.85)), _hips(end=1), FRAME, FPS)
    assert behind is not None
    assert (behind.front_m, behind.side_m) == pytest.approx((-0.3, 0.6))


@pytest.mark.parametrize(
    ("geometry", "reason"),
    [
        (None, "shot_geometry_missing"),
        # Geometry before v6 records the annotated frame's position without a contact fit.
        ({"quality_json": {"contact": {"time_s": 1.6, "position_xyz_m": list(BALL)}}}, "contact_fit_not_generated"),
        (_geometry(reason="trajectory_residual_too_large"), "trajectory_residual_too_large"),
        (_geometry((3.1, -10.4, -0.01)), "contact_below_ground"),
    ],
)
def test_a_contact_without_an_accepted_fit_is_held(geometry: Row | None, reason: str) -> None:
    assert contact_form(geometry, _hips(), FRAME, FPS) == (None, reason)


def test_only_serves_withhold_the_hip_speed() -> None:
    assert {stroke for stroke in ("forehand", "smash", "volley_center", "serve_overhead", "serve_underhand", None)
            if hip_speed_missing_reason(stroke) is not None} == {"serve_overhead", "serve_underhand"}


@pytest.mark.parametrize(("missing", "held"), [(2, False), (3, True)])
def test_eighty_percent_of_the_hip_window_is_enough(missing: int, held: bool) -> None:
    hips = _hips()
    # The window of +-0.1 s around frame 101.5 holds the 12 frames 96 to 107.
    for frame in (96, 101, 107)[:missing]:
        hips["positions"][2 * (frame - hips["start_frame"]) + 1] = None
    form, reason = contact_form(_geometry(), hips, FRAME, FPS)
    assert (form is None, reason) == (held, "hip_window_incomplete" if held else None)
    if form is not None:
        assert form.hip == pytest.approx((2.5, -11.0, 0.9))


@pytest.mark.parametrize(("start", "stop", "held"), [(98, 113, False), (99, 113, True), (76, 106, False), (76, 105, True)])
def test_frames_outside_the_skeleton_window_count_as_missing(start: int, stop: int, held: bool) -> None:
    form, reason = contact_form(_geometry(), _hips(start=start, stop=stop), FRAME, FPS)
    assert (form is None, reason) == (held, "hip_window_incomplete" if held else None)
