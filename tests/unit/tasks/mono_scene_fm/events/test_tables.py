"""What the tables derive from the measured contacts."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pytest

from src.tasks.mono_scene_fm.events.tables import (
    between_contacts,
    shares,
    why_not,
    with_changes,
    with_hitters,
)


def test_changes_of_a_bounce() -> None:
    row = dict(kind="bounce", vx_before=0.0, vy_before=10.0, vz_before=-10.0)
    row |= dict(vx_after=0.0, vy_after=6.0, vz_after=8.0)
    shot = row | dict(kind="shot", vy_after=-10.0, vz_after=10.0)
    found = with_changes(pd.DataFrame([row, shot]))
    assert found.rebound[0] == pytest.approx(0.8) and np.isnan(found.rebound[1])
    assert found.level_ratio[0] == pytest.approx(0.6)
    assert found.falls_deg[0] == pytest.approx(45)
    assert found.change_mps[0] == pytest.approx(np.hypot(4, 18))
    # The ball goes back the way it came.
    assert found.turn_deg[1] == pytest.approx(180)


def test_the_nearest_wrist_is_unknown_without_the_others() -> None:
    shots = pd.DataFrame(
        dict(
            wrist_left_m=[1.5, 0.9, 0.5],
            wrist_right_m=[0.6, 1.1, 0.7],
            others_m=[2.0, 0.8, np.nan],
        )
    )
    found = with_hitters(shots)
    np.testing.assert_allclose(found.others_margin_m, [1.4, -0.1, np.nan])
    np.testing.assert_array_equal(found.nearest_is_hitter, [1.0, 0.0, np.nan])


def test_only_contacts_of_one_play_are_paired() -> None:
    events = [
        dict(frame=f, kind=k) for f, k in ((0, "shot"), (60, "bounce"), (900, "shot"))
    ]
    row = dict(match="m", players_per_side=1, events=events, flights=[[0, 60]])
    found = between_contacts({"c": row})
    assert found.pair.tolist() == ["shot→bounce"]
    assert found.seconds[0] == pytest.approx(60 * 1001 / 60000)


def test_shares_are_of_the_known_play_alone() -> None:
    # Ten seconds of play with contacts at 0 and 5 s. The second view begins later.
    row = dict(match="m", players_per_side=1, known=dict(shot=[[0, 600]]))
    row["events"] = [dict(frame=0), dict(frame=300)]
    row["views"] = dict(
        cam0=dict(cam0_frame=list(range(0, 1200, 2)), ball_estimated=[0, 1, 2, 500]),
        cam1=dict(cam0_frame=list(range(300, 1200, 2)), ball_estimated=[]),
    )
    nothing = row | dict(known=dict(shot=[]))
    quiet, guessed = shares({"c": row, "d": nothing})
    # Three stretches of 0.3 s are not quiet.
    assert quiet.quiet_share.tolist() == [pytest.approx(0.91, abs=5e-3)]
    assert guessed.estimated_share.tolist() == [pytest.approx(3 / 301), 0]


def test_the_first_reason_is_given() -> None:
    row = dict(flights=[[0, 60], [60, 90]])
    good: dict[str, Any] = dict(
        clip="c", kind="bounce", frame=60, before=True, after=True
    )
    good["wrist_right_m"] = np.nan
    reason = "too few measured frames on one side"
    assert why_not(good, dict(clips=[]), row) == ""
    assert why_not(good | dict(after=False), dict(clips=[]), row) == reason
    first = good | dict(frame=0, before=False)
    assert why_not(first, dict(clips=[]), row).startswith("first or last")
    assert why_not(good | dict(kind="shot"), dict(clips=[]), row).startswith("no pose")
    assert why_not(good, dict(clips=["c"]), row).startswith("2D points")
