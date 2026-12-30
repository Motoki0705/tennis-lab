"""Which shots are drawn for a look, and where the 3D ball kinks without a contact."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.tasks.mono_scene_fm.events.native import kinks
from src.tasks.mono_scene_fm.events.tasks import sample, shares

FPS = 60000 / 1001


def test_small_groups_keep_three_shots_and_the_total_holds() -> None:
    found = shares({"large": 500, "middle": 80, "small": 12, "tiny": 2}, 60)
    # 50.5, 8.1, 1.2 and 0.2 in proportion. The largest group pays for the floor.
    assert found == {"large": 47, "middle": 8, "small": 3, "tiny": 2}
    with pytest.raises(ValueError, match="Fewer shots"):
        shares({"a": 3}, 4)


def test_the_draw_depends_on_the_seed_and_not_on_other_groups() -> None:
    shots = [dict(id=i, group="a") for i in range(40)]
    first = sample(shots, 5)
    assert first == sample(shots, 5)
    assert first != sample(shots, 5, seed=1)
    assert len({s["id"] for s in first}) == 5


def test_a_turn_of_the_ball_is_found_and_a_free_flight_is_not() -> None:
    t = np.arange(60) / FPS
    turn = 30
    ball = np.c_[2 * t, 20 * t, 3 + 4 * t - 4.905 * t**2]
    back = np.maximum(t - turn / FPS, 0)
    native: Any = SimpleNamespace(ball=ball, direct=np.ones(60, bool))
    assert kinks(native, 0, 59) == []
    native.ball = ball - np.outer(back, (0, 32, 0))
    (found,) = kinks(native, 0, 59)
    assert found.frame == turn
    assert found.change == pytest.approx(32, rel=1e-6)
