from collections import Counter

import pytest

from src.tasks.mono_scene_fm.selfcorrect.geometry import cell
from src.tasks.mono_scene_fm.selfcorrect.schedule import (
    drawing_steps,
    draws,
    last_drawing,
    of_update,
)
from tests.support.tasks.mono_scene_fm.selfcorrect import tiny


@pytest.mark.parametrize(
    ("steps", "frequency", "expected"),
    [
        (16, "every-4", (4, 8, 12)),
        (16, "middle", (8,)),
        (16, "none", ()),
        (16, "every", tuple(range(1, 16))),
        (32, "every-4", (4, 8, 12, 16, 20, 24, 28)),
        (4, "every-4", ()),  # nothing is drawn after the last step
        (2, "middle", (1,)),
        (1, "middle", ()),
        (1, "every", ()),
        (16, "last", (15,)),
        (1, "last", ()),
    ],
)
def test_steps_that_are_drawn(steps, frequency, expected):
    assert drawing_steps(steps, frequency) == expected


def test_training_looks_back_to_the_drawing_that_the_sampler_made_last():
    cfg = tiny()
    # Step k begins at (k-1)/16. The drawings are those of steps 4, 8 and 12.
    began = {k: last_drawing((k - 1) / 16, cfg) for k in range(1, 17)}
    assert [began[k] for k in range(1, 5)] == [None] * 4
    assert {began[k] for k in range(5, 9)} == {3 / 16}
    assert {began[k] for k in range(9, 13)} == {7 / 16}
    assert {began[k] for k in range(13, 17)} == {11 / 16}
    assert last_drawing(0.2499, cfg) is None and last_drawing(0.999, cfg) == 11 / 16


def test_positions_are_as_coarse_as_agreed_in_every_step():
    pixels = [cell((k - 1) / 16) for k in range(1, 17)]
    assert pixels == [32] * 4 + [16] * 4 + [8] * 4 + [0] * 4


def test_shares_and_times_of_the_draws():
    cfg = tiny()
    found = [d for i in range(5000) for d in of_update(cfg, i)]
    count = Counter(d.kind for d in found)
    n = len(found)
    assert n == 20_000
    # Standard errors are below 0.0035.
    assert count["alone"] / n == pytest.approx(0.25, abs=0.012)
    assert count["projected"] / n == pytest.approx(0.60, abs=0.012)
    assert count["redrawn"] / n == pytest.approx(0.15, abs=0.012)
    assert {d.s for d in found if d.kind == "alone"} == {0.0}
    rest = [d for d in found if d.kind != "alone"]
    assert all(0 < d.s < 1 for d in rest)
    # Half uniform, half logit-normal: P(s < 1/4) = (0.25 + Phi(-ln 3)) / 2 = 0.193.
    below = {
        kind: sum(d.s < 0.25 for d in rest if d.kind == kind) / count[kind]
        for kind in ("projected", "redrawn")
    }
    assert below["projected"] == pytest.approx(0.193, abs=0.015)
    assert below["redrawn"] == pytest.approx(0.193, abs=0.025)
    # Stochastic depth: 10% in the last layer, a sixth of it in the first.
    left_out = [
        sum(v == 0 for d in found for v in d.first[layer]) / (4 * n)
        for layer in range(6)
    ]
    assert left_out[0] == pytest.approx(0.1 / 6, abs=0.004)
    assert left_out[5] == pytest.approx(0.1, abs=0.006)
    assert {v for d in found for v in d.second[5]} == {0.0, 1 / 0.9}


def test_draws_follow_from_the_update_alone():
    cfg = tiny()
    assert of_update(cfg, 17) == of_update(cfg, 17)
    assert of_update(cfg, 17) != of_update(cfg, 18)
    assert draws(cfg, "a") != draws(tiny(seed=43), "a")
    assert len({d.s for d in draws(cfg, "b") if d.kind != "alone"}) > 1
