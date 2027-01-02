"""From measured gradients to the weights of the losses of E038."""

import pytest

from src.tasks.mono_scene_fm.rollout.config import load
from src.tasks.mono_scene_fm.rollout.weights import (
    GROUPS,
    LIMITS,
    by_loss,
    settings,
    weights,
)

NAMES = [name for group in GROUPS for name in group]


def row(**norms):
    """One draw whose basic losses pull with 2."""
    terms = {name: dict(norm=2 * norm) for name, norm in norms.items()}
    return dict(base=dict(norm=2.0), terms=terms)


def test_the_weights_follow_the_registered_rule():
    """Each of the five of a group gets 0.2 / 5 over all rows, and at most 0.3 in the
    hardest 5% of the rows where it is active."""
    usual = dict.fromkeys(NAMES, 1.0) | dict(nll=2.0, player_slide=20.0)
    rows = [row(**usual) for _ in range(40)]
    # Active in every second row, and with a tail.
    for i, r in enumerate(rows):
        if i % 2:
            del r["terms"]["bounce"]
        if i < 4:
            r["terms"]["contact"]["norm"] = 200.0
    start = dict.fromkeys(NAMES, 1.0) | dict(nll=10.0, player_pelvis=500.0)
    found = weights(rows, start)
    assert found.keys() == {"nll", *NAMES}
    for name in ("heatmap", "foot_state", "velocity", "player_turn"):
        assert found[name]["weight"] == 0.04, name
        assert found[name]["at_start"] == pytest.approx(0.04)
    assert found["bounce"]["weight"] == 0.08
    assert found["contact"]["weight"] == 0.003 and found["contact"]["capped"]
    assert found["player_slide"]["weight"] == 0.002
    # No loss begins with more than 2.
    assert found["player_pelvis"]["by_start"]
    assert found["player_pelvis"]["weight"] == 0.004
    # min(0.05 / P50, 0.30 / P95)
    assert found["nll"]["weight"] == 0.025
    assert found["nll"]["at_start"] == pytest.approx(0.25)


def test_no_weight_is_above_its_limit():
    rows = [row(nll=1.0, **dict.fromkeys(NAMES, 1e-5))] * 20
    found = weights(rows, dict.fromkeys((*NAMES, "nll"), 0.01))
    assert {name: found[name]["weight"] for name in NAMES} == LIMITS
    assert all(found[name]["at_limit"] for name in NAMES)
    # A slide of the feet that is never there has no weight that is larger than usual.
    rows = [row(nll=1.0, **dict.fromkeys(NAMES[:-1], 1.0))] * 20
    assert weights(rows, dict(nll=1.0))["player_slide"]["weight"] == 1.0


def test_the_settings_are_those_that_are_not_decided_yet():
    found = {name: dict(weight=0.5) for name in ("nll", *NAMES)}
    found["tte"] = dict(weight=0.25)
    named = settings(found)
    cfg = load()
    assert named.keys() == set(cfg.undecided)
    assert named["player_weights"].keys() == cfg.player_weights.model_dump().keys()
    # It counts within the loss of the contacts.
    assert named["events.tte_weight"] == 0.5 and named["events.event_weight"] == 0.5


def test_measurements_are_compared_where_a_loss_is_active():
    rows = [row(nll=1.0, reach=0.0), row(nll=3.0, reach=4.0), row(nll=2.0)]
    found = by_loss(rows)
    assert found["nll"] == pytest.approx(
        dict(draws=3, active=3, left_out=0, p50=2.0, p95=2.9)
    )
    assert found["reach"]["active"] == 1 and found["reach"]["p50"] == 4.0
