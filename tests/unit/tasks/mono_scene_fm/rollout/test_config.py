"""The settings of E038: what the issue has fixed, and that nothing trains before the
rest is chosen."""

import json
import math
from dataclasses import asdict, replace

import pytest
from pydantic import ValidationError

from src.tasks.mono_scene_fm.redraw.marks import LOOK
from src.tasks.mono_scene_fm.rollout.config import Config, load
from src.tasks.mono_scene_fm.rollout.run import Learner
from src.tasks.mono_scene_fm.selfcorrect.config import CONDITIONS
from src.tasks.mono_scene_fm.selfcorrect.config import load as earlier
from src.tasks.mono_scene_fm.selfcorrect.run import Condition, Parts, train
from src.tasks.mono_scene_fm.training.data import Dataset
from src.utils.artifact_store import LocalArtifactStore
from tests.support.tasks.mono_scene_fm.rollout import decided, tiny
from tests.support.tasks.mono_scene_fm.selfcorrect import CPU, Sticks


def test_what_the_issue_has_fixed():
    """#5081 §3.3 to §3.5, as of 2027-01-03 01:23."""
    cfg = load()
    assert (cfg.steps, cfg.updates, cfg.grids) == (16, 50_000, "Q1")
    assert (cfg.first, cfg.rollout, cfg.rollout_rise) == (0.1, 1.0, (20_000, 40_000))
    assert cfg.basic_history == 0.5 and cfg.visual == 1 / 3
    assert cfg.visual_after == 40_000 and cfg.redraw_layers == (2, 4, 6)
    assert cfg.image_rope_base == 10_000
    assert cfg.geometry_gate == cfg.visual_gate == 0.1
    assert (cfg.tuned_learning_rate, cfg.visual_learning_rate) == (2e-5, 2e-4)
    # A standard deviation of 2 to 128 pixels, and of 1/8 to 8 m.
    assert (cfg.nll_pixels, cfg.nll_metres) == (16, 1)
    deviations = [math.exp(x / 2) for x in cfg.log_variance]
    assert deviations == pytest.approx([1 / 8, 8])
    assert cfg.spread_init_std == 1e-4
    events = cfg.events
    assert (events.sigma, events.tte_window, events.tte_scale) == (0.04, 0.3, 0.1)
    assert events.reach == (0.35, 0.9)


def test_the_contacts_and_the_flight_are_those_of_e036():
    """All but the loss of the reach, which is another one."""
    last, cfg = earlier(CONDITIONS["e036-e"]), load()
    assert last.events is not None and cfg.physics == last.physics
    before = last.events.model_dump()
    assert before.pop("reach_scale") and before.pop("one_side")
    assert cfg.events.model_dump() == before


def test_the_distances_that_were_measured_on_the_training_views():
    """See the decisions of #5081: metres, metres per second, and their change."""
    found = load().players
    assert (found.reach_delta, found.reach_wrist_gap, found.reach_ball_gap) == (
        *(0.05, 0.15, 0.30),
    )
    assert (found.pelvis_scale, found.turn_scale, found.turn_change_scale) == (
        *(0.5, 2.3, 75),
    )
    assert (found.floor_allowance, found.floor_scale, found.slide_scale) == (
        *(0.03, 0.03, 0.2),
    )


def test_the_look_of_a_drawing_is_recorded_from_what_draws_it(monkeypatch):
    found = load().record()["drawing_look"]
    assert found.keys() == asdict(LOOK).keys() and found["shape"] == LOOK.shape
    assert json.loads(json.dumps(found)) == found
    changed = replace(LOOK, opacity=50)
    monkeypatch.setattr("src.tasks.mono_scene_fm.rollout.config.LOOK", changed)
    assert load().record()["drawing_look"] == found | dict(opacity=50)


def test_no_training_begins_with_open_values(tmp_path):
    cfg = load()
    for name in (
        *("nll_weight", "events.event_weight", "physics.floor_weight"),
        *("feet.state_weight", "player_weights", "events.reach_weight"),
        "feet.table_sha256",
    ):
        assert any(name in names for names in cfg.undecided.values())
    parts = Parts(Sticks(), None, lambda rows: None, lambda x: x)
    root = tmp_path / "run"
    with pytest.raises(ValueError, match="no table of the feet has been chosen"):
        train(
            [Condition(cfg, parts, learner=Learner)],
            Dataset([], [], {}),
            LocalArtifactStore(root),
            "0" * 40,
            CPU,
        )
    assert not root.exists()
    decided(tiny()).require_decided()
    still_open = decided(tiny()).model_copy(update=dict(undecided=cfg.undecided))
    with pytest.raises(ValueError, match="cannot train, not decided: weights_of"):
        still_open.require_decided()


@pytest.mark.parametrize(
    "changes, message",
    [
        (dict(undecided={"weights_of_losses": ("nll_wait",)}), "setting: nll_wait"),
        (dict(undecided={"weights_of_losses": ("events.x",)}), "events.x"),
        (dict(undecided={"weights_of_losses": ("visual", "visual")}), "twice"),
        (dict(undecided={"6_more": ("visual",)}), "undecided"),
        (dict(heads=8), "Expected 12 heads"),
        (dict(rollout_rise=(8, 8)), "begin and stay"),
        (dict(visual_after=20), "drawings at some time after it"),
        (dict(visual_after=2), "drawings at some time after it"),
        (dict(tuned_learning_rate=3e-4), "not faster"),
        (dict(largest_variance=1.0), "greater than 1"),
        (dict(rollout=1.1), "less than or equal to 1"),
        (dict(feet={}), "feet.table_sha256"),
        (dict(player_weights=dict(hop=1.0)), "player_weights.hop"),
    ],
)
def test_settings_that_cannot_be(changes, message):
    with pytest.raises(ValidationError, match=message):
        Config.model_validate(tiny().model_dump() | changes)
