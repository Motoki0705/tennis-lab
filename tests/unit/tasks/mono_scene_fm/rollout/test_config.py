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
    """#5081 §3.3 to §3.5, as of 2027-01-03 00:58."""
    cfg = load()
    assert (cfg.steps, cfg.updates, cfg.grids) == (16, 50_000, "Q1")
    assert (cfg.first, cfg.rollout, cfg.rollout_rise) == (0.1, 0.5, (20_000, 40_000))
    assert cfg.basic_history == 0.5 and cfg.visual == 2 / 3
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


def test_the_contacts_and_the_flight_are_those_of_e036_for_now():
    last = earlier(CONDITIONS["e036-e"])
    assert (load().events, load().physics) == (last.events, last.physics)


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
        *("nll_weight", "nll_mean", "events.event_weight", "physics.floor_weight"),
        *("foot_states", "player_physics", "drawing_look", "schedule"),
    ):
        assert any(name in names for names in cfg.undecided.values())
    parts = Parts(Sticks(), None, None, None)
    root = tmp_path / "run"
    with pytest.raises(ValueError, match="cannot train, not decided: 1_weights"):
        train(
            [Condition(cfg, parts, learner=Learner)],
            Dataset([], [], {}),
            LocalArtifactStore(root),
            "0" * 40,
            CPU,
        )
    assert not root.exists()
    decided(tiny()).require_decided()


@pytest.mark.parametrize(
    "changes, message",
    [
        (dict(undecided={"2_teachers": ("nll_wait",)}), "no setting: nll_wait"),
        (dict(undecided={"2_teachers": ("events.x",)}), "events.x"),
        (dict(undecided={"2_teachers": ("visual", "visual")}), "twice"),
        (dict(undecided={"6_more": ("visual",)}), "undecided"),
        (dict(heads=8), "Expected 12 heads"),
        (dict(rollout_rise=(8, 8)), "begin and stay"),
        (dict(visual_after=20), "drawings at some time after it"),
        (dict(visual_after=2), "drawings at some time after it"),
        (dict(tuned_learning_rate=3e-4), "not faster"),
        (dict(largest_variance=1.0), "greater than 1"),
        (dict(foot_states={}), "foot_states"),
    ],
)
def test_settings_that_cannot_be(changes, message):
    with pytest.raises(ValidationError, match=message):
        Config.model_validate(tiny().model_dump() | changes)
