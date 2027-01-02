"""The settings of E038: what the issue has fixed, and that nothing trains before the
rest is chosen."""

import math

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
    cfg = load()
    assert (cfg.steps, cfg.updates, cfg.grids) == (16, 50_000, "Q1")
    assert (cfg.first, cfg.rollout, cfg.rollout_rise) == (0.1, 0.5, (20_000, 40_000))
    assert cfg.visual_after == 40_000 and cfg.redraw_layers == (2, 4, 6)
    # A standard deviation of 2 to 128 pixels, and of 1/8 to 8 m.
    assert (cfg.nll_pixels, cfg.nll_metres) == (16, 1)
    deviations = [math.exp(x / 2) for x in cfg.log_variance]
    assert deviations == pytest.approx([1 / 8, 8])
    assert cfg.spread_init_std == 1e-4


def test_the_contacts_and_the_flight_are_those_of_e036():
    last = earlier(CONDITIONS["e036-e"])
    assert (load().events, load().physics) == (last.events, last.physics)


def test_the_marks_are_those_that_the_drawing_has():
    assert load().marks == LOOK.shape


def test_no_training_begins_with_open_values(tmp_path):
    cfg = load()
    for name in ("nll_weight", "visual", "rope_periods", "foot_states", "schedule"):
        assert any(name in names for names in cfg.undecided.values())
    parts = Parts(Sticks(), None, None, None)
    root = tmp_path / "run"
    with pytest.raises(ValueError, match="cannot train, not decided: 1_likelihood"):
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
        (dict(undecided={"1_likelihood": ("nll_wait",)}), "no setting: nll_wait"),
        (dict(undecided={"5_contacts_and_physics": ("events.x",)}), "events.x"),
        (dict(undecided={"2_history": ("visual", "visual")}), "twice"),
        (dict(undecided={"6_more": ("visual",)}), "undecided"),
        (dict(heads=8), "Expected 12 heads"),
        (dict(basic_steps=(1, 16)), "kind of its own"),
        (dict(rollout_steps=(1, 16)), "no step is last"),
        (dict(rope_periods=(96.0, 2.0)), "shortest period"),
        (dict(visual_after=18), "No updates with a drawing"),
        (dict(largest_variance=1.0), "greater than 1"),
        (dict(foot_states={}), "foot_states"),
    ],
)
def test_settings_that_cannot_be(changes, message):
    with pytest.raises(ValidationError, match=message):
        Config.model_validate(tiny().model_dump() | changes)
