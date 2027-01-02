"""The settings of E038: what the issue has fixed, and that nothing trains before the
rest is chosen."""

import json
import math
from dataclasses import asdict, replace

import pytest
from pydantic import ValidationError

from src.tasks.mono_scene_fm.redraw.marks import LOOK
from src.tasks.mono_scene_fm.rollout.config import PILOT, Config, load
from src.tasks.mono_scene_fm.rollout.run import Learner
from src.tasks.mono_scene_fm.rollout.schedule import of_update
from src.tasks.mono_scene_fm.rollout.updater import body_rate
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


def test_the_pilot_is_the_first_part_of_the_run_at_an_even_rate():
    """The weights of the losses are measured with what it has learned."""
    run, pilot = load(), load(PILOT)
    other = {k for k, v in pilot.record().items() if run.record()[k] != v}
    assert other == {
        *("name", "updates", "tuned_learning_rate"),
        *("checkpoint_every", "validate_every"),
    }
    assert pilot.updates == 10_000 and pilot.checkpoint_every == 2500
    assert [body_rate(pilot, done) for done in (999, 1000, 9999)] == [2e-4] * 3
    for done in (0, 5000, 9999):
        assert of_update(pilot, done) == of_update(run, done)
        assert all(d.kind != "rollout" for d in of_update(pilot, done))
    # It may begin with open weights, and the run may not.
    still_open = dict(undecided=("nll_weight",))
    pilot.model_copy(update=still_open).require_decided()
    with pytest.raises(ValueError, match="not decided"):
        run.model_copy(update=still_open).require_decided()


def test_the_contacts_and_the_flight_are_those_of_e036():
    """All but the loss of the reach, which is another one, and all weights."""

    def scales(part):
        found = part.model_dump()
        return {k: v for k, v in found.items() if not k.endswith("_weight")}

    last, cfg = earlier(CONDITIONS["e036-e"]), load()
    assert last.events is not None and scales(cfg.physics) == scales(last.physics)
    before = scales(last.events)
    assert before.pop("reach_scale") and before.pop("one_side")
    assert scales(cfg.events) == before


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
    open_ones = "nll_weight", "events.event_weight", "player_weights"
    cfg = load().model_copy(update=dict(undecided=open_ones))
    parts = Parts(Sticks(), None, lambda rows: None, lambda x: x)
    root = tmp_path / "run"
    with pytest.raises(ValueError, match="cannot train, not decided: nll_weight"):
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
        (dict(undecided=("nll_wait",)), "setting: nll_wait"),
        (dict(undecided=("events.x",)), "events.x"),
        (dict(undecided=("visual", "visual")), "twice"),
        (dict(heads=8), "Expected 12 heads"),
        (dict(rollout_rise=(8, 8)), "begin and stay"),
        (dict(visual_after=20), "e038-rollout: 20 updates"),
        (dict(name="e038-pilot"), "e038-pilot: 20 updates"),
        (dict(name="e038-pilot", rollout_rise=(19, 30)), "e038-pilot: 20 updates"),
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
