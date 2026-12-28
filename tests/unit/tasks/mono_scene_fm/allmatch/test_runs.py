"""The runs on all matches, and what the model sees of an empty slot."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
import torch
from pydantic import ValidationError

from src.tasks.mono_scene_fm.configuration.experiments import (
    CONFIGS,
    E034,
    experiments,
)
from src.tasks.mono_scene_fm.configuration.flow import FlowConfig
from src.tasks.mono_scene_fm.models.state import noise
from src.tasks.mono_scene_fm.models.transformer import Velocity
from src.tasks.mono_scene_fm.skeleton.store import Skeleton
from src.tasks.mono_scene_fm.training.runner import lr_factor


def test_the_run_differs_from_its_recipe_in_the_data_and_its_length_only() -> None:
    configs = experiments()
    assert [name for name in configs if name.startswith("e034")] == [E034]
    ours, theirs = (configs[n].model_dump() for n in (E034, "e005-vjepa-fm"))
    assert {k for k in ours.keys() | theirs.keys() if ours.get(k) != theirs.get(k)} == {
        "allmatch_version",
        "fk_weight",
        "updates",
        "checkpoint_every",
    }
    assert ours["fk_weight"] == 40 == configs["e029-vjepa-comb"].fk_weight
    # Nothing that reads a 2D detection or the camera.
    for key in (
        "skeleton",
        "ball_2d",
        "ball_feedback",
        "ball_ray",
        "detection_dropout",
    ):
        assert not ours.get(key)
    assert ours["feedback_limit"] is None and ours["visual"]
    assert ours["seed"] == 42 and ours["allmatch_version"] == "allmatch-fm-v1"
    # From the speed of the shared disk alone. E005 saw every example 170 times, not 78.
    assert ours["updates"] == 50000
    # The interval of E005 would repeat up to 7 hours after a stop.
    assert (ours["checkpoint_every"], theirs["checkpoint_every"]) == (2500, 10000)
    # Older checkpoints compare their configuration with one that lacks the new key.
    for name, cfg in configs.items():
        assert ("allmatch_version" in cfg.model_dump()) == (name == E034)


def test_the_learning_rate_ends_with_the_updates() -> None:
    cfg = experiments()[E034]
    assert (cfg.schedule, cfg.warmup_updates, cfg.updates) == ("cosine", 1000, 50000)
    # The factor of update N is that after N - 1 completed ones.
    factor = [lr_factor(cfg, n) for n in range(cfg.updates)]
    assert factor[:1000] == [(n + 1) / 1000 for n in range(1000)]
    assert factor[25499] == pytest.approx(0.5)  # halfway from 1,000 to 50,000
    assert factor[-1] == 0 < factor[-2] < 1e-8
    falls = factor[999:]
    assert all(b < a for a, b in zip(falls, falls[1:], strict=False))
    # Saved 20 times, the last time at the end, and validated 13 times.
    assert cfg.updates % cfg.checkpoint_every == 0


@pytest.mark.parametrize(
    ("change", "message"),
    [
        # Not even for comparison.
        (
            lambda runs: runs.update({f"{E034}-43": deepcopy(runs[E034])}),
            "All matches train only",
        ),
        (
            lambda runs: runs["e033-b"][3].update(allmatch_version="allmatch-fm-v1"),
            "Unexpected Web, Meiji or other matches",
        ),
        (
            lambda runs: runs[E034][3].pop("allmatch_version"),
            "Unexpected Web, Meiji or other matches",
        ),
        (
            lambda runs: runs["e033-b"][3].update(checkpoint_every=2500),
            "Unexpected Web, Meiji or other matches",
        ),
        (
            lambda runs: runs[E034][3].update(detection_dropout="m"),
            "must hide detections",
        ),
        (
            lambda runs: runs[E034][3].update(skeleton=True),
            "one V-JEPA stream alone",
        ),
        (
            lambda runs: runs[E034][3].update(fk_weight=20.0),
            "must be e005-vjepa-fm with FK on all matches",
        ),
        (
            lambda runs: runs[E034].__setitem__(2, 43),
            "must be e005-vjepa-fm with FK on all matches",
        ),
    ],
)
def test_other_mixtures_of_recipe_and_data_are_refused(
    change: Any, message: str, tmp_path: Path
) -> None:
    doc = json.loads((CONFIGS / "experiments.json").read_text())
    path = tmp_path / "experiments.json"
    path.write_text(json.dumps(doc))
    assert experiments(path).keys() == experiments().keys()
    change(doc["runs"])
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match=message):
        experiments(path)


@pytest.mark.parametrize(
    "change",
    [
        dict(skeleton=True),
        dict(skeleton=True, feedback_limit=4.0),
        dict(ball_2d=True),
        dict(skeleton=True, ball_2d=True),
        dict(skeleton=True, ball_2d=True, ball_feedback=True, feedback_limit=4.0),
        dict(ball_ray=True),
        dict(detection_dropout=0.1),
        dict(ball_version="m001-ball-a1024dp-v1"),
        dict(visual=False),
    ],
)
def test_no_2d_input_fits_into_the_run(change: dict[str, Any]) -> None:
    ours = experiments()[E034].model_dump()
    FlowConfig(**ours)
    with pytest.raises(ValidationError):
        FlowConfig(**ours | change)


@torch.no_grad()
def small_model() -> Velocity:
    cfg = experiments()[E034]
    spec = cfg.features[0].model_copy(update=dict(grid=(2, 3), dim=8))
    small = dict(width=16, layers=2, heads=2, features=(spec,))
    torch.manual_seed(0)
    model = Velocity(cfg.model_copy(update=small)).eval()
    # A fresh model gives zeros. Give the output layers something to tell apart.
    for parameter in model.parameters():
        parameter.add_(0.05 * torch.randn_like(parameter))
    return model


@torch.no_grad()
def test_what_an_empty_slot_holds_reaches_nobody() -> None:
    model = small_model()
    frames, grid, time = 5, torch.randn(3, 2, 3, 8), torch.tensor(0.5)

    def predict(slots: tuple[bool, ...] | None, shift: float) -> Any:
        condition = model.condition(grid, frames, player_slots=slots)
        state = noise(frames, torch.Generator().manual_seed(1))
        state.players[:, [1, 3]] += shift
        state.static[[1, 3]] += shift
        return model(state, time, condition)

    singles, doubles = (True, False, True, False), (True,) * 4
    a, b = predict(singles, 0), predict(singles, 9)
    assert torch.equal(a.ball, b.ball)
    assert torch.equal(a.players[:, [0, 2]], b.players[:, [0, 2]])
    # In doubles the partners count, and the model sees which of the two it is.
    c, d = predict(doubles, 0), predict(doubles, 9)
    assert not torch.allclose(c.ball, d.ball)
    assert not torch.allclose(a.ball, c.ball)
    # Doubles take the path of E005, which knows no slots.
    e = predict(None, 0)
    assert torch.equal(c.ball, e.ball) and torch.equal(c.players, e.players)


def test_the_model_refuses_what_it_was_not_trained_with() -> None:
    model = small_model()
    grid, frames = torch.randn(3, 2, 3, 8), 5
    pose = Skeleton(torch.zeros(frames, 4, 17, 4), torch.zeros(3, 7))
    with pytest.raises(ValueError, match="Skeleton and model settings"):
        model.condition(grid, frames, pose)
    with pytest.raises(ValueError, match="[Bb]all"):
        model.condition(grid, frames, None, torch.zeros(frames, 4))
