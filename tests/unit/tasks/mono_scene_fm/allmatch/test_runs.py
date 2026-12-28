"""The runs on all matches, and what the model sees of an empty slot."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch

from src.tasks.mono_scene_fm.allmatch.data import Located
from src.tasks.mono_scene_fm.allmatch.placement import stay_on_disk
from src.tasks.mono_scene_fm.configuration.experiments import CONFIGS, experiments
from src.tasks.mono_scene_fm.models.state import noise
from src.tasks.mono_scene_fm.models.transformer import Velocity
from src.tasks.mono_scene_fm.skeleton.store import Skeleton
from src.tasks.mono_scene_fm.training.features import FeatureFile


def test_a_run_differs_from_its_recipe_in_the_data_and_its_length_only() -> None:
    configs = experiments()
    for name, recipe, seed in (
        ("e034-allmatch-b", "e033-b", 42),
        ("e034-allmatch-b-43", "e033-b-43", 43),
        ("e034-allmatch-c", "e033-ms", 42),
        ("e034-allmatch-c-43", "e033-ms-43", 43),
    ):
        ours, theirs = (configs[n].model_dump() for n in (name, recipe))
        assert ours["seed"] == seed and ours["allmatch_version"] == "allmatch-fm-v1"
        assert {
            k for k in ours.keys() | theirs.keys() if ours.get(k) != theirs.get(k)
        } == {
            "allmatch_version",
            "teacher_version",
            "updates",
            "checkpoint_every",
        }
        # The interval of E033 would repeat up to 2.5 hours after a stop.
        assert (ours["checkpoint_every"], theirs["checkpoint_every"]) == (2500, 10000)
    # Older checkpoints compare their configuration with one that lacks the new key.
    for name, cfg in configs.items():
        assert ("allmatch_version" in cfg.model_dump()) == name.startswith("e034")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda runs: runs.pop("e034-allmatch-c-43"), "only the listed E034 runs"),
        (lambda runs: runs["e034-allmatch-b"][3].update(updates=20000), "one number"),
        (
            lambda runs: runs["e034-allmatch-b"][3].update(checkpoint_every=5000),
            "one number of updates and interval",
        ),
        (
            lambda runs: runs["e033-b"][3].update(checkpoint_every=2500),
            "Unexpected Web, Meiji or other matches",
        ),
        (
            lambda runs: runs["e034-allmatch-b"][3].pop("allmatch_version"),
            "Unexpected Web, Meiji or other matches",
        ),
        (
            lambda runs: runs["e034-allmatch-c"][3].pop("detection_dropout"),
            "E034 c must hide",
        ),
        (
            lambda runs: runs["e034-allmatch-c"].__setitem__(0, "c"),
            "must be e033-ms on all matches",
        ),
        (lambda runs: runs["e033-b"][3].update(allmatch_version="allmatch-fm-v1"), ""),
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


@pytest.mark.parametrize(("workers", "in_ram"), [(1, 235), (2, 224)])
def test_the_plan_leaves_six_gigabytes_of_the_job_free(
    workers: int, in_ram: int
) -> None:
    """500 grids of 1 GB. A process needs 8 GB and three buffers, the producer 4 GB."""
    # Whole pages, and 1.3 kB less than 1 GB.
    file = FeatureFile(Path("x"), (244140, 2048), "0")
    grids = [Located(file, "v", local=i % 2 == 0) for i in range(500)]
    on_disk = stay_on_disk(grids, workers)
    assert len(on_disk) == 500 - in_ram
    assert in_ram + 4 + workers * (8 + 3) == 250  # of the 256 GB of the job
    # Those on the local disk come first, then the others in their order.
    assert on_disk == sorted([*range(0, 500, 2), *range(1, 500, 2)][: 500 - in_ram])


@torch.no_grad()
def test_an_empty_slot_is_not_an_undetected_player() -> None:
    cfg = experiments()["e034-allmatch-c"]
    spec = cfg.features[0].model_copy(update=dict(grid=(2, 3), dim=8))
    small = dict(width=16, layers=2, heads=2, features=(spec,))
    torch.manual_seed(0)
    model = Velocity(cfg.model_copy(update=small)).eval()
    # A fresh model gives zeros. Give the output layers something to tell apart.
    for parameter in model.parameters():
        parameter.add_(0.05 * torch.randn_like(parameter))
    frames = 5
    grid = torch.randn(3, 2, 3, 8)
    joints = torch.zeros(frames, 4, 17, 4)
    joints[:, [0, 2]] = torch.tensor([300.0, 200, 0.9, 1])  # nobody seen in 1 and 3
    camera = torch.tensor(
        [
            [600.0, 0, 384, 1, 0, 0, 0],
            [0, 600, 224, 0, 0, -1, 2],
            [0, 0, 1, 0, 1, 0, 20],
        ]
    )
    ball = torch.zeros(frames, 4)
    time = torch.tensor(0.5)

    def predict(slots: tuple[bool, ...] | None, shift: float) -> Any:
        pose = Skeleton(joints, camera)
        condition = model.condition(grid, frames, pose, ball, player_slots=slots)
        state = noise(frames, torch.Generator().manual_seed(1))
        state.players[:, [1, 3]] += shift
        state.static[[1, 3]] += shift
        return model(state, time, condition)

    empty, undetected = (True, False, True, False), (True,) * 4
    # What an empty slot holds reaches neither the ball nor the two players.
    a, b = predict(empty, 0), predict(empty, 9)
    assert torch.equal(a.ball, b.ball)
    assert torch.equal(a.players[:, [0, 2]], b.players[:, [0, 2]])
    # An undetected player is still somebody whose state counts.
    c, d = predict(undetected, 0), predict(undetected, 9)
    assert not torch.allclose(c.ball, d.ball)
    assert not torch.allclose(a.ball, c.ball)
    # Doubles take the path of E033, which knows no slots.
    e = predict(None, 0)
    assert torch.equal(c.ball, e.ball) and torch.equal(c.players, e.players)
