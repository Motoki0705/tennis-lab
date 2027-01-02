"""The updates of a run: when the weights behind a drawing learn, how fast, and the log."""

import json
from dataclasses import replace
from functools import partial

import pytest
import torch

from src.tasks.mono_scene_fm.rollout.config import load
from src.tasks.mono_scene_fm.rollout.run import Learner
from src.tasks.mono_scene_fm.rollout.schedule import of_update
from src.tasks.mono_scene_fm.rollout.updater import (
    Updater,
    body_rate,
    parts_of,
    visual_rate,
)
from src.tasks.mono_scene_fm.selfcorrect.data import FLIPPED
from src.tasks.mono_scene_fm.selfcorrect.run import Condition, Parts, train
from src.tasks.mono_scene_fm.training.data import Dataset
from src.tasks.mono_scene_fm.training.saving import LOG
from src.utils.artifact_store import LocalArtifactStore
from tests.support.tasks.mono_scene_fm.rally import EveryClip
from tests.support.tasks.mono_scene_fm.rollout import (
    MarkedRenderer,
    decided,
    draw,
    lively,
    tiny,
)
from tests.support.tasks.mono_scene_fm.selfcorrect import (
    CPU,
    Sticks,
    example,
    film,
    names_behind,
    parameters,
    statistics_of,
)

VISUAL = ("change", "redrawn", "modulate_redrawn")


def updater(cfg, done=0) -> Updater:
    view = example(5)
    return Updater(
        lively(cfg),
        Sticks(),
        statistics_of(view),
        torch.Generator(CPU).manual_seed(0),
        MarkedRenderer(),
        EveryClip(),
        done,
    )


def test_the_rates():
    """Up in 1,000 updates, down to a tenth until the drawings begin, and even then. What
    is behind a drawing has its own rate from the first one that may be drawn."""
    cfg = load()
    body, visual = partial(body_rate, cfg), partial(visual_rate, cfg)
    assert body(0) == pytest.approx(2e-4 / 1000)
    assert body(999) == pytest.approx(2e-4)
    assert body(20_499) == pytest.approx(1.1e-4)  # in the middle of the cosine
    assert body(39_999) == pytest.approx(2e-5)
    assert body(40_000) == body(49_999) == pytest.approx(2e-5)
    assert visual(39_999) == 0
    assert visual(40_000) == visual(49_999) == pytest.approx(2e-4)


def test_every_weight_is_in_one_part_of_the_optimizer():
    network = lively()
    body, visual = (
        {k for group in part.groups.values() for k in group}
        for part in parts_of(network)
    )
    assert visual == names_behind(network, VISUAL)
    assert not body & visual and body | visual == set(dict(network.named_parameters()))


def test_what_only_a_drawing_reaches_stays_until_there_is_one():
    """Neither a step nor the weight decay. The states of the feet have no loss yet, so
    they stay as well."""
    run = updater(tiny(visual_after=3, warmup_updates=2), done=2)
    behind = names_behind(run.network, VISUAL)
    before = parameters(run.network)
    view, frames = example(5), lambda: film(5)
    row = run.step(view, frames, plan=[draw("first", 1), draw("rollout", 3)])
    after = parameters(run.network)
    assert all(torch.equal(before[k], after[k]) for k in behind)
    changed = {k for k in before if not torch.equal(before[k], after[k])}
    feet = {k for k in before if k.startswith("feet.")}
    assert len(feet) == 4 and changed == before.keys() - behind - feet
    assert row["visual_learning_rate"] == 0 and not row["redrawn"]
    row = run.step(view, frames, plan=[draw("rollout", 3, visual=True)])
    last = parameters(run.network)
    assert all(not torch.equal(after[k], last[k]) for k in behind)
    assert row["visual_learning_rate"] == pytest.approx(2e-4) and row["redrawn"]


def test_the_log_tells_the_kinds_the_places_and_the_calls():
    run = updater(tiny())
    plan = [
        draw("first", 1),
        draw("basic", 7, history=True),
        draw("rollout", 15),
        draw("rollout", 8, visual=True),
    ]
    row = run.step(example(5), lambda: film(5), plan=plan)
    assert row["kinds"] == dict(
        first=1, basic=1, rollout=2, basic_with_history=1, visual=1
    )
    # One earlier estimate and two heads. Then one for each, and one for the last.
    assert row["calls"] == dict(without_gradient=3, with_gradient=5, passes=3)
    assert row["draws"][3] == dict(kind="rollout", step=8, history=False, visual=True)
    assert row["targets"]["shots"] == 1
    json.dumps(row, allow_nan=False)


def views(split, lengths, mirrored=False):
    found = []
    for i, n in enumerate(lengths):
        e = example(n, seed=i + 50 * mirrored, name=f"{split}_{i}", split=split)
        row = dict(e.row, times=n) | ({FLIPPED: True} if mirrored else {})
        found.append(replace(e, row=row, features=e.features.bfloat16()))
    return found


class Film:
    def __init__(self, rows):
        self.lengths = [r["times"] for r in rows]
        self.totals: dict[str, float] = {}

    def __call__(self, order):
        return (film(self.lengths[step.view]) for step in order)


def test_a_run_goes_through_all_kinds_of_updates(tmp_path):
    """The loop is that of E035. Here are its draws, its network and its losses."""
    cfg = decided(tiny(visual=0.9, checkpoint_every=10, validate_every=10))
    data = Dataset(
        views("train", (5, 6)) + views("train", (5, 6), mirrored=True),
        views("val", (4,)),
        dict(version="v"),
        pinned=True,
        stats=statistics_of(example(5)),
    )
    renderer = MarkedRenderer()
    parts = Parts(
        Sticks(), renderer, Film, lambda x: pytest.fail("encoded"), EveryClip()
    )
    store = LocalArtifactStore(tmp_path / "run")
    (result,) = train(
        [Condition(cfg, parts, learner=Learner)], data, store, "0" * 40, CPU
    )
    lines = (tmp_path / "run" / LOG).read_text().splitlines()
    rows = [json.loads(line) for line in lines]
    assert [r["step"] for r in rows] == list(range(1, 21))
    for row in rows:
        plan = of_update(cfg, row["step"] - 1)
        assert row["draws"] == [
            dict(kind=d.kind, step=d.step, history=d.history, visual=d.visual)
            for d in plan
        ]
        assert row["kinds"]["rollout"] == 0 or row["step"] > 4
        assert row["kinds"]["visual"] == 0 or row["step"] > 14
    drawings = sum(r["kinds"]["visual"] for r in rows)
    assert len(renderer.scenes) == drawings > 0
    assert result["updates_with_drawing"] == sum(r["kinds"]["visual"] > 0 for r in rows)
    assert rows[9]["val"].keys() & {"basic/total", "rollout_1/total", "first/total"}
