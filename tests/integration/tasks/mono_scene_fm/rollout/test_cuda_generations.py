"""The generations of the evaluation on a real GPU, where they are made."""

from dataclasses import replace
from functools import partial

import pytest
import torch

from src.tasks.mono_scene_fm.rollout.conditions import to_report
from src.tasks.mono_scene_fm.rollout.generations import generate, load, open_directory
from src.tasks.mono_scene_fm.rollout.sampler import sample
from src.tasks.mono_scene_fm.selfcorrect.objective import clip_of
from src.tasks.mono_scene_fm.selfcorrect.run import Parts
from tests.support.tasks.mono_scene_fm.rollout import (
    Film,
    MarkedRenderer,
    lively,
    tables,
    views,
)
from tests.support.tasks.mono_scene_fm.selfcorrect import (
    Sticks,
    example,
    film,
    statistics_of,
)

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
]
GPU = torch.device("cuda")
SAME = 1e-3  # metres and logits. Chosen before the first run on a GPU


def test_what_is_kept_is_what_each_condition_makes_alone(tmp_path):
    """Also with the peak of the memory of every step and of every drawing."""
    (view,) = views("val", (6,))
    view = replace(view, row=view.row | dict(file="a.npz"))
    network, stats = lively().to(GPU), statistics_of(example(5))
    conditions, renderer = to_report("step-before", (4, 8)), MarkedRenderer()
    parts = Parts(
        Sticks().to(GPU), renderer, partial(Film, device=GPU), lambda x: x, tables()
    )
    open_directory(tmp_path, {}, stats)
    sets = dict(match_001=[view])
    assert generate(network, stats, sets, parts, conditions, tmp_path)["made"] == 1
    record, kept = load(tmp_path, "match_001", "a.npz")
    assert all(n["step_peak"] > 0 for n in record["nodes"])
    assert sum("redraw_peak" in n for n in record["nodes"]) == 2
    for c in conditions:
        alone = sample(
            network,
            Sticks().to(GPU),
            clip_of(view, stats, GPU),
            6,
            0,
            drawing=c.drawn if c.visual else (),
            starts=c.drawn,
            rule=c.rule,
            redraw=renderer,
            film=lambda: film(6).to(GPU),
        )
        for i, step in zip(record["conditions"][c.name], alone.steps, strict=True):
            own = (*step.estimate, step.events.logits, step.feet)
            for a, b in zip((*kept[:3], kept.logits, kept.feet), own, strict=True):
                there = torch.from_numpy(a[i])
                torch.testing.assert_close(there, b.float(), rtol=0, atol=SAME)
