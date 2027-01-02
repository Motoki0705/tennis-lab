"""Generations that share their steps, and a job that goes on after an early end."""

from dataclasses import replace
from functools import partial

import numpy as np
import pytest
import torch

from src.tasks.mono_scene_fm.models.state import Scene
from src.tasks.mono_scene_fm.rollout.conditions import to_choose, to_report, tree
from src.tasks.mono_scene_fm.rollout.generations import (
    STATISTICS,
    Kept,
    generate,
    load,
    open_directory,
    record_of,
    statistics_in,
    walk,
)
from src.tasks.mono_scene_fm.rollout.sampler import Displacements, Steps, sample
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
    CPU,
    SINGLES,
    Sticks,
    example,
    film,
    statistics_of,
)

RULE: Displacements = "step-before"


@pytest.mark.parametrize("rule", ["step-before", "last-start"])
def test_a_shared_step_is_the_one_that_each_would_have_made(rule):
    view = example(6, SINGLES)
    clip = clip_of(view, statistics_of(view), CPU)
    network, renderer = lively(), MarkedRenderer()
    conditions = to_choose(16, rule)
    nodes, paths = tree(conditions, 16)
    steps = Steps(network, Sticks(), clip, 6, renderer, lambda: film(6))
    found = [step for step, _ in walk(steps, nodes, CPU)]
    assert len(renderer.scenes) == steps.passes.calls["drawings"] == 34
    chosen = [c for c in conditions if c.drawn in ((), (4,), (4, 8, 12))]
    assert len(chosen) == 7
    for c in chosen:
        alone = sample(
            network,
            Sticks(),
            clip,
            6,
            0,
            drawing=c.drawn if c.visual else (),
            starts=c.drawn,
            rule=c.rule,
            redraw=renderer,
            film=lambda: film(6),
        )
        for i, step in zip(paths[c.name], alone.steps, strict=True):
            assert found[i].number == step.number and found[i].read == step.read
            for a, b in zip(found[i].estimate, step.estimate, strict=True):
                assert torch.equal(a, b)
            assert torch.equal(found[i].log_variance, step.log_variance)
            assert torch.equal(found[i].events.logits, step.events.logits)
            assert torch.equal(found[i].feet, step.feet)


def parts(renderer):
    def encoded(x):
        raise AssertionError("encoded")

    return Parts(Sticks(), renderer, partial(Film, device=CPU), encoded, tables())


def filed(split, lengths):
    return [
        replace(e, row=e.row | dict(file=f"{e.row['clip']}-{e.row['camera']}.npz"))
        for e in views(split, lengths)
    ]


def run(place, renderer, conditions, identity=None, lengths=(4, 6, 5)):
    network, stats = lively(), statistics_of(example(5))
    open_directory(place, identity or dict(of="this"), stats)
    sets = dict(match_001=filed("val", lengths))
    return generate(network, stats, sets, parts(renderer), conditions, place)


class Ends(MarkedRenderer):
    """Like a job that is stopped within its second view."""

    def __call__(self, scene, *args, **options):
        if len(scene.ball) == 5:
            raise KeyboardInterrupt
        return super().__call__(scene, *args, **options)


def test_what_is_kept_of_a_view(tmp_path):
    conditions = to_report(RULE, (4, 8))
    assert run(tmp_path, MarkedRenderer(), conditions)["made"] == 3
    record, kept = load(tmp_path, "match_001", "val_1-cam0.npz")
    nodes, paths = tree(conditions, 16)
    assert record["conditions"] == paths and len(record["nodes"]) == len(nodes)
    assert record["slots"] == [True] * 4 and record["frames"] == 6
    shape = len(nodes), 6
    assert kept.ball.shape == (*shape, 3) and kept.feet.shape == (*shape, 4, 2, 3)
    assert all(np.isfinite(x).all() for x in kept)
    drawn = [i for i, n in enumerate(record["nodes"]) if "redraw_seconds" in n]
    assert len(drawn) == 2 and all(n["step_seconds"] > 0 for n in record["nodes"])
    # The same numbers as those of the sampler.
    view = views("val", (4, 6, 5))[1]
    stats = statistics_of(example(5))
    alone = sample(
        lively(),
        Sticks(),
        clip_of(view, stats, CPU),
        6,
        0,
        drawing=(),
        starts=(),
        rule=RULE,
    )
    last = paths[conditions[1].name][-1]
    scenes = kept.scenes()
    for a, b in zip(scenes, alone.scene, strict=True):
        torch.testing.assert_close(a[last], b, atol=1e-5, rtol=1e-5)
    saved = statistics_in(tmp_path)
    for a, b in zip((*saved.mean, *saved.std), (*stats.mean, *stats.std), strict=True):
        assert torch.equal(a, b)


def test_a_job_goes_on_where_the_last_one_has_ended(tmp_path):
    conditions = to_report(RULE, (3,))
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path / "a", Ends(), conditions)
    # The longest view comes first.
    files = [f"val_{i}-cam0.npz" for i in range(3)]
    done = [record_of(tmp_path / "a", "match_001", f) is not None for f in files]
    assert done == [False, True, False]
    before = (tmp_path / "a/match_001" / files[1]).stat().st_mtime_ns
    assert run(tmp_path / "a", MarkedRenderer(), conditions)["made"] == 2
    assert (tmp_path / "a/match_001" / files[1]).stat().st_mtime_ns == before
    assert run(tmp_path / "a", MarkedRenderer(), conditions)["made"] == 0
    run(tmp_path / "b", MarkedRenderer(), conditions)
    for file in files:
        a, b = (load(tmp_path / x, "match_001", file) for x in "ab")
        assert all(np.array_equal(x, y) for x, y in zip(a[1], b[1], strict=True))
        assert a[0]["sha256"] == b[0]["sha256"]


def test_nothing_is_mixed_or_read_half(tmp_path):
    conditions = to_report(RULE, (3,))
    run(tmp_path, MarkedRenderer(), conditions)
    with pytest.raises(ValueError, match="something else"):
        run(tmp_path, MarkedRenderer(), conditions, identity=dict(of="that"))
    path = tmp_path / "match_001/val_0-cam0.npz"
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 1
    path.write_bytes(data)
    with pytest.raises(ValueError, match="not the file"):
        load(tmp_path, "match_001", path.name)
    path.write_bytes(data[:-1])
    with pytest.raises(ValueError, match="not the file"):
        record_of(tmp_path, "match_001", path.name)
    with pytest.raises(FileNotFoundError):
        load(tmp_path, "match_001", "val_9-cam0.npz")
    (tmp_path / "new").mkdir()
    (tmp_path / "new/left").write_text("")
    with pytest.raises(ValueError, match="nothing tells"):
        open_directory(tmp_path / "new", {}, statistics_of(example(5)))
    (tmp_path / "new/left").unlink()
    (tmp_path / "new" / STATISTICS).write_text("of a job that was stopped")
    open_directory(tmp_path / "new", {}, statistics_of(example(5)))
    statistics_in(tmp_path / "new")


def test_training_views_are_never_generated(tmp_path):
    network, stats = lively(), statistics_of(example(5))
    open_directory(tmp_path, {}, stats)
    with pytest.raises(ValueError, match="train nothing"):
        sets = dict(match_001=filed("train", (4,)))
        generate(
            network,
            stats,
            sets,
            parts(MarkedRenderer()),
            to_report(RULE, (3,)),
            tmp_path,
        )


def test_half_precision_is_enough_for_how_sure_a_step_is():
    kept = Kept.empty(1, 2, 1)
    values = np.linspace(-4.16, 4.16, kept.log_variance[0].size)
    kept.log_variance[0] = values.reshape(kept.log_variance[0].shape)
    assert np.abs(kept.log_variance[0].ravel() - values).max() < 2e-3
    assert isinstance(kept.scenes(), Scene)
