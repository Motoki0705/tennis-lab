"""The steps of the sampler, beside those that the training takes."""

import pytest
import torch

from src.tasks.mono_scene_fm.models.state import Scene
from src.tasks.mono_scene_fm.rollout.sampler import sample
from src.tasks.mono_scene_fm.rollout.uncertainty import bounded
from src.tasks.mono_scene_fm.selfcorrect.objective import clip_of, noise
from tests.support.tasks.mono_scene_fm.rollout import (
    MarkedRenderer,
    draw,
    lively,
    one_update,
    watch,
)
from tests.support.tasks.mono_scene_fm.selfcorrect import (
    CPU,
    SINGLES,
    Sticks,
    example,
    film,
    statistics_of,
)

VIEW = example(7)


def generate(network, drawing=(), starts=(), view=VIEW, renderer=None, seed=0):
    return sample(
        network,
        Sticks(),
        clip_of(view, statistics_of(view), CPU),
        view.frames,
        seed,
        drawing=drawing,
        starts=starts,
        redraw=renderer or MarkedRenderer(),
        film=lambda: film(view.frames),
    )


def test_sixteen_steps_of_euler_from_pure_noise():
    network = lively()
    calls = watch(network)
    found = generate(network)
    assert len(calls) == 16 and not any(x.regularized for x in calls)
    assert [float(x.s) * 16 for x in calls] == list(range(16))
    state = noise(1, 7, 4, torch.Generator(CPU).manual_seed(0))
    for x in calls:
        for a, b in zip(state, x.state, strict=True):
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
        state = Scene(
            *(a + v / 16 for a, v in zip(state, x.found.velocity, strict=True))
        )
    stats = clip_of(VIEW, statistics_of(VIEW), CPU).stats
    end = stats.decode(state)
    torch.testing.assert_close(found.scene.ball, end.ball[0], atol=1e-4, rtol=1e-4)
    # The path ends where its last step has seen the end.
    torch.testing.assert_close(
        found.scene.players, found.steps[-1].estimate.players, atol=1e-4, rtol=1e-4
    )
    assert found.calls == dict(forward_states=16, forward_passes=16)


def test_every_step_tells_its_estimate_and_how_sure_it_is():
    network = lively()
    calls = watch(network)
    view = example(6, SINGLES)
    found = generate(network, view=view)
    clip = clip_of(view, statistics_of(view), CPU)
    assert [x.number for x in found.steps] == list(range(1, 17))
    for step, call in zip(found.steps, calls, strict=True):
        assert step.place.shape == (6, 45, 3) and step.projected.shape == (6, 45)
        torch.testing.assert_close(
            step.estimate.ball, clip.stats.decode(call.clean).ball[0]
        )
        # The camera looks along +Y from Y = -20.
        torch.testing.assert_close(step.place[:, 0, 2], step.estimate.ball[:, 1] + 20)
        torch.testing.assert_close(
            step.log_variance, bounded(call.found.spread[0], network.cfg.log_variance)
        )
        assert torch.equal(step.events.logits, call.found.events.logits[0])


def test_a_drawing_is_read_in_the_next_step_alone():
    network, renderer = lively(), MarkedRenderer()
    calls = watch(network)
    found = generate(network, drawing=(1, 8, 15), renderer=renderer)
    assert [x.number for x in found.steps if x.draws] == [1, 8, 15]
    assert [i + 1 for i, x in enumerate(calls) if x.redrawn] == [2, 9, 16]
    assert [x.number for x in found.steps if x.redrawn] == [2, 9, 16]
    assert [x.read for x in found.steps] == [False] + 15 * [True]
    for scene, number in zip(renderer.scenes, (1, 8, 15), strict=True):
        torch.testing.assert_close(scene.ball, found.steps[number - 1].estimate.ball)
    logits = found.steps[7].events.logits
    torch.testing.assert_close(renderer.marks[1].event, logits.sigmoid())
    assert found.calls["drawings"] == 3


def test_the_displacements_begin_at_the_last_start_drawn_or_not():
    """0 in the step after it, and none before the first one."""
    for where in (dict(drawing=(4,), starts=(9,)), dict(starts=(4, 9))):
        network = lively()
        calls = watch(network)
        generate(network, **where)
        assert calls[0].history is None
        for number, call in enumerate(calls[1:], 2):
            values = call.read.values[0]
            moved = values[values[..., 6] == 1][:, 3:5]
            assert bool(len(moved)) == (number > 4)
            assert bool(moved.any()) == (number > 5 and number != 10)


def test_the_training_takes_the_same_steps():
    """A rollout from pure noise is the beginning of a generation, number for number."""
    learning, generating = lively(), lively()
    a, b = watch(learning), watch(generating)
    one_update(learning, [draw("rollout", 1, visual=True)])
    generate(generating, drawing=(1,))
    for x, y in zip(a, b[:3], strict=True):
        for p, q in zip(x.found.velocity, y.found.velocity, strict=True):
            torch.testing.assert_close(p, q, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(x.found.spread, y.found.spread, rtol=1e-4, atol=1e-5)


def test_what_cannot_be_drawn():
    for where in (dict(drawing=(16,)), dict(starts=(0,))):
        with pytest.raises(ValueError, match="before the last one"):
            generate(lively(), **where)
    clip = clip_of(VIEW, statistics_of(VIEW), CPU)
    with pytest.raises(ValueError, match="needs a renderer"):
        sample(lively(), Sticks(), clip, 7, 0, drawing=(3,), starts=())
