"""The steps of the sampler, beside those that the training takes."""

import pytest
import torch

from src.tasks.mono_scene_fm.models.state import Scene
from src.tasks.mono_scene_fm.rollout.sampler import Read, reads_of, sample
from src.tasks.mono_scene_fm.rollout.uncertainty import bounded
from src.tasks.mono_scene_fm.selfcorrect.geometry import UNIT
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


def generate(
    network,
    drawing=(),
    starts=(),
    rule="step-before",
    view=VIEW,
    renderer=None,
    seed=0,
):
    return sample(
        network,
        Sticks(),
        clip_of(view, statistics_of(view), CPU),
        view.frames,
        seed,
        drawing=drawing,
        starts=starts,
        rule=rule,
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
    assert [i + 1 for i, x in enumerate(calls) if x.redrawn] == [2, 9, 16]
    assert found.steps[0].read is None
    assert [x.number for x in found.steps[1:] if x.read.redrawn] == [2, 9, 16]
    for scene, number in zip(renderer.scenes, (1, 8, 15), strict=True):
        torch.testing.assert_close(scene.ball, found.steps[number - 1].estimate.ball)
    logits = found.steps[7].events.logits
    torch.testing.assert_close(renderer.marks[1].event, logits.sigmoid())
    assert found.calls["drawings"] == 3


def moved(calls):
    """By step, from the second one: the displacements of the valid points, or None."""
    found = []
    for call in calls[1:]:
        values = call.read.values[0]
        valid = values[..., 6] == 1
        found.append(values[valid][:, 3:5] if valid.any() else None)
    return found


def test_the_displacements_can_begin_at_the_last_start_drawn_or_not():
    """0 in the step after it, and none before the first one."""
    for where in (dict(drawing=(4,), starts=(9,)), dict(starts=(4, 9))):
        network = lively()
        calls = watch(network)
        generate(network, rule="last-start", **where)
        assert calls[0].history is None
        for number, found in enumerate(moved(calls), 2):
            assert (found is not None) == (number > 4)
            if found is not None:
                assert bool(found.any()) == (number > 5 and number != 10)


def test_the_displacements_can_be_those_of_one_step():
    """0 after a start and after the first step, else the way from the step before."""
    for where in (dict(drawing=(4,), starts=(9,)), dict(starts=(4, 9)), {}):
        network = lively()
        calls = watch(network)
        generate(network, **where)
        starts = {1, *where.get("drawing", ()), *where.get("starts", ())}
        for number, found in enumerate(moved(calls), 2):
            assert bool(found.any()) == (number - 1 not in starts)
        # Of the places that the two calls before have left.
        now, before = (calls[i].read.points for i in (7, 6))
        both = now.valid & before.valid
        way = (now.uv - before.uv)[both]
        values = calls[7].read.values[both]
        torch.testing.assert_close(values[:, 3:5], way / UNIT, atol=1e-5, rtol=1e-4)


def test_which_step_reads_what():
    assert reads_of(5, drawing=(2,), starts=(4,), rule="step-before") == (
        Read(False, 1),
        Read(True, 2),
        Read(False, 2),
        Read(False, 4),
    )
    assert reads_of(5, drawing=(2,), starts=(4,), rule="last-start") == (
        Read(False, 0),
        Read(True, 2),
        Read(False, 2),
        Read(False, 4),
    )


@pytest.mark.parametrize("drawn", [True, False])
def test_the_training_takes_the_same_steps(drawn):
    """A rollout from pure noise is the beginning of a generation, number for number. With
    the displacements of one step, that holds without a drawing too."""
    learning, generating = lively(), lively()
    a, b = watch(learning), watch(generating)
    one_update(learning, [draw("rollout", 1, visual=drawn)])
    generate(generating, drawing=(1,) if drawn else ())
    assert len(a) == 3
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
        sample(
            lively(), Sticks(), clip, 7, 0, drawing=(3,), starts=(), rule="last-start"
        )
