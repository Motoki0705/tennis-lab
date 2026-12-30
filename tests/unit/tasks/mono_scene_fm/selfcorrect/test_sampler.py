import pytest
import torch

from src.tasks.mono_scene_fm.models.state import Scene
from src.tasks.mono_scene_fm.selfcorrect import objective
from src.tasks.mono_scene_fm.selfcorrect.geometry import physical
from src.tasks.mono_scene_fm.selfcorrect.network import Attention, SceneNetwork
from src.tasks.mono_scene_fm.selfcorrect.objective import clip_of
from src.tasks.mono_scene_fm.selfcorrect.sampler import Sample, in_slots, sample
from src.tasks.mono_scene_fm.selfcorrect.schedule import drawing_steps
from tests.support.tasks.mono_scene_fm.selfcorrect import (
    CPU,
    SINGLES,
    Renderer,
    Sticks,
    awake,
    example,
    film,
    statistics_of,
    tiny,
)


@pytest.fixture(scope="module")
def net() -> SceneNetwork:
    with torch.random.fork_rng():
        torch.manual_seed(0)
        return awake(SceneNetwork(tiny()))


def run(
    net, steps=16, frequency="every-4", renderer=None, seed=0, visual=True
) -> Sample:
    e = example(slots=SINGLES)
    clip = clip_of(e, statistics_of(e), CPU)
    return sample(
        net,
        Sticks(),
        clip,
        e.frames,
        seed,
        steps,
        drawing_steps(steps, frequency),
        renderer or Renderer(),
        lambda: film(e.frames),
        visual=visual,
    )


def test_order_of_the_sixteen_steps(net, monkeypatch):
    attended = []
    real = Attention.forward

    def spy(self, x, seen, phase=None):
        for number, layer in enumerate(net.layers, 1):
            for name in ("video", "redrawn"):
                if getattr(layer, name) is self:
                    attended.append((name, number))
        return real(self, x, seen, phase)

    monkeypatch.setattr(Attention, "forward", spy)
    renderer = Renderer()
    found = run(net, renderer=renderer)
    assert [s.number for s in found.steps] == list(range(1, 17))
    assert [s.s for s in found.steps] == [k / 16 for k in range(16)]
    assert [s.number for s in found.steps if not s.projected] == [1]
    assert [s.number for s in found.steps if s.draws] == [4, 8, 12]
    assert [s.number for s in found.steps if s.redrawn] == [5, 9, 13]
    assert found.calls == {
        "network": 16,
        "projection": 15,
        "drawing": 3,
        "video attention": 96,
        "drawing attention": 9,
    }
    assert sum(name == "video" for name, _ in attended) == 96
    assert [n for name, n in attended if name == "redrawn"] == [2, 4, 6] * 3
    # What was drawn is what the step predicted, over untouched frames every time.
    assert len(renderer.scenes) == 3
    for k, scene, frames in zip(
        (4, 8, 12), renderer.scenes, renderer.frames, strict=True
    ):
        assert scene.pelvis.equal(physical(found.estimates[k - 1]).pelvis)
        assert frames.equal(film(5))


def test_a_displacement_starts_at_the_last_drawing(net, monkeypatch):
    seen = []
    real = objective.values

    def record(now, drawn, times):
        seen.append((now, drawn, real(now, drawn, times)))
        return seen[-1][-1]

    monkeypatch.setattr(objective, "values", record)
    run(net)
    assert len(seen) == 15
    by_step = dict(zip(range(2, 17), seen, strict=True))
    for k in (2, 3, 4):
        assert not by_step[k][2][..., [3, 4, 6]].any()
    for k in (5, 9, 13):
        _, _, value = by_step[k]
        assert value[..., 6].any() and not value[..., 3:5].any()
    for k in (6, 7, 8, 10, 16):
        last = max(d for d in (5, 9, 13) if d <= k)
        now, drawn, value = by_step[k]
        assert drawn is by_step[last][0]
        moved = value[..., 6] > 0
        assert moved.equal(now.valid & drawn.valid)
        change = ((now.uv - drawn.uv) / 32)[moved]
        torch.testing.assert_close(value[..., 3:5][moved], change)
        assert change.any()


def given(net, monkeypatch, **options):
    """What the network gets at every step, beside the video: the state, the time, the
    seven values of every point, and the drawing."""
    found, points = [], [None]
    forward, values = SceneNetwork.forward, objective.values

    def spy(self, state, s, video, slots, *, geometry=None, redrawn=None, **more):
        assert not more
        found.append((state, float(s), points[-1], geometry, redrawn))
        return forward(self, state, s, video, slots, geometry=geometry, redrawn=redrawn)

    def kept(*arguments):
        points.append(values(*arguments))
        return points[-1]

    with monkeypatch.context() as patch:
        patch.setattr(SceneNetwork, "forward", spy)
        patch.setattr(objective, "values", kept)
        sampled = run(net, **options)
    return found, sampled


def equal(a, b):
    return all(x.equal(y) for x, y in zip(a, b, strict=True))


def test_without_its_drawings_every_step_keeps_the_seven_values(net, monkeypatch):
    called: list[int] = []
    real = Attention.forward

    def spy(self, x, seen, phase=None):
        called.extend(n for n, layer in enumerate(net.layers) if layer.redrawn is self)
        return real(self, x, seen, phase)

    monkeypatch.setattr(Attention, "forward", spy)
    renderer = Renderer()
    steps, found = given(net, monkeypatch, renderer=renderer, visual=False)
    assert not called and not renderer.scenes
    assert not any(s.draws or s.redrawn for s in found.steps)
    assert found.calls == {
        "network": 16,
        "projection": 15,
        "video attention": 96,
        "drawing attention": 0,
    }
    assert all(not redrawn for *_, redrawn in steps)
    # u, v, depth, du, dv, valid, displacement valid.
    for k, (_, s, value, geometry, _) in enumerate(steps, 1):
        assert s == (k - 1) / 16
        assert (value is None) == (geometry is None) == (k == 1)
        if k == 1:
            continue
        assert value[..., 5].any()
        assert value[..., 6].any() == (k >= 5)
        assert value[..., 3:5].any() == (k >= 5 and k not in (5, 9, 13))


def test_the_drawing_is_all_that_differs_from_the_registered_sampler(net, monkeypatch):
    main, _ = given(net, monkeypatch)
    alone, found = given(net, monkeypatch, visual=False)
    for k in range(1, 6):
        (state, s, value, geometry, drawn), other = main[k - 1], alone[k - 1]
        assert equal(state, other[0]) and s == other[1]
        assert k == 1 or (value.equal(other[2]) and geometry.equal(other[3]))
        assert bool(drawn) == (k == 5)
    # From then on the drawing has changed the scene, and only through this attention.
    assert not equal(main[5][0], alone[5][0])
    deaf = awake(SceneNetwork(tiny()))
    deaf.load_state_dict(net.state_dict())
    with torch.no_grad():
        for layer in deaf.layers:
            if layer.redrawn is not None:
                layer.redrawn.out.weight.zero_()
    main, a = given(deaf, monkeypatch)
    alone, b = given(deaf, monkeypatch, visual=False)
    for (state, s, value, *_), other in zip(main, alone, strict=True):
        assert equal(state, other[0]) and s == other[1]
        assert value is other[2] is None or value.equal(other[2])
    assert equal(a.scene, b.scene) and equal(a.scene, found.scene)


def test_it_is_the_sampler_of_the_condition_without_drawings(net):
    same = SceneNetwork(tiny("e036-a"))
    same.load_state_dict(net.state_dict())
    a, b = run(net, visual=False), run(same)
    assert a.calls == b.calls and a.steps == b.steps
    assert equal(a.scene, b.scene)
    # ``none`` has no displacements either, and ends somewhere else.
    assert not equal(a.scene, run(net, frequency="none").scene)


def test_euler_ends_where_its_velocities_lead(net, monkeypatch):
    taken = []
    real = SceneNetwork.forward

    def spy(self, state, s, *args, **kwargs):
        out = real(self, state, s, *args, **kwargs)
        taken.append((state, float(s), out.velocity))
        return out

    monkeypatch.setattr(SceneNetwork, "forward", spy)
    found = run(net, steps=4, frequency="none")
    first = taken[0][0]
    end = first.ball + sum(v.ball for _, _, v in taken) / 4
    stats = statistics_of(example())
    torch.testing.assert_close(
        found.scene.ball, (end * stats.std.ball + stats.mean.ball)[0]
    )
    # The estimate of step 3 is x + (1 - 2/4) v.
    state, s, v = taken[2]
    guess = (state.ball + 0.5 * v.ball) * stats.std.ball + stats.mean.ball
    assert s == 0.5
    torch.testing.assert_close(found.estimates[2].ball, guess[0])


@pytest.mark.parametrize(
    ("steps", "frequency", "drawings"),
    [
        (1, "every", 0),
        (2, "middle", 1),
        (8, "every-4", 1),
        (8, "every", 7),
        (32, "every-4", 7),
    ],
)
def test_other_numbers_of_steps_and_drawings(net, steps, frequency, drawings):
    renderer = Renderer()
    found = run(net, steps, frequency, renderer)
    assert found.calls["network"] == len(found.estimates) == steps
    assert found.calls["drawing"] == len(renderer.scenes) == drawings
    assert found.calls["drawing attention"] == 3 * drawings
    assert found.calls["projection"] == steps - 1


def test_the_seed_gives_the_noise_whatever_the_steps(net):
    a, b, c = run(net, 1, "none"), run(net, 16, "every-4"), run(net, 1, "none", seed=1)
    # The first step is the same prediction from the same noise.
    assert a.estimates[0].ball.equal(b.estimates[0].ball)
    assert not a.scene.ball.equal(c.scene.ball)
    torch.testing.assert_close(a.scene.ball, a.estimates[0].ball)


def test_no_step_needs_the_frames_without_a_drawing(net):
    e = example(slots=SINGLES)
    clip = clip_of(e, statistics_of(e), CPU)
    found = sample(net, Sticks(), clip, e.frames, 0, 4, (), None)
    assert found.calls["drawing"] == 0
    with pytest.raises(ValueError, match="renderer"):
        sample(net, Sticks(), clip, e.frames, 0, 4, (2,), None)
    with pytest.raises(ValueError, match="before the last"):
        sample(net, Sticks(), clip, e.frames, 0, 4, (4,), Renderer(), lambda: film(5))


def test_predictions_of_two_players_go_back_to_four_slots(net):
    found = run(net, 2, "none")
    empty = Scene(torch.zeros(3), torch.full((4, 135), 9.0), torch.full((4, 11), 8.0))
    full = in_slots(found.scene, [0, 2], empty)
    assert full.players.shape == (5, 4, 135) and full.static.shape == (4, 11)
    assert full.players[:, [0, 2]].equal(found.scene.players)
    assert (full.players[:, [1, 3]] == 9).all() and (full.static[[1, 3]] == 8).all()
