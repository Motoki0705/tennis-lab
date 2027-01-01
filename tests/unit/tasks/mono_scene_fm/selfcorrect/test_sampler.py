import pytest
import torch

from src.tasks.mono_scene_fm.models.state import Scene
from src.tasks.mono_scene_fm.selfcorrect import objective, sampler
from src.tasks.mono_scene_fm.selfcorrect.geometry import physical, points, values
from src.tasks.mono_scene_fm.selfcorrect.network import (
    Attention,
    Prediction,
    SceneNetwork,
)
from src.tasks.mono_scene_fm.selfcorrect.objective import clip_of, each, estimate
from src.tasks.mono_scene_fm.selfcorrect.sampler import Sample, in_slots, sample
from src.tasks.mono_scene_fm.selfcorrect.schedule import drawing_steps
from src.tasks.mono_scene_fm.selfcorrect.score import CAUSES, LASTING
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


def run(net, steps=16, frequency="every-4", renderer=None, seed=0, **options) -> Sample:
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
        **options,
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


def deaf_to_drawings(net):
    """The same weights, but nothing comes out of the attention to a drawing."""
    deaf = awake(SceneNetwork(tiny()))
    deaf.load_state_dict(net.state_dict())
    with torch.no_grad():
        for layer in deaf.layers:
            if layer.redrawn is not None:
                layer.redrawn.out.weight.zero_()
    return deaf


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
    deaf = deaf_to_drawings(net)
    main, a = given(deaf, monkeypatch)
    alone, b = given(deaf, monkeypatch, visual=False)
    for (state, s, value, *_), other in zip(main, alone, strict=True):
        assert equal(state, other[0]) and s == other[1]
        assert value is other[2] is None or value.equal(other[2])
    assert equal(a.scene, b.scene) and equal(a.scene, found.scene)


def asked(own):
    """What ``score.run_sampler`` asks for."""
    return dict(
        steps=own.steps,
        frequency=own.drawings,
        visual=own.visual,
        starts=own.starts,
        written=own.written,
        carried=own.carried,
        held=own.held,
    )


def test_one_drawing_for_the_last_step_and_nothing_else(net, monkeypatch):
    ((last, _), _) = CAUSES
    assert last.name == "steps-16-draw-last"
    renderer = Renderer()
    steps, found = given(net, monkeypatch, renderer=renderer, **asked(last))
    alone, without = given(net, monkeypatch, visual=False)
    assert [s.number for s in found.steps if s.draws] == [15]
    assert [s.number for s in found.steps if s.redrawn] == [16]
    assert found.calls["drawing"] == 1 and found.calls["written"] == 0
    (scene,) = renderer.scenes
    assert scene.pelvis.equal(physical(found.estimates[14]).pelvis)
    # Up to there it is the one without drawings, with the same displacements.
    for (state, s, value, *_), other in zip(steps[:15], alone[:15], strict=True):
        assert equal(state, other[0]) and s == other[1]
        assert value is other[2] is None or value.equal(other[2])
    assert all(map(equal, found.estimates[:15], without.estimates[:15]))
    state, _, value, _, drawn = steps[15]
    assert equal(state, alone[15][0]) and drawn and not alone[15][4]
    # The drawing shows this very estimate, so nothing has moved since.
    assert value[..., 6].any() and not value[..., 3:5].any()
    assert alone[15][2][..., 3:5].any()
    assert not equal(found.scene, without.scene)


@pytest.mark.parametrize("visual", [True, False])
def test_a_written_estimate_is_where_the_path_from_the_first_noise_leads(
    net, monkeypatch, visual
):
    name = "draw" if visual else "geometry-only"
    ((_, alone), (drawn,)) = CAUSES
    own = drawn if visual else alone
    assert own.name == f"steps-16-{name}-every-4-written"
    steps, found = given(net, monkeypatch, **asked(own))
    before, usual = given(net, monkeypatch, visual=visual)
    assert found.steps == usual.steps  # the same drawings, or none, at the same steps
    assert found.calls == usual.calls | {"written": 3}
    assert all(map(equal, found.estimates[:5], usual.estimates[:5]))
    assert not equal(found.estimates[5], usual.estimates[5])
    noise = steps[0][0]
    assert equal(noise, before[0][0])
    e = example(slots=SINGLES)
    stats = clip_of(e, statistics_of(e), CPU).stats
    for k in range(1, 16):
        # In the space of the state, from the estimate in metres that is on record.
        end = each(
            lambda x, mean, std: ((x - mean) / std)[None],
            found.estimates[k - 1],
            stats.mean,
            stats.std,
        )
        state, later, s = steps[k - 1][0], steps[k][0], (k - 1) / 16
        written = each(lambda e, x, t=k / 16: (1 - t) * e + t * x, noise, end)
        euler = each(lambda x, e, s=s: x + (e - x) / (1 - s) / 16, state, end)
        expected, other = (written, euler) if k in (5, 9, 13) else (euler, written)
        for a, b in zip(later, expected, strict=True):
            torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)
        apart = max((a - b).abs().max() for a, b in zip(later, other, strict=True))
        assert (apart > 5e-4) == (k > 1)


@pytest.mark.parametrize("wrong", [None, "time", "noise"])
def test_writing_changes_nothing_if_every_step_sees_the_same_end(
    net, monkeypatch, wrong
):
    """And a state for another time, or from another noise, would show."""
    states, real = [], sampler.between

    def straight(self, state, s, video, slots, **_):
        states.append(state)
        return Prediction(each(lambda x: (0.5 - x) / (1 - s), state), None)

    def mistaken(noise, end, s):
        if wrong == "time":
            return real(noise, end, s - 1 / 16)
        return real(states[-1] if wrong == "noise" else noise, end, s)

    monkeypatch.setattr(SceneNetwork, "forward", straight)
    monkeypatch.setattr(sampler, "between", mistaken)
    usual = run(net, visual=False)
    expected = states[:]
    states.clear()
    found = run(net, visual=False, written=True)
    apart = [
        max(float((a - b).abs().max()) for a, b in zip(x, y, strict=True))
        for x, y in zip(states, expected, strict=True)
    ]
    assert found.calls["written"] == 3 and usual.calls["written"] == 0
    assert max(apart[:5]) == 0
    assert (max(apart) < 1e-5) == (wrong is None)
    assert wrong is None or apart[5] > 0.01


def moved(after, before):
    """Of the ball and the pelvises. Nothing else of a scene may differ."""
    assert after.static.equal(before.static)
    assert after.players[..., 3:].equal(before.players[..., 3:])
    return after.ball - before.ball, (after.players - before.players)[..., :3]


def close(a, b):
    for x, y in zip(a, b, strict=True):
        torch.testing.assert_close(x, y, rtol=0, atol=2e-6)


def test_what_is_carried_never_gets_into_the_path(net, monkeypatch):
    own = LASTING[0]
    assert own.name == "steps-16-draw-every-4-carried"
    renderer, usual = Renderer(), Renderer()
    steps, found = given(net, monkeypatch, renderer=renderer, **asked(own))
    main, registered = given(net, monkeypatch, renderer=usual)
    assert found.steps == registered.steps and not registered.before
    assert found.calls == registered.calls | {"network": 19, "video attention": 114}
    # The path is that of the registered one, to the last bit.
    assert len(found.before) == 17
    for a, b in zip(
        found.before, (*registered.estimates, registered.scene), strict=True
    ):
        assert equal(a, b)
    for a, b in zip(renderer.scenes, usual.scenes, strict=True):
        assert equal(a, b)
    # Three steps run twice: on the same state and points, and without the drawing.
    numbers = [k for k in range(1, 17) for _ in range(1 + (k in (5, 9, 13)))]
    blind = {}
    for i, (k, (state, s, value, geometry, drawn)) in enumerate(
        zip(numbers, steps, strict=True)
    ):
        expected = main[k - 1]
        assert equal(state, expected[0]) and s == expected[1]
        assert k == 1 or (value.equal(expected[2]) and geometry.equal(expected[3]))
        if i and numbers[i - 1] == k:
            assert not drawn
            blind[k] = state, s, geometry
        else:
            assert bool(drawn) == (k in (5, 9, 13))
    # By how much the drawing moved them, from the network alone.
    e = example(slots=SINGLES)
    clip = clip_of(e, statistics_of(e), CPU)
    corrections = {}
    with torch.no_grad():
        video = net.video(clip.features)
        for k, (state, s, geometry) in blind.items():
            time = torch.tensor([s])
            v = net(state, time, video, clip.slots, geometry=geometry).velocity
            alone = clip.stats.decode(estimate(state, v, time))
            read = registered.estimates[k - 1]
            corrections[k] = (
                read.ball - alone.ball[0],
                (read.players - alone.players[0])[..., :3],
            )
            assert all(x.abs().max() > 1e-3 for x in corrections[k])
    for k, (after, before) in enumerate(
        zip((*found.estimates, found.scene), found.before, strict=True), 1
    ):
        if k < 5 or k in (5, 9, 13):
            assert equal(after, before)
        else:
            last = max(r for r in (5, 9, 13) if r < k)
            close(moved(after, before), corrections[last])


@pytest.mark.parametrize("own", LASTING[1:3], ids=lambda own: own.name)
def test_a_held_drawing_is_read_until_the_next_one(net, monkeypatch, own):
    renderer = Renderer()
    steps, found = given(net, monkeypatch, renderer=renderer, **asked(own))
    main, registered = given(net, monkeypatch)
    assert own.name == f"steps-16-draw-every-4-held-{own.held}"
    assert [s.number for s in found.steps if s.draws] == [4, 8, 12]
    assert [s.number for s in found.steps if s.redrawn] == [*range(5, 17)]
    assert found.calls == registered.calls | {"drawing attention": 36}
    assert len(renderer.scenes) == 3 and not found.before
    # The step after a drawing was made reads what the registered one reads.
    assert all(map(equal, found.estimates[:5], registered.estimates[:5]))
    assert not equal(found.estimates[5], registered.estimates[5])
    e = example(slots=SINGLES)
    camera = clip_of(e, statistics_of(e), CPU).camera

    def seen(k):
        scene = found.estimates[k - 1]
        return points(Sticks(), camera, Scene(*(x[None] for x in scene)))

    for k in range(5, 17):
        _, s, value, _, drawn = steps[k - 1]
        last = (k - 1) // 4 * 4
        now = seen(last if own.held == "drawn" else k - 1)
        torch.testing.assert_close(value, values(now, seen(last), [s]))
        # As if it had just been made, or with what has moved since.
        assert value[..., 6].any()
        still = own.held == "drawn" or k in (5, 9, 13)
        assert value[..., 3:5].any() == (not still)
        assert drawn[0].equal(steps[last][4][0])
    assert not steps[8][4][0].equal(steps[7][4][0])


def test_four_steps_that_read_a_drawing_each_time_but_first(net, monkeypatch):
    own = LASTING[3]
    assert own.name == "steps-4-draw-every"
    renderer = Renderer()
    steps, found = given(net, monkeypatch, renderer=renderer, **asked(own))
    assert found.calls["network"] == 4 and found.calls["drawing"] == 3
    assert [s.s for s in found.steps] == [0, 0.25, 0.5, 0.75]
    assert [s.redrawn for s in found.steps] == [False, True, True, True]
    for k, scene in enumerate(renderer.scenes, 1):
        assert scene.pelvis.equal(physical(found.estimates[k - 1]).pelvis)
    for _, _, value, _, drawn in steps[1:]:
        assert drawn and value[..., 6].any() and not value[..., 3:5].any()
    # It ends with the estimate of a step that has read a drawing.
    for a, b in zip(found.scene, found.estimates[-1], strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-5)


def test_without_an_effect_of_the_drawings_nothing_is_carried(net):
    deaf = deaf_to_drawings(net)
    usual = run(deaf)
    for options in (dict(carried=True), dict(held="moving")):
        found = run(deaf, **options)
        assert equal(found.scene, usual.scene)
        assert all(map(equal, found.estimates, usual.estimates))
    # The points of an earlier estimate are something else than those of the last one.
    assert not equal(run(deaf, held="drawn").scene, usual.scene)


@pytest.mark.parametrize("option", [dict(carried=True), dict(held="drawn")])
def test_only_a_drawing_that_is_made_can_be_kept(net, option):
    for more in (dict(visual=False), dict(frequency="none")):
        with pytest.raises(ValueError, match="Nothing is drawn"):
            run(net, **option, **more)
    with pytest.raises(ValueError, match="either carried or held"):
        run(net, carried=True, held="drawn")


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
    with pytest.raises(ValueError, match="before the last"):
        sample(net, Sticks(), clip, e.frames, 0, 4, (), None, starts=(4,))


def test_predictions_of_two_players_go_back_to_four_slots(net):
    found = run(net, 2, "none")
    empty = Scene(torch.zeros(3), torch.full((4, 135), 9.0), torch.full((4, 11), 8.0))
    full = in_slots(found.scene, [0, 2], empty)
    assert full.players.shape == (5, 4, 135) and full.static.shape == (4, 11)
    assert full.players[:, [0, 2]].equal(found.scene.players)
    assert (full.players[:, [1, 3]] == 9).all() and (full.static[[1, 3]] == 8).all()
