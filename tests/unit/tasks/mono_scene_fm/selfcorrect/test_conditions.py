"""What the conditions of E036 share with E035, and what sets each of them apart."""

import json
from itertools import islice

import pytest
import torch
from torch.nn import functional as F

from src.tasks.mono_scene_fm.selfcorrect import network, objective
from src.tasks.mono_scene_fm.selfcorrect.config import (
    CONDITIONS,
    NAME,
    PATH,
    Config,
    load,
)
from src.tasks.mono_scene_fm.selfcorrect.network import SceneNetwork
from src.tasks.mono_scene_fm.selfcorrect.objective import clip_of
from src.tasks.mono_scene_fm.selfcorrect.order import steps
from src.tasks.mono_scene_fm.selfcorrect.run import watched
from src.tasks.mono_scene_fm.selfcorrect.sampler import sample
from src.tasks.mono_scene_fm.selfcorrect.schedule import drawing_steps, of_update
from src.tasks.mono_scene_fm.selfcorrect.scope import scope_of
from src.tasks.mono_scene_fm.selfcorrect.updater import Updater
from tests.support.tasks.mono_scene_fm.selfcorrect import (
    CPU,
    SINGLES,
    Renderer,
    Sticks,
    awake,
    example,
    film,
    names_behind,
    parameters,
    statistics_of,
    tiny,
)

A, B, C = "e036-a", "e036-b", NAME
ALL = (A, B, C)
BEHIND_A_DRAWING = ["redrawn", "change"]


def started(cfg: Config) -> SceneNetwork:
    torch.manual_seed(cfg.seed)
    return SceneNetwork(cfg)


def never(*_):
    raise AssertionError("asked for a drawing or its frames")


def updater(name: str, **changes) -> Updater:
    cfg = tiny(name, **changes)
    net = started(cfg)
    rng = torch.Generator().manual_seed(cfg.seed)
    draw = Renderer() if cfg.visual else never
    return Updater(net, Sticks(), statistics_of(example()), rng, draw)


def frames_for(name: str, count: int):
    return never if name == A else lambda: film(count)


def test_a_condition_changes_its_axis_and_nothing_else():
    values = {name: load(CONDITIONS[name]).model_dump() for name in ALL}
    assert values[C] == json.loads(PATH.read_bytes()) | dict(
        draws_of=C,
        visual=True,
        difference=True,
        # JSON has lists where the settings have tuples.
        **{k: values[C][k] for k in ("features", "redraw_layers", "ema_decays")},
    )
    axes = dict(draws_of=C, visual=True, difference=False)
    assert values[B] == values[C] | axes | dict(name=B)
    assert values[A] == values[B] | dict(name=A, visual=False)
    with pytest.raises(ValueError, match="needs the drawing"):
        tiny(visual=False)


def test_the_record_of_e035_is_what_its_own_code_wrote():
    """That code knew no conditions, and its checkpoints are compared with the record."""
    assert load().record() == json.loads(PATH.read_bytes())
    trial = scope_of("e035-smoke").cfg.record()
    assert trial.keys() == load().record().keys() and trial["name"] == "e035-smoke"
    first = load().record()
    assert load(CONDITIONS[B]).record() == first | dict(
        name=B, draws_of=C, difference=False
    )
    assert load(CONDITIONS[A]).record() == first | dict(
        name=A, draws_of=C, difference=False, visual=False
    )


def test_all_take_the_same_views_times_and_left_out_layers():
    a, b, c = (list(islice(steps(tiny(name), 5), 60)) for name in ALL)
    assert b == c
    assert any(s.redrawn for s in c) and not any(s.redrawn for s in a)
    kinds = dict(alone="alone", projected="projected", redrawn="undrawn")
    for one, other in zip(a, c, strict=True):
        assert one[:3] == other[:3]
        assert one.draws == [d._replace(kind=kinds[d.kind]) for d in other.draws]
    # The validation is the same in all of them, and reads no frames.
    found = [[watched(tiny(name), f"clip_{i:03}") for i in range(30)] for name in ALL]
    assert found[0] == found[1] == found[2]
    assert {d.kind for draws in found[0] for d in draws} == {"alone", "projected"}


def test_the_draws_are_those_of_the_run_that_is_named():
    logged = [  # by E035 on the server, in its first three updates
        [
            ("projected", s)
            for s in (0.0724419611, 0.6974747244, 0.3638539679, 0.6199067707)
        ],
        [("alone", 0), ("alone", 0), ("alone", 0), ("redrawn", 0.9499524965)],
        [("projected", 0.7357566705), ("projected", 0.6226619204)]
        + [("alone", 0), ("projected", 0.2180271166)],
    ]
    for name in (B, C):
        for done, expected in enumerate(logged):
            found = of_update(load(CONDITIONS[name]), done)
            assert [d.kind for d in found] == [kind for kind, _ in expected]
            assert [d.s for d in found] == pytest.approx([s for _, s in expected])
    assert of_update(tiny(B, draws_of="another"), 3) != of_update(tiny(C), 3)


def test_e035_still_learns_and_samples_as_at_the_commit_of_its_run():
    """The numbers are those of commit 6e9aca7ca, which trained condition C."""
    e, run = example(), updater(C)
    rows = [run.step(e, frames_for(C, e.frames)) for _ in range(12)]
    losses = [6.34628, 6.42584, 6.22939, 6.69096, 6.0195, 5.38101]
    losses += [6.64116, 5.28807, 6.25599, 6.00546, 5.95286, 6.10054]
    assert [r["train"]["total"] for r in rows] == pytest.approx(losses, rel=1e-4)
    assert rows[-1]["grad_norm_before_clip"] == pytest.approx(2.35814, rel=1e-3)
    clip, count = clip_of(e, statistics_of(e), CPU), e.frames
    film_of = frames_for(C, count)
    found = sample(
        run.network, Sticks(), clip, count, 0, 16, (4, 8, 12), Renderer(), film_of
    )
    sizes = [float(x.square().mean().sqrt()) for x in found.scene]
    assert sizes == pytest.approx([2.655403, 0.998618, 0.393466], rel=1e-4)


def test_all_start_from_the_same_weights():
    a, b, c = (started(tiny(name)).state_dict() for name in ALL)
    assert a.keys() == b.keys() == c.keys()
    assert all(a[k].equal(c[k]) and b[k].equal(c[k]) for k in c)


@pytest.mark.parametrize("recompute_from", [1, 1000])
def test_noise_and_dropout_stay_the_same_whatever_is_drawn(monkeypatch, recompute_from):
    """As long as one condition drops what another does not, all later updates differ."""
    monkeypatch.setattr(objective, "RECOMPUTE_FROM", recompute_from)
    dropped: list[torch.Size] = []
    real = F.dropout

    def spy(x, p):
        dropped.append(x.shape)
        return real(x, p)

    monkeypatch.setattr(network.F, "dropout", spy)
    found = {}
    for name in ALL:
        dropped.clear()
        run, states = updater(name), []
        kinds = set()
        for i in range(12):
            e = example(frames=5 + i % 3, seed=i % 3)
            row = run.step(e, frames_for(name, e.frames))
            kinds |= {tuple(sorted(d["kind"] for d in row["draws"]))}
            states += [run.rng.get_state(), torch.get_rng_state()]
        # Some updates draw, some do not, and stochastic depth leaves some layers out.
        assert len(kinds) > 3
        found[name] = states, list(dropped)
    for name in (A, B):
        assert found[name][1] == found[C][1]  # the same sizes in the same order
        assert all(x.equal(y) for x, y in zip(found[name][0], found[C][0], strict=True))


def test_a_moves_from_the_same_places_but_neither_draws_nor_learns_to(monkeypatch):
    """Its first prediction is that of C, and so is all that it projects."""
    seen = []
    real = objective.values

    def record(now, drawn, times):
        seen.append(real(now, drawn, times))
        return seen[-1]

    monkeypatch.setattr(objective, "values", record)
    given, runs = {}, {name: updater(name) for name in (A, C)}
    number = next(
        i for i in range(99) if len({d.kind for d in of_update(tiny(), i)}) == 3
    )
    for name, run in runs.items():
        seen.clear()
        awake(run.network)
        run.done = number
        torch.manual_seed(1)  # of the dropout, which both runs have used by now
        row = run.step(example(), frames_for(name, 5))
        assert row["redrawn"] == (name == C)
        given[name] = seen[:]
    assert len(given[A]) == len(given[C]) == 1 and given[A][0].equal(given[C][0])
    due = [d.kind == "redrawn" for d in of_update(tiny(), number) if d.kind != "alone"]
    just_drawn = given[A][0][due]
    assert just_drawn[..., 6].any() and not just_drawn[..., 3:5].any()

    # What only a drawing would teach stays as it is, also under weight decay.
    run = updater(A, updates=9)
    start = parameters(run.network)
    unused = names_behind(run.network, BEHIND_A_DRAWING)
    for _ in range(4):
        run.step(example(), never)
    end = parameters(run.network)
    assert {k for k in end if start[k].equal(end[k])} >= unused
    assert not any(
        start[k].equal(end[k]) for k in end if k.endswith("video.key.weight")
    )
    for copy in run.averages.state_dict().values():
        assert all(copy[k].equal(start[k]) for k in unused)


def test_b_reads_the_drawing_and_zeros_beside_it():
    e = example()
    out = {}
    for name in (B, C):
        net = awake(started(tiny(name)))
        video = net.video(e.features)
        new = e.features.flip(0) * 1.5
        before = net.drawn(video, new)
        half = e.features.shape[-1]
        with torch.no_grad():
            net.change.weight[:, half:] *= 3  # what weighs the difference
        after = net.drawn(video, new)
        assert before.equal(after) == (name == B)
        assert not before.equal(net.drawn(video, new * 2 + 1))
        net.zero_grad()
        after.square().sum().backward()
        weights = net.change.weight.grad
        assert weights[:, :half].any() and bool(weights[:, half:].any()) == (name == C)
        out[name] = after
    assert not torch.allclose(out[B], out[C])


@pytest.mark.parametrize("drawn", [True, False])
def test_only_a_drawing_sets_the_losses_and_the_gradients_apart(drawn):
    """Of networks whose gates are open. A new one learns so little in its first updates
    that the losses of all three are the same."""
    number = next(
        i
        for i in range(99)
        if {"projected", "redrawn"} - {d.kind for d in of_update(tiny(), i)}
        == (set() if drawn else {"redrawn"})
    )
    e, found = example(), {}
    for name in ALL:
        run = updater(name)
        awake(run.network)
        torch.manual_seed(1)  # of the dropout
        loss = objective.losses(
            run.network,
            run.fk,
            e,
            run.stats,
            of_update(run.network.cfg, number),
            run.rng,
            run.redraw,
            film(e.frames) if drawn and name != A else None,
        ).total
        loss.backward()
        grads = {k: p.grad for k, p in run.network.named_parameters()}
        found[name] = loss.item(), grads
    shared = {k for k, x in found[A][1].items() if x is not None and x.any()}
    # Also in what all of them have: the video is read by every condition.
    assert {"ball_in.weight", "layers.0.video.key.weight"} < shared
    for one, other in ((A, B), (A, C), (B, C)):
        (loss, grads), (loss_, grads_) = found[one], found[other]
        if drawn:
            assert abs(loss - loss_) > 1e-4 * loss
            for key in shared:
                change = (grads[key] - grads_[key]).norm() / grads[key].norm()
                assert change > 1e-5, (one, other, key)
        else:
            assert loss == loss_
            assert all(grads[k].equal(grads_[k]) for k in shared)


def test_samples_part_at_the_step_after_the_first_drawing():
    e, found = example(), {}
    for name in ALL:
        net = started(tiny(name))
        awake(net)
        clip = clip_of(e, statistics_of(e), CPU)
        draw = Renderer() if name != A else never
        places = drawing_steps(16, "every-4")
        films = frames_for(name, e.frames)
        found[name] = sample(net, Sticks(), clip, e.frames, 0, 16, places, draw, films)
    first = [s.redrawn for s in found[C].steps].index(True)
    assert first == 4 and [s.redrawn for s in found[B].steps].index(True) == first
    assert not any(s.redrawn for s in found[A].steps)
    for one, other in ((A, B), (A, C), (B, C)):
        x, y = found[one].estimates, found[other].estimates
        same = [
            all(a.equal(b) for a, b in zip(p, q, strict=True))
            for p, q in zip(x, y, strict=True)
        ]
        assert same == [True] * first + [False] * (16 - first)
        assert (x[first].ball - y[first].ball).abs().max() > 1e-3


def test_a_samples_with_projections_alone(monkeypatch):
    seen = []
    real = objective.values

    def record(now, drawn, times):
        seen.append((now, drawn, real(now, drawn, times)))
        return seen[-1][-1]

    monkeypatch.setattr(objective, "values", record)
    e = example(slots=SINGLES)
    found = sample(
        awake(started(tiny(A))),
        Sticks(),
        clip_of(e, statistics_of(e), CPU),
        e.frames,
        0,
        16,
        drawing_steps(16, "every-4"),
        never,
        never,
    )
    assert found.calls == {
        "network": 16,
        "projection": 15,
        "video attention": 96,
        "drawing attention": 0,
    }
    assert not any(s.draws or s.redrawn for s in found.steps)
    assert [s.number for s in found.steps if not s.projected] == [1]
    # The displacements start where those of the others do: after steps 4, 8 and 12.
    by_step = dict(zip(range(2, 17), seen, strict=True))
    for k in range(2, 5):
        assert not by_step[k][2][..., [3, 4, 6]].any()
    for k in range(5, 17):
        last = max(d for d in (5, 9, 13) if d <= k)
        now, drawn, value = by_step[k]
        assert drawn is by_step[last][0]
        assert value[..., 6].any() and bool(value[..., 3:5].any()) == (k != last)


def test_only_a_condition_that_draws_has_other_samplers():
    names = {name: [s.name for s in scope_of(name).samplers] for name in ALL}
    assert names[A] == ["steps-16-draw-every-4"]
    assert names[B] == names[C] and len(names[C]) == 9 and names[C][0] == names[A][0]
