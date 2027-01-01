"""What the conditions of E036 share with E035, and what sets each of them apart."""

import json
import operator
from collections.abc import Callable
from functools import partial
from itertools import islice

import pytest
import torch
from torch.nn import functional as F

from src.tasks.mono_scene_fm.selfcorrect import network, objective
from src.tasks.mono_scene_fm.selfcorrect.config import (
    CONDITIONS,
    NAME,
    PATH,
    TOGETHER,
    Config,
    leading,
    load,
)
from src.tasks.mono_scene_fm.selfcorrect.network import SceneNetwork
from src.tasks.mono_scene_fm.selfcorrect.objective import clip_of
from src.tasks.mono_scene_fm.selfcorrect.order import steps
from src.tasks.mono_scene_fm.selfcorrect.run import watched
from src.tasks.mono_scene_fm.selfcorrect.sampler import sample
from src.tasks.mono_scene_fm.selfcorrect.schedule import (
    drawing_steps,
    of_update,
    under,
)
from src.tasks.mono_scene_fm.selfcorrect.scope import scope_of
from src.tasks.mono_scene_fm.selfcorrect.updater import Updater
from tests.support.tasks.mono_scene_fm.rally import EveryClip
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

A, B, C, D, E = "e036-a", "e036-b", NAME, "e036-d", "e036-e"
ALL = (A, B, C)
CONTACTS = (D, E)  # C with more to learn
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
    table = EveryClip() if name in CONTACTS else None
    return Updater(net, Sticks(), statistics_of(example()), rng, draw, table)


def frames_for(name: str, count: int):
    return never if name == A else lambda: film(count)


def test_a_condition_changes_its_axis_and_nothing_else():
    values = {name: load(CONDITIONS[name]).model_dump() for name in ALL}
    assert values[C] == json.loads(PATH.read_bytes()) | dict(
        draws_of=C,
        visual=True,
        difference=True,
        events=None,
        physics=None,
        grids="BF16",
        # JSON has lists where the settings have tuples.
        **{k: values[C][k] for k in ("features", "redraw_layers", "ema_decays")},
    )
    axes = dict(draws_of=C, visual=True, difference=False)
    assert values[B] == values[C] | axes | dict(name=B)
    assert values[A] == values[B] | dict(name=A, visual=False)
    with pytest.raises(ValueError, match="needs the drawing"):
        tiny(visual=False)


def test_a_training_reads_bf16_or_the_codes_that_were_chosen():
    assert [tiny(grids=name).grids for name in ("BF16", "Q1")] == ["BF16", "Q1"]
    with pytest.raises(ValueError, match="grids"):
        tiny(grids="Q2")


def test_d_adds_the_contacts_to_c_and_e_the_flight_to_d():
    values = {name: load(CONDITIONS[name]).model_dump() for name in (C, D, E)}
    c, d, e = (values[name] for name in (C, D, E))
    assert c["events"] is c["physics"] is None and d["draws_of"] == C
    assert d == c | dict(name=D, events=d["events"]) and d["events"] is not None
    assert e == d | dict(name=E, physics=e["physics"]) and e["physics"] is not None
    record = load(CONDITIONS[E]).record()
    assert record.keys() - load().record().keys() == {"draws_of", "events", "physics"}
    with pytest.raises(ValueError, match="needs its contacts"):
        tiny(E, events=None)


def test_d_and_e_have_the_weights_that_were_registered():
    """As the losses count: E036.md, and the reports that ``weights.py`` reads."""
    d, e = (load(CONDITIONS[name]) for name in CONTACTS)
    assert d.events is not None and e.physics is not None
    assert d.events == e.events and d.physics is None
    weights = d.events
    assert dict(
        heatmap=weights.event_weight,
        tte=float(f"{weights.event_weight * weights.tte_weight:.2g}"),
        hitter=weights.hitter_weight,
        reach=weights.reach_weight,
    ) == dict(heatmap=0.036, tte=0.026, hitter=0.09, reach=0.0029)
    flight = {k: v for k, v in e.physics.model_dump().items() if k.endswith("_weight")}
    assert flight == dict(
        velocity_weight=0.0019,
        dynamics_weight=0.0022,
        bounce_weight=0.0034,
        contact_weight=0.015,
        floor_weight=10.0,
    )


@pytest.mark.parametrize("name", CONTACTS)
def test_nothing_trains_with_values_that_nobody_has_decided(name):
    """Not even with one part of them."""
    cfg = load(CONDITIONS[name])
    assert cfg.total == load().total  # these are
    last = "physics" if name == E else "events"

    def undecided(cfg: Config) -> Config:
        part = getattr(cfg, last).model_copy(update=dict(decided=False))
        return cfg.model_copy(update={last: part})

    with pytest.raises(ValueError, match="Settings are not decided"):
        _ = undecided(cfg).total
    run = updater(name)
    run.optimizer.cfg = undecided(run.network.cfg)
    run.done = run.optimizer.cfg.warmup_updates
    with pytest.raises(ValueError, match="Settings are not decided"):
        run.step(example(), frames_for(name, 5))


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
    d, e = (list(islice(steps(tiny(name), 5), 60)) for name in CONTACTS)
    assert b == c == d == e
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


@pytest.mark.parametrize("training", TOGETHER)
def test_the_first_of_a_joint_training_names_the_updates_of_all(training):
    """With the settings of the real runs. Its draws are those of each one alone."""
    cfgs = [load(CONDITIONS[name]) for name in TOGETHER[training]]
    first = leading(cfgs)
    for cfg in cfgs:
        for step, own in zip(
            islice(steps(first, 640), 300), steps(cfg, 640), strict=False
        ):
            assert (step.done, step.view, step.mirrored) == own[:3]
            assert under(cfg, step.draws) == own.draws
            assert step.redrawn or not own.redrawn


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
    after = torch.get_rng_state()
    d, e = (started(tiny(name)).state_dict() for name in CONTACTS)
    # The heads come after all others, and take nothing from the generator of the rest.
    assert after.equal(torch.get_rng_state())
    assert d.keys() == e.keys() and all(d[k].equal(e[k]) for k in d)
    assert list(d)[: len(c)] == list(c) and all(d[k].equal(c[k]) for k in c)
    heads = d.keys() - c.keys()
    assert heads and all(k.startswith("heads.") for k in heads)


def test_a_contact_is_as_likely_as_its_prior_before_the_network_learns():
    cfg = tiny(D)
    assert cfg.events is not None
    net, e = started(cfg), example()
    state = statistics_of(e).normalize(e.target())
    with torch.no_grad():
        said = net(
            type(state)(*(x[None] for x in state)),
            torch.tensor([0.5]),
            net.video(e.features),
            (True,) * 4,
        ).events
    prior = torch.tensor(cfg.events.prior).expand(e.frames, 3)
    torch.testing.assert_close(said.logits[0].sigmoid(), prior)
    assert not said.until.any() and not said.hitter.any()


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
    for name in (*ALL, *CONTACTS):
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
    for name in (A, B, D, E):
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


@pytest.mark.parametrize("name", CONTACTS)
def test_the_contacts_add_their_losses_to_those_of_c(name, monkeypatch):
    """With the same weights, noise and dropout. Early estimates count less for what
    needs a plausible one."""
    number = next(
        i for i in range(99) if len({d.kind for d in of_update(tiny(), i)}) == 3
    )
    e, found = example(frames=9), {}
    for condition in (C, name):
        run = updater(condition)
        awake(run.network)
        torch.manual_seed(1)
        found[condition] = objective.losses(
            run.network,
            run.fk,
            e,
            run.stats,
            draws := of_update(run.network.cfg, number),
            run.rng,
            run.redraw,
            film(e.frames),
            None if run.events is None else run.events.of(e),
        )
    cfg = tiny(name)
    assert (own := cfg.events) is not None
    share: dict[str, Callable[[float], float]] = dict(
        heatmap=lambda s: own.event_weight,
        tte=lambda s: own.event_weight * own.tte_weight,
        hitter=lambda s: own.hitter_weight,
        reach=partial(operator.mul, own.reach_weight),
    )
    if name == E:
        for key in ("velocity", "dynamics", "bounce", "contact", "floor"):
            weight = getattr(cfg.physics, f"{key}_weight")
            share[key] = partial(operator.mul, weight)

    def compare(own, base, s):
        assert base.keys() < own.keys()
        for key in base.keys() - {"total"}:
            assert own[key].equal(base[key]), key
        added = 0.0
        for key, weight in share.items():
            value = own[f"weighted_{key}"]
            assert value.item() == pytest.approx(weight(s) * own[key].item())
            added += value.item()
        assert own["total"].item() == pytest.approx(base["total"].item() + added)
        assert own.keys() == base.keys() | share.keys() | {"reach_m"} | {
            f"weighted_{key}" for key in share
        }

    for i, d in enumerate(draws):
        compare(found[name].first[i], found[C].first[i], d.s)
        if d.s > 0:
            compare(found[name].second[i], found[C].second[i], d.s)
    terms = [*found[name].first, *found[name].second.values()]
    active = {k for k in share if any(t[k] > 0 for t in terms)}
    assert active >= share.keys() - {"bounce", "contact", "floor"}
    counts = found[name].counts
    assert found[C].counts is None and counts is not None and counts["reaches"] == 1


@pytest.mark.parametrize("name", CONTACTS)
def test_what_is_learned_of_the_contacts_reaches_the_weights_that_all_share(name):
    e, run = example(frames=9), updater(name)
    awake(run.network)
    found = objective.losses(
        run.network,
        run.fk,
        e,
        run.stats,
        of_update(run.network.cfg, 0),
        run.rng,
        run.redraw,
        film(e.frames),
        EveryClip().of(e),
    )
    parts = {k.removeprefix("weighted_") for k in found.first[0] if "weighted" in k}
    shared = run.network.layers[0].video.key.weight
    velocity, heads = run.network.ball_out.weight, run.network.heads
    assert heads is not None
    said = {"heatmap", "tte", "hitter"}
    for part in parts - {"bounce", "contact", "floor"}:
        run.network.zero_grad()
        value = sum(t[f"weighted_{part}"] for t in found.first)
        value.backward(retain_graph=True)
        assert shared.grad.any(), part
        # The heads learn from what they say, and the scene from where things are.
        assert (velocity.grad is None or not velocity.grad.any()) == (part in said)
        assert any(p.grad is not None and p.grad.any() for p in heads.parameters()) == (
            part in said
        )


def test_the_contacts_are_there_with_their_heads_and_only_then():
    e = example()
    for name in (D, C):
        run = updater(name)
        run.events = EveryClip() if name == C else None
        with pytest.raises(ValueError, match="needed with the heads for them"):
            run.step(e, frames_for(name, e.frames))


@pytest.mark.parametrize("name", CONTACTS)
def test_what_is_said_of_the_contacts_changes_no_sample(name):
    e = example(slots=SINGLES)
    places = drawing_steps(16, "every-4")
    clip = clip_of(e, statistics_of(e), CPU)
    found = {}
    for condition in (C, name):
        net = awake(started(tiny(condition)))
        films = frames_for(condition, e.frames)
        found[condition] = sample(
            net, Sticks(), clip, e.frames, 0, 16, places, Renderer(), films
        )
    pairs = zip(found[C].scene, found[name].scene, strict=True)
    assert all(a.equal(b) for a, b in pairs)
    said = found[name].events
    assert found[C].events is None and said is not None
    assert said.logits.shape == said.until.shape == (e.frames, 3)
    assert said.hitter.shape == (e.frames, 2) and said.logits.std(0).min() > 0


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
