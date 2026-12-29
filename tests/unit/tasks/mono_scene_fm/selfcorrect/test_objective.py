from dataclasses import replace

import numpy as np
import pytest
import torch

from src.tasks.mono_scene_fm.models.state import Scene
from src.tasks.mono_scene_fm.selfcorrect import objective
from src.tasks.mono_scene_fm.selfcorrect.geometry import points
from src.tasks.mono_scene_fm.selfcorrect.network import SceneNetwork
from src.tasks.mono_scene_fm.selfcorrect.objective import Losses, losses
from tests.support.tasks.mono_scene_fm.selfcorrect import (
    CPU,
    DOUBLES,
    SINGLES,
    Renderer,
    Sticks,
    awake,
    draw,
    example,
    film,
    gradients,
    names_behind,
    statistics_of,
    tiny,
)

FEEDBACK = ["player_points", "ball_points"]
PICTURE = ["redrawn", "change"]


@pytest.fixture
def net() -> SceneNetwork:
    torch.manual_seed(0)
    return awake(SceneNetwork(tiny()))


def run(net, kinds, e=None, seed=0, renderer=None, regularized=False) -> Losses:
    e = e or example()
    draws = [draw(net.cfg, s, kind) for s, kind in kinds]
    rng = torch.Generator().manual_seed(seed)
    return losses(
        net,
        Sticks(),
        e,
        statistics_of(e),
        draws,
        rng,
        renderer or Renderer(),
        film(e.frames),
        regularized=regularized,
    )


def test_the_loss_of_a_new_network_is_that_of_the_velocity_and_of_pure_noise():
    """It predicts v = 0: the estimate is the state itself, at s = 0 pure noise."""
    torch.manual_seed(0)
    net, e = SceneNetwork(tiny()), example(frames=3, slots=SINGLES)
    found = run(net, [(0.0, "alone")], e)
    rng = torch.Generator().manual_seed(0)
    eps = objective.noise(1, 3, 2, rng)
    stats, who = statistics_of(e), [0, 2]
    x = stats.normalize(e.target())
    v = Scene(
        x.ball - eps.ball[0],
        x.players[:, who] - eps.players[0],
        x.static[who] - eps.static[0],
    )
    terms = found.first[0]
    torch.testing.assert_close(terms["ball"], v.ball.square().mean())
    torch.testing.assert_close(terms["pelvis"], v.players[..., :3].square().mean())
    torch.testing.assert_close(terms["root"], v.players[..., 3:9].square().mean())
    torch.testing.assert_close(terms["body"], v.players[..., 9:].square().mean())
    torch.testing.assert_close(terms["static"], 0.1 * v.static.square().mean())
    parts = sum(terms[k] for k in ("ball", "pelvis", "root", "body", "static"))
    projected = terms["projection_ball"] + terms["projection_pelvis"]
    torch.testing.assert_close(
        terms["total"], parts + 40 * terms["fk"] + 0.5 * projected
    )
    assert found.total.equal(terms["total"]) and not found.second


def test_total_is_the_mean_of_draws_and_half_of_each_prediction(net):
    kinds = [(0.0, "alone"), (0.1, "projected"), (0.6, "projected"), (0.3, "redrawn")]
    found = run(net, kinds)
    assert sorted(found.second) == [1, 2, 3]
    each = [found.first[0]["total"]] + [
        (found.first[i]["total"] + found.second[i]["total"]) / 2 for i in (1, 2, 3)
    ]
    torch.testing.assert_close(found.total, torch.stack(each).mean())


def test_four_draws_at_once_are_four_draws_one_by_one(net, monkeypatch):
    """Losses and gradients, so that sharing the video changes nothing."""
    kinds = [(0.0, "alone"), (0.7, "projected"), (0.3, "redrawn"), (0.95, "redrawn")]
    run(net, kinds).total.backward()
    together = gradients(net)
    net.zero_grad()
    e = example()
    eps = objective.noise(4, e.frames, 4, torch.Generator().manual_seed(0))
    total = 0.0
    for i, kind in enumerate(kinds):
        one = Scene(*(x[i : i + 1] for x in eps))
        monkeypatch.setattr(objective, "noise", lambda *_, one=one: one)
        found = run(net, [kind], e).total / 4
        found.backward()
        total += float(found)
    for name, grad in gradients(net).items():
        assert (grad is None) == (together[name] is None), name
        if grad is not None:
            torch.testing.assert_close(grad, together[name], atol=1e-5, rtol=1e-3)
    assert total > 0


def test_only_the_first_prediction_runs_without_feedback(net, monkeypatch):
    calls = []
    real = SceneNetwork.forward

    def spy(self, state, *args, **kwargs):
        calls.append((len(state.ball), torch.is_grad_enabled(), "geometry" in kwargs))
        return real(self, state, *args, **kwargs)

    monkeypatch.setattr(SceneNetwork, "forward", spy)
    renderer = Renderer()
    run(net, [(0.0, "alone")] * 4, renderer=renderer)
    assert calls == [(4, True, False)] and not renderer.scenes
    calls.clear()
    # Two draws with feedback. Only the one after the first drawing looks back for it.
    run(net, [(0.0, "alone"), (0.2, "projected"), (0.3, "projected")])
    assert calls == [(3, True, False), (1, False, False), (2, True, True)]


def test_gradient_of_each_loss_reaches_what_it_should(net):
    def of(loss: torch.Tensor) -> dict[str, torch.Tensor | None]:
        net.zero_grad()
        loss.backward(retain_graph=True)
        return gradients(net)

    found = run(net, [(0.6, "redrawn")])
    feedback = names_behind(net, FEEDBACK)
    picture = names_behind(net, PICTURE)
    # 2 biases and 2 matrices in each, 4 matrices and a gain in each of 3 layers and the
    # projection of the drawing.
    assert (len(feedback), len(picture)) == (8, 17)
    first = of(found.first[0]["total"])
    second = of(found.second[0]["total"])
    behind = feedback | picture
    assert {k for k, g in first.items() if g is None} == behind
    # Everything learns from the second prediction, the projections of the feedback too.
    assert all(g is not None and bool(g.any()) for g in second.values())
    assert all(bool(g.any()) for g in first.values() if g is not None)
    # Without a drawing, whatever reads one has no gradient at all.
    plain = run(net, [(0.6, "projected"), (0.0, "alone")]).total
    after = of(plain)
    assert {k for k, g in after.items() if g is None} == picture


def test_the_first_prediction_learns_nothing_through_its_feedback(net, monkeypatch):
    """The second loss has the same gradient if the estimate comes from elsewhere."""
    kinds = [(0.6, "redrawn"), (0.8, "projected")]

    def second_gradient(found: Losses) -> dict[str, torch.Tensor | None]:
        net.zero_grad()
        sum(t["total"] for t in found.second.values()).backward()
        return gradients(net)

    seen = []
    real = points

    def record(fk, camera, scene):
        seen.append(Scene(*(x.clone() for x in scene)))
        assert not any(x.requires_grad for x in scene)
        return real(fk, camera, scene)

    monkeypatch.setattr(objective, "points", record)
    expected = second_gradient(run(net, kinds))
    fixed = iter(list(seen))
    monkeypatch.setattr(
        objective, "points", lambda fk, camera, scene: real(fk, camera, next(fixed))
    )
    found = second_gradient(run(net, kinds))
    for k, g in expected.items():
        torch.testing.assert_close(g, found[k])


def test_the_displacement_of_training_is_that_of_the_sampler(net, monkeypatch):
    seen = {}
    real = objective.values

    def record(now, drawn, times):
        seen["now"], seen["drawn"] = now, drawn
        seen["values"] = real(now, drawn, times)
        return seen["values"]

    monkeypatch.setattr(objective, "values", record)
    e = example()
    kinds = [(0.2, "projected"), (0.6, "projected"), (0.7, "redrawn")]
    run(net, kinds, e)
    change, moved = seen["values"][..., 3:5], seen["values"][..., 6]
    # Before the first drawing: none. Right after a drawing: valid, and exactly zero.
    assert not moved[0].any() and not change[0].any()
    assert moved[2].any() and not change[2].any()
    # In between: from the estimate at the start of step 8, with the same noise.
    stats = statistics_of(e)
    x = stats.normalize(e.target())
    eps = objective.noise(3, 5, 4, torch.Generator().manual_seed(0))
    s = torch.tensor([7 / 16])
    state = Scene(*(n[1:2] + s * (a - n[1:2]) for a, n in zip(x, eps, strict=True)))
    clip = objective.clip_of(e, stats, CPU)
    with torch.no_grad():
        v = net(state, s, net.video(clip.features), DOUBLES).velocity
    ends = stats.decode(objective.estimate(state, v, s))
    old = points(Sticks(), clip.camera, ends)
    keep = moved[1] > 0
    assert keep.any() and keep.equal(seen["now"].valid[1] & old.valid[0])
    expected = (seen["now"].uv[1] - old.uv[0]) / 32
    torch.testing.assert_close(change[1][keep], expected[keep], atol=2e-4, rtol=1e-3)
    assert change[1][keep].abs().max() > 0


def test_an_empty_slot_changes_nothing(net):
    kinds = [(0.0, "alone"), (0.4, "projected"), (0.5, "redrawn")]
    e = example(slots=SINGLES)
    other = {k: v.copy() for k, v in e.teacher.items()}
    for key in (
        "player_position",
        "root_6d",
        "body_6d",
        "player_weight",
        "player_pelvis_weight",
    ):
        other[key][:, [1, 3]] = 7.0
    for key in ("smpl_betas", "scale"):
        other[key][[1, 3]] = -5.0
    first, second = Renderer(), Renderer()
    a = run(net, kinds, e, renderer=first)
    b = run(net, kinds, replace(e, teacher=other), renderer=second)
    assert a.total.equal(b.total)
    assert first.scenes[0].pelvis.shape == (5, 2, 3)
    assert first.scenes[0].pelvis.equal(second.scenes[0].pelvis)


def test_a_time_without_a_teacher_has_no_loss_of_its_own(net):
    e = example()
    hidden = {k: v.copy() for k, v in e.teacher.items()}
    hidden["ball_weight"][:] = [1, 1, 0, 1, 1]
    hidden["player_weight"][2, 1] = 0  # a position without a pose
    changed = {k: v.copy() for k, v in hidden.items()}
    changed["ball_3d"][2] += 1
    changed["body_6d"][2, 1] += 1
    # The state holds the teacher too, so only pure noise compares equal states.
    a, b = (
        run(net, [(0.0, "alone")], replace(e, teacher=t)) for t in (hidden, changed)
    )
    assert a.total.equal(b.total)
    hidden["player_position"][2, 1] += 1
    assert not run(net, [(0.0, "alone")], replace(e, teacher=hidden)).total.equal(
        a.total
    )


def test_the_camera_changes_the_feedback_and_the_projected_loss_alone(net):
    e = example()
    moved = replace(e, table=dict(e.table, t=e.table["t"] + np.array([0.5, 0, 0])))
    a, b = (run(net, [(0.5, "projected")], x) for x in (e, moved))
    assert a.first[0]["ball"].equal(b.first[0]["ball"])
    assert not a.first[0]["projection_ball"].equal(b.first[0]["projection_ball"])
    assert not a.second[0]["ball"].equal(b.second[0]["ball"])


def test_a_drawing_needs_the_frames(net):
    e = example()
    with pytest.raises(ValueError, match="frames of the video"):
        losses(
            net, Sticks(), e, statistics_of(e), [draw(net.cfg, 0.5, "redrawn")],
            torch.Generator().manual_seed(0), Renderer(), None,
        )  # fmt: skip
