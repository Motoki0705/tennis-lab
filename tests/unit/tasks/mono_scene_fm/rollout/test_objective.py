"""The states, the estimates and the gradients between the steps of an update.

``watch`` keeps every call of the network, so what a step got is compared with what the
one before it gave.
"""

import math

import pytest
import torch

from src.tasks.mono_scene_fm.models.state import Scene
from src.tasks.mono_scene_fm.rollout.objective import (
    correcting,
    described,
    losses,
    mixed,
    seed_of,
)
from src.tasks.mono_scene_fm.rollout.terms import counted, spread_levels
from src.tasks.mono_scene_fm.rollout.uncertainty import bounded
from src.tasks.mono_scene_fm.selfcorrect.geometry import points
from src.tasks.mono_scene_fm.selfcorrect.objective import Teacher, clip_of, noise
from tests.support.tasks.mono_scene_fm.rollout import (
    MarkedRenderer,
    draw,
    lively,
    one_update,
    tables,
    tiny,
    watch,
)
from tests.support.tasks.mono_scene_fm.selfcorrect import (
    CPU,
    Sticks,
    camera_of,
    example,
    gradients,
    names_behind,
    statistics_of,
)

VIEW = example(7)
CLIP = clip_of(VIEW, statistics_of(VIEW), CPU)
TEACHER = Teacher.of(VIEW, CLIP)
K = 16


def noises(draws, seed=0):
    return noise(draws, 7, 4, torch.Generator(CPU).manual_seed(seed))


def row(scene, i):
    return Scene(*(x[i] for x in scene))


def line(a, b, s):
    return Scene(*((1 - s) * x + s * y for x, y in zip(a, b, strict=True)))


def moved(x, v, by):
    return Scene(*(a + by * b for a, b in zip(x, v, strict=True)))


def same(a, b, **tolerance):
    for x, y in zip(a, b, strict=True):
        torch.testing.assert_close(x, y, **(tolerance or dict(rtol=1e-5, atol=1e-5)))


def seen_by(clean):
    """Where the estimate is in the image, from its normal numbers."""
    return points(Sticks(), camera_of(VIEW), CLIP.stats.decode(clean))


def test_a_single_step_begins_on_the_path_to_the_teacher():
    network = lively()
    calls = watch(network)
    one_update(network, [draw("first", 1), draw("basic", 9)])
    (only,) = calls
    eps = noises(2)
    assert only.s.tolist() == [0, 0.5] and only.history is None
    same(row(only.state, 0), row(eps, 0))  # pure noise, as in the sampler
    same(row(only.state, 1), line(row(eps, 1), TEACHER.normal, 0.5))


def test_the_teacher_on_the_path_is_the_usual_velocity_and_elsewhere_leads_back():
    eps, s = noises(3), torch.tensor([0.0, 0.5, 15 / 16])
    end = Scene(*(x.expand(3, *x.shape) for x in TEACHER.normal))
    usual = Scene(*(b - a for a, b in zip(eps, end, strict=True)))
    same(correcting(mixed(eps, end, s), end, s), usual, rtol=1e-3, atol=1e-4)
    elsewhere = noises(3, seed=9)
    velocity = correcting(elsewhere, end, s)
    for i, left in enumerate((1, 0.5, 1 / 16)):
        same(
            moved(row(elsewhere, i), row(velocity, i), left),
            TEACHER.normal,
            rtol=1e-4,
            atol=1e-4,
        )


@pytest.mark.parametrize("t", [1, 3, 14])
def test_the_states_of_a_rollout(t):
    """First the noise again with the end that the head has seen, then a step of Euler."""
    network = lively()
    calls = watch(network)
    found = one_update(network, [draw("rollout", t)])
    head, second, third = calls
    eps = row(noises(1), 0)
    assert [float(x.s) * K for x in calls] == [t - 1, t, t + 1]
    same(row(head.state, 0), line(eps, TEACHER.normal, (t - 1) / K))
    same(row(second.state, 0), line(eps, row(head.clean, 0), t / K))
    same(
        row(third.state, 0),
        moved(row(second.state, 0), row(second.found.velocity, 0), 1 / K),
    )
    assert [(x.step, x.weight) for x in found.scored] == [(t + 1, 0.5), (t + 2, 0.5)]


def test_from_pure_noise_the_first_state_of_a_rollout_is_that_of_euler():
    network = lively()
    calls = watch(network)
    one_update(network, [draw("rollout", 1)])
    head, second, _ = calls
    same(
        row(second.state, 0),
        moved(row(head.state, 0), row(head.found.velocity, 0), 1 / K),
    )


def test_a_rollout_from_the_last_but_one_step_has_one_loss_of_full_weight():
    network = lively()
    calls = watch(network)
    found = one_update(network, [draw("rollout", 15)])
    assert [float(x.s) * K for x in calls] == [14, 15]
    assert [(x.step, x.weight) for x in found.scored] == [(16, 1)]
    torch.testing.assert_close(found.total, found.scored[0].terms["total"])


def test_the_head_is_as_in_the_sampler():
    """No gradient, no dropout and no left out layer, also in an update with all three."""
    network = lively()
    calls = watch(network)
    found = one_update(
        network, [draw("rollout", 3), draw("basic", 5, history=True)], key="update:1"
    )
    quiet, *scored = calls
    assert not quiet.with_gradient and not quiet.regularized
    assert not any(x.requires_grad for x in (*quiet.found.velocity, quiet.found.spread))
    assert all(x.with_gradient and x.regularized for x in scored)
    # Two heads, and then one state and two states with a loss.
    assert found.calls == dict(
        forward_states=5, forward_passes=3, backward_states=3, backward_passes=2
    )


@pytest.mark.parametrize("visual", [False, True])
@pytest.mark.parametrize("t, calls", [(1, 3), (14, 3), (15, 2)])
def test_a_rollout_makes_no_call_before_its_head(t, calls, visual):
    network = lively()
    seen = watch(network)
    one_update(network, [draw("rollout", t, visual=visual)])
    assert len(seen) == calls
    assert seen[0].history is None and not seen[0].redrawn


def test_what_every_step_reads_of_the_one_before_it():
    """Displacements begin at the head of a rollout, and nowhere for a single step."""
    network = lively()
    calls = watch(network)
    one_update(network, [draw("first", 1), draw("basic", 6, history=True)]
               + [draw("rollout", 4)])  # fmt: skip
    quiet, main, last = calls
    assert (quiet.s * K).tolist() == [4, 3]  # step 5 for the basic one, and the head
    assert main.read.rows == (1, 2) and last.read.rows == (0,)
    basic, head = (seen_by(row_of(quiet.clean, i)) for i in (0, 1))
    limits = network.cfg.log_variance
    for values, now, spread in (
        (main.read.values[0], basic, quiet.found.spread[0]),
        (main.read.values[1], head, quiet.found.spread[1]),
        (
            last.read.values[0],
            seen_by(row_of(main.clean, 2)),
            main.found.spread[2],
        ),
    ):
        there = now.valid[0]
        assert torch.equal(values[..., 5] == 1, there) and there.any()
        torch.testing.assert_close(
            values[there][:, 7:], bounded(spread, limits)[there], rtol=1e-4, atol=1e-5
        )
        torch.testing.assert_close(
            (values[..., 0][there] + 1) / 2 * 768 - 0.5,
            now.uv[0, ..., 0][there],
            rtol=1e-4,
            atol=1e-2,
        )
    assert not main.read.values[0, ..., 6].any()
    first = main.read.values[1]
    assert torch.equal(first[..., 6], first[..., 5]) and not first[..., 3:5].any()
    second = last.read.values[0]
    both = second[..., 6] == 1
    assert torch.equal(both, seen_by(row_of(main.clean, 2)).valid[0] & head.valid[0])
    change = (seen_by(row_of(main.clean, 2)).uv - head.uv)[0]
    torch.testing.assert_close(
        second[both][:, 3:5] * 32, change[both], rtol=1e-3, atol=1e-2
    )


def row_of(scene, i):
    return Scene(*(x[[i]].detach() for x in scene))


def test_a_drawing_is_read_once_and_changes_nothing_else_that_is_read():
    """The displacements begin at the head with and without one."""
    found = {}
    for visual in (False, True):
        network, renderer = lively(), MarkedRenderer()
        calls = watch(network)
        one_update(network, [draw("rollout", 4, visual=visual)], redraw=renderer)
        found[visual] = calls
        assert len(renderer.scenes) == visual
        assert [list(x.redrawn) for x in calls] == [[], [0] if visual else [], []]
    for a, b in zip(*(x[1].read.points for x in found.values()), strict=True):
        assert torch.equal(a, b)
    assert torch.equal(*(x[1].read.values for x in found.values()))
    assert not torch.equal(*(x[1].found.spread for x in found.values()))
    # What the head says about the contacts of its own scene.
    head = found[True][0]
    shot = head.found.events.logits[0, :, 0].sigmoid()
    share = head.found.events.hitter[0].softmax(-1)
    torch.testing.assert_close(renderer.marks[0].hitter, shot[:, None] * share)
    metres = CLIP.stats.decode(head.clean)
    torch.testing.assert_close(renderer.scenes[0].ball, metres.ball[0])


def test_an_estimate_changes_what_a_single_step_reads_and_not_where_it_begins():
    """In a rollout the same estimate is in the state and in what is read."""
    states = {}
    for history in (False, True):
        network = lively()
        calls = watch(network)
        one_update(network, [draw("basic", 7, history=history)])
        states[history] = calls[-1].state
        steps = [round(float(x.s[0]) * K) + 1 for x in calls]
        assert steps == ([6, 7] if history else [7])
    assert all(torch.equal(a, b) for a, b in zip(*states.values(), strict=True))


def test_the_likelihood_reaches_both_heads_and_the_body():
    network = lively()
    found = one_update(network, [draw("first", 1)])
    found.scored[0].terms["weighted_nll"].backward()
    every = gradients(network)
    grads = {k: v for k, v in every.items() if v is not None}
    for part in (
        "ball_spread",
        "player_spread",
        "ball_out",
        "player_out",
        "static_out",
    ):
        assert grads[f"{part}.weight"].abs().max() > 0, part
    body = [k for k in names_behind(network, ("video", "scene", "ffn", "modulate"))]
    assert all(grads[k].abs().max() > 0 for k in body)
    assert all(every[k] is None for k in names_behind(network, ("heads",)))


def test_no_gradient_goes_from_one_step_to_the_one_before_it():
    network = lively()
    calls = watch(network)
    found = one_update(network, [draw("rollout", 4, visual=True)])
    _, second, third = calls
    outputs = [*second.found.velocity, *second.found.events[:1], second.found.spread]
    later = found.scored[1]
    assert later.step == 6
    back = torch.autograd.grad(
        later.terms["total"], outputs, allow_unused=True, retain_graph=True
    )
    assert all(x is None for x in back)
    for read in (*third.state, third.read.values, third.read.points.uv):
        assert not read.requires_grad
    own = torch.autograd.grad(
        found.scored[0].terms["total"], outputs, allow_unused=True, retain_graph=True
    )
    assert all(x is not None and x.abs().max() > 0 for x in own)
    # What reads the estimate does learn from the step that reads it.
    later.terms["total"].backward()
    grads = {k: v for k, v in gradients(network).items() if v is not None}
    for part in ("ball_points", "player_points", "told"):
        for name in names_behind(network, (part,)):
            assert grads[name].abs().max() > 0


def test_the_terms_of_a_loss_and_how_they_count_at_their_time():
    network = lively(tiny(nll_weight=0.01))
    cfg = network.cfg
    found = one_update(network, [draw("basic", 9), draw("rollout", 12)])
    for x, time in zip(found.scored, (8 / 16, 12 / 16, 13 / 16), strict=True):
        terms = {k: float(v.detach()) for k, v in x.terms.items()}
        reach = cfg.events.reach_weight * time
        assert terms["weighted_reach"] == pytest.approx(reach * terms["reach"])
        for name in ("velocity", "dynamics", "bounce", "contact", "floor"):
            weight = getattr(cfg.physics, f"{name}_weight") * time
            assert terms[f"weighted_{name}"] == pytest.approx(weight * terms[name])
        assert terms["heatmap"] > 0
        weight = cfg.events.event_weight
        assert terms["weighted_heatmap"] == pytest.approx(weight * terms["heatmap"])
        assert terms["weighted_nll"] == pytest.approx(0.01 * terms["nll"])
        state = terms["weighted_foot_state"]
        assert state == pytest.approx(cfg.feet.state_weight * terms["foot_state"])
        for name, weight in cfg.player_weights:
            loss = weight * time * terms[f"player_{name}"]
            assert terms[f"weighted_player_{name}"] == pytest.approx(loss)
            assert terms[f"player_{name}_targets"] > 0 and loss > 0
        assert terms["reach"] > 0 and terms["reach_targets"] == 1
        counted = sum(v for k, v in terms.items() if k.startswith("weighted_"))
        pixels = terms["projection_ball"] + terms["projection_pelvis"]
        # The groups of the velocity, as E035 has them. The static one is at 0.1 there.
        velocity = sum(terms[k] for k in ("ball", "pelvis", "root", "body", "static"))
        assert terms["total"] == pytest.approx(
            velocity + 40 * terms["fk"] + 0.5 * pixels + counted
        )
    weights = [x.weight * float(x.terms["total"].detach()) for x in found.scored]
    assert float(found.total.detach()) == pytest.approx(sum(weights) / 2)
    log = described(found)
    assert {"basic/total", "rollout_1/total", "rollout_2/nll"} <= log.keys()
    torch.testing.assert_close(log["rollout_2/total"], found.scored[2].terms["total"])


def test_the_likelihood_is_of_every_point_with_a_teacher():
    """7 times, of which the ball has 6. Nobody is without a pose."""
    found = one_update(lively(), [draw("first", 1)])
    terms = {k: float(v.detach()) for k, v in found.scored[0].terms.items()}
    counts = {
        (kind, part): terms[f"nll_{kind}_{part}_points"]
        for kind in ("image", "depth")
        for part in ("ball", "joints")
    }
    assert counts["depth", "ball"] == 6 and counts["depth", "joints"] == 7 * 4 * 22
    assert 0 < counts["image", "ball"] <= 6
    means = sum(
        sum(terms[f"nll_{kind}_{p}"] * counts[kind, p] for p in ("ball", "joints"))
        / sum(counts[kind, p] for p in ("ball", "joints"))
        for kind in ("image", "depth")
    )
    assert terms["nll"] == pytest.approx(means, rel=1e-4)
    assert terms["nll_targets"] == sum(counts.values())


def test_the_likelihood_of_a_known_error():
    """All points 3 m deeper than the teacher and as sure as a variance of 4."""
    network = lively()
    a = math.log(4) / math.log(64)
    raw = math.log((1 + a) / (1 - a))
    with torch.no_grad():
        for head in (network.ball_spread, network.player_spread):
            head.weight.zero_()
            head.bias.fill_(raw)
    calls = watch(network)
    terms = one_update(network, [draw("first", 1)]).scored[0].terms
    metres = CLIP.stats.decode(calls[0].clean)
    truth = TEACHER.physical
    # The camera looks along +Y from Y = -20.
    error = (metres.ball[0, :, 1] - truth.ball[:, 1])[TEACHER.weights.ball > 0]
    expected = (error.square() / 4 + math.log(4)).mean() / 2
    torch.testing.assert_close(terms["nll_depth_ball"], expected, rtol=1e-3, atol=1e-4)
    for name in ("image_ball", "depth_joints"):
        level = float(terms[f"log_variance_{name}"])
        assert level == pytest.approx(math.log(4), rel=1e-4)


def test_a_loss_without_a_target_is_told_from_a_perfect_one():
    """It adds nothing, whatever its weight is, and the count says why."""
    value, one = torch.tensor(0.5), torch.tensor(1)
    none = counted("slide", torch.zeros(()), 0 * one, 3.0)
    some = counted("slide", value, 4 * one, 3.0)
    assert {k: float(v) for k, v in none.items()} == dict(
        slide=0, slide_targets=0, weighted_slide=0
    )
    assert {k: float(v) for k, v in some.items()} == dict(
        slide=0.5, slide_targets=4, weighted_slide=1.5
    )


def test_how_many_variances_are_near_an_end_of_their_range():
    """Within a twentieth of it: 2 log 64 / 20 = 0.416."""
    limit = math.log(64)
    logs = torch.zeros(4, 3, 2)
    logs[0, 0] = torch.tensor([-limit + 0.41, limit - 0.41])
    logs[1, 0] = torch.tensor([-limit + 0.42, limit - 0.42])
    logs[:2, 1:, 1] = -limit
    valid = torch.ones_like(logs, dtype=torch.bool)
    valid[3, 0] = False
    levels = spread_levels(logs, valid, (-limit, limit))
    assert {k: float(v) for k, v in levels.items() if "fraction" in k and v > 0} == (
        pytest.approx(
            dict(
                lowest_fraction_image_ball=1 / 3,
                highest_fraction_depth_ball=1 / 3,
                lowest_fraction_depth_joints=1 / 2,
            )
        )
    )


def test_dropout_has_numbers_of_its_own_in_every_pass():
    cfg = tiny()
    seeds = {seed_of(cfg, key, part) for key in ("a", "b") for part in ("main", "last")}
    assert len(seeds) == 4

    def first_losses(draws):
        found = one_update(lively(), draws, key="update:3").scored
        return [x.terms["total"] for x in found if x.draw.kind == "basic"]

    # A rollout beside it, with two more passes, leaves a single step as it was.
    a = first_losses([draw("basic", 5), draw("basic", 7)])
    b = first_losses([draw("basic", 5), draw("rollout", 6)])
    torch.testing.assert_close(a[0], b[0])


def test_a_drawing_needs_the_frames():
    with pytest.raises(ValueError, match="needs the frames"):
        losses(
            lively(),
            Sticks(),
            VIEW,
            statistics_of(VIEW),
            [draw("rollout", 2, visual=True)],
            torch.Generator(CPU).manual_seed(0),
            MarkedRenderer(),
            None,
            tables(),
            key=None,
        )
