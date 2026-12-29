"""The losses of the contacts and of the flights, on a rally whose truth is known."""

from dataclasses import replace

import pytest
import torch

from src.tasks.mono_scene_fm.selfcorrect.contacts import BOUNCE, SHOT, of_view
from src.tasks.mono_scene_fm.selfcorrect.network import Events
from src.tasks.mono_scene_fm.selfcorrect.physics import (
    at_contacts,
    event_losses,
    physics_losses,
    reach_loss,
)
from tests.support.tasks.mono_scene_fm.rally import (
    DRAG,
    FIRST,
    FRAMES,
    RADIUS,
    RETURN,
    SERVE,
    ball_of,
    clip,
    clock,
    known,
    path,
    rally,
    settings,
)
from tests.support.tasks.mono_scene_fm.selfcorrect import CPU

TIME = torch.tensor(clock())
EVENTS, PHYSICS = settings()


@pytest.fixture(scope="module")
def world():
    e = rally()
    return ball_of(e), of_view(known(), e, (0, 1, 2, 3), EVENTS, PHYSICS, CPU)


def flight(ball, targets, truth=None, **changes):
    cfg = PHYSICS.model_copy(update=changes)
    at = at_contacts(ball, targets, DRAG)
    terms = physics_losses(
        ball, ball if truth is None else truth, at, targets, cfg, DRAG
    )
    return {name: float(value) for name, value in terms.items()}


def test_the_ball_at_a_contact_comes_from_both_flights(world):
    ball, targets = world
    at = at_contacts(ball, targets, DRAG)
    truth = torch.tensor(path([SERVE, FIRST, RETURN, 160.3]))
    for e in range(4):
        for side in range(2):
            if targets.sides[e, side]:
                gap = at.place[e, side] - truth[e]
                assert gap.norm() < 0.004
            else:
                assert not at.place[e, side].any() and not at.velocity[e, side].any()
    down, up = at.velocity[1, :, 2]
    assert down < -3 and up / -down == pytest.approx(0.75, abs=0.01)
    # Without the drag, a ball at 30 m/s is taken to arrive somewhere else.
    straight = at_contacts(ball, targets, 0.0)
    assert (straight.place[0, 1] - truth[0]).norm() > 0.01


def test_the_true_rally_costs_nothing_at_its_hits_and_bounces(world):
    ball, targets = world
    found = flight(ball, targets)
    assert found["velocity"] == found["floor"] == 0
    # Also across the step of half the length, which is in the first flight.
    assert targets.bent[39:43].any()
    assert found["dynamics"] < 1e-4 and found["contact"] < 1e-3
    assert found["bounce"] < 2e-3
    # With equal steps assumed, that same step looks like a blow.
    equal = targets._replace(seconds=torch.arange(FRAMES) / 30.0)
    assert flight(ball, equal)["dynamics"] > 100 * found["dynamics"]


def test_a_flight_that_is_not_one_costs(world):
    ball, targets = world
    clean = flight(ball, targets)
    shaken = ball.clone()
    shaken[torch.arange(FRAMES) // PHYSICS.stride % 2 == 0, 1] += 0.02
    assert flight(shaken, targets, ball)["dynamics"] > clean["dynamics"] + 1e-2
    # Every other frame aside: a difference over two frames cannot see that, but the
    # velocity from one frame to the next does.
    shaken = ball.clone()
    shaken[::2, 1] += 0.02
    found = flight(shaken, targets, ball)
    assert (found["dynamics"] > clean["dynamics"] + 1e-2) == (PHYSICS.stride % 2 == 1)
    assert found["velocity"] > 5e-3
    # Without gravity: the chord between the ends of a flight.
    hanging = ball.clone()
    inside = (TIME > SERVE) & (TIME < FIRST)
    share = ((TIME[inside] - SERVE) / (FIRST - SERVE))[:, None]
    ends = torch.tensor(path([SERVE, FIRST]), dtype=torch.float32)
    hanging[inside] = (ends[0] + share * (ends[1] - ends[0])).float()
    assert flight(hanging, targets, ball)["dynamics"] > clean["dynamics"] + 1e-3
    # A constant shift has the right velocity, and is no matter of these two.
    moved = flight(ball + torch.tensor([0.5, 0, 0]), targets, ball)
    assert moved["velocity"] == pytest.approx(0, abs=1e-9)
    assert moved["dynamics"] == pytest.approx(clean["dynamics"], abs=1e-5)


def test_a_wrong_ball_of_the_teacher_is_no_target_for_the_velocity(world):
    """Estimated balls and those beside a kink may be anywhere. The true rally pays for
    them only where nobody has marked them."""
    ball, targets = world
    e, guess = rally(), (28, 29)
    wrong = ball.clone()
    wrong[list(guess)] += 0.5
    wrong[60:62] -= 0.5
    assert flight(ball, targets, wrong)["velocity"] > 0.1
    table = clip() | dict(
        disorder=[dict(first=float(TIME[60]), last=float(TIME[61]), reason="kink")]
    )
    who = 0, 1, 2, 3
    marked = of_view(known(table, estimated=guess), e, who, EVENTS, PHYSICS, CPU)
    found = flight(ball, marked, wrong)
    assert found == flight(ball, targets) and found["velocity"] == 0


def test_a_contact_smoothed_away_is_not_rewarded(world):
    """The speed may jump there. A ball that turns in advance is what costs."""
    ball, targets = world
    clean = flight(ball, targets)
    smooth = ball.clone()
    for _ in range(12):
        smooth[1:-1] = (smooth[:-2] + 2 * smooth[1:-1] + smooth[2:]) / 4
    found = flight(smooth, targets, ball)
    for name in ("velocity", "dynamics", "bounce", "contact"):
        assert found[name] > clean[name] + 1e-4, name


def test_differences_of_one_flight_never_reach_into_another(world):
    """Everything after a contact moves away. No difference before it or after it may
    notice, and only the two sides of that contact no longer meet."""
    ball, targets = world
    moved = ball + (TIME > RETURN)[:, None] * torch.tensor([3.0, 0, 0])
    a, b = flight(ball, targets), flight(moved, targets, ball)
    assert b["velocity"] == pytest.approx(0, abs=1e-9)
    assert b["dynamics"] == pytest.approx(a["dynamics"], abs=1e-5)
    assert b["bounce"] == pytest.approx(a["bounce"], abs=1e-5)
    assert b["contact"] > 1

    # Frames beside a contact get no gradient from the differences.
    x = ball.clone().requires_grad_()
    at = at_contacts(x, targets, DRAG)
    terms = physics_losses(x, ball + torch.randn(FRAMES, 3), at, targets, PHYSICS, DRAG)
    (grad,) = torch.autograd.grad(terms["velocity"] + terms["dynamics"], x)
    touched = grad.abs().sum(1) > 0
    contacts = torch.tensor([SERVE, FIRST, RETURN, 160.3])
    near = (TIME[:, None] - contacts).abs().amin(1) < PHYSICS.clear * 59.94
    assert touched.sum() > 60 and not touched[near | (TIME < SERVE)].any()


def test_a_bounce_turns_the_ball_at_its_radius_above_the_ground(world):
    ball, targets = world
    clean = flight(ball, targets)["bounce"]
    after = (TIME > FIRST) & (TIME < RETURN)

    def bounced(change):
        x = ball.clone()
        x[after] = change(x[after]).float()
        return flight(x, targets, ball)["bounce"]

    def slower(x):
        since = ((TIME[after] - FIRST) / 59.94)[:, None]
        return x - since * torch.tensor([0, 0, 1.5])

    assert bounced(slower) > clean + 0.05
    # Within the range of bounces that is allowed, it is as good as the true one.
    x = ball.clone()
    x[after] = slower(x[after]).float()
    free = flight(x, targets, ball, restitution=(0.4, 0.9))["bounce"]
    assert free == pytest.approx(clean, abs=5e-3)
    # Too high above the ground, and falling on through it.
    assert flight(ball + torch.tensor([0, 0, 0.2]), targets, ball)["bounce"] > 1
    through = bounced(lambda x: x * torch.tensor([1, 1, -1.0]))
    assert through > clean + 1


def test_only_a_ball_in_play_below_the_ground_is_lifted(world):
    ball, targets = world
    x = ball.clone()
    x[30, 2], x[2, 2] = -0.2, -5.0  # the second one before the serve
    assert not targets.play[2]
    x.requires_grad_()
    at = at_contacts(x, targets, DRAG)
    floor = physics_losses(x, ball, at, targets, PHYSICS, DRAG)["floor"]
    expected = (RADIUS + 0.2) ** 2 / float(targets.play.sum())
    assert float(floor.detach()) == pytest.approx(expected, rel=1e-4)
    (grad,) = torch.autograd.grad(floor, x)
    assert grad[30, 2] < 0 and grad.count_nonzero() == 1
    assert flight(x.detach(), targets, ball, floor_allowance=0.3)["floor"] == 0


def wrists_at(world, metres, hand=0):
    """The hitters of both shots hold this wrist so far from the ball."""
    ball, targets = world
    at = at_contacts(ball, targets, DRAG)
    sides = targets.sides[:, :, None]
    place = (at.place * sides).sum(1) / sides.sum(1)
    wrists = torch.full((FRAMES, 4, 2, 3), 50.0)
    for e, player in ((0, 1), (2, 2)):
        wrists[:, player, hand] = place[e] + torch.tensor([metres, 0, 0])
    return at, wrists


def test_a_ball_in_reach_costs_nothing_and_one_out_of_reach_more_and_more(world):
    ball, targets = world
    both = targets._replace(reach_hands=torch.ones(2, 2, dtype=torch.bool))
    least, most = EVENTS.reach
    for metres in (least + 1e-4, 0.6, most - 1e-4):
        at, wrists = wrists_at(world, metres)
        loss, distance = reach_loss(at, wrists, both, EVENTS)
        assert float(loss) == pytest.approx(0, abs=1e-6)
        assert float(distance) == pytest.approx(metres, abs=1e-4)

    def cost(metres):
        at, wrists = wrists_at(world, metres)
        return float(reach_loss(at, wrists, both, EVENTS)[0])

    assert 0 < cost(most + 0.05) < cost(most + 0.1) < cost(most + 0.4)
    assert 0 < cost(least - 0.1) < cost(least - 0.3)

    # The hand is known: that the other one is in reach does not help.
    at, wrists = wrists_at(world, 0.6, hand=0)
    assert reach_loss(at, wrists, targets, EVENTS)[0] > 1  # the serve is by the right
    alone = targets._replace(reach_weight=torch.tensor([0.0, 1.0]))
    assert reach_loss(at, wrists, alone, EVENTS)[0] == 0  # the return by the left
    # Nor that another player is.
    others = wrists.clone()
    others[:, [0, 3]] = wrists[:, [2]]
    others[:, 2] = 50.0
    assert reach_loss(at, others, both, EVENTS)[0] > 1


def test_reach_moves_the_ball_and_the_arm_towards_each_other(world):
    ball, targets = world
    x = ball.clone().requires_grad_()
    _, wrists = wrists_at(world, 1.5)
    wrists.requires_grad_()
    both = targets._replace(reach_hands=torch.ones(2, 2, dtype=torch.bool))
    loss, _ = reach_loss(at_contacts(x, targets, DRAG), wrists, both, EVENTS)
    ball_grad, arm_grad = torch.autograd.grad(loss, (x, wrists))
    # The wrist is at +x of the ball. A step goes against the gradient.
    assert ball_grad[:, 0].sum() < 0 < arm_grad[..., 0].sum()
    moved = arm_grad.abs().sum((0, 3)) > 0
    assert moved.tolist() == [[False] * 2, [True, False], [True, False], [False] * 2]
    # Only the frames around the contact, and of the ball those of its flights.
    assert (arm_grad.abs().sum((1, 2, 3)) > 0).sum() == 4
    # That of the serve is on one side, and that of the return on both.
    most = 3 * EVENTS.side_window * 30 + 1  # one step has half the length
    assert 2 * most / 3 < (ball_grad.abs().sum(1) > 0).sum() <= most


def said(targets, sure=12.0):
    """The truth, as the heads would say it."""
    logits = torch.logit(targets.heat.clamp(1e-6, 1 - 1e-6)).clamp(-sure, sure)
    hitter = torch.zeros(FRAMES, 4)
    hitter[:, :] = torch.tensor([0.0, sure, 0, 0])
    hitter[TIME > FIRST] = torch.tensor([0.0, 0, sure, 0])
    return Events(logits, targets.until.clone(), hitter)


def test_what_is_said_of_contacts_and_hitters_is_compared_with_the_table(world):
    _, targets = world
    right = said(targets)
    best = {k: float(v) for k, v in event_losses(right, targets, EVENTS).items()}
    assert best["tte"] == 0 and best["hitter"] < 1e-4

    def loss(name, **changes):
        found = event_losses(right._replace(**changes), targets, EVENTS)
        others = {k for k in best if k != name}
        assert all(float(found[k]) == pytest.approx(best[k]) for k in others)
        return float(found[name])

    # A contact at another time, a kind taken for another one, and one that is missed.
    late = right.logits.roll(5, 0)
    assert loss("heatmap", logits=late) > best["heatmap"] + 0.5
    swapped = right.logits[:, [BOUNCE, SHOT, 2]]
    assert loss("heatmap", logits=swapped) > best["heatmap"] + 0.5
    missed = torch.full_like(right.logits, -12.0)
    assert loss("heatmap", logits=missed) > best["heatmap"] + 0.5
    # What is said of unknown times does not matter.
    unknown = right.logits.clone()
    unknown[targets.heat_weight == 0] = 9.0
    assert (targets.heat_weight == 0).any()
    assert loss("heatmap", logits=unknown) == best["heatmap"]

    assert loss("tte", until=-right.until) > 0.1
    # The partner, and a player of the other side.
    for swap in ([1, 0, 3, 2], [2, 3, 0, 1]):
        assert loss("hitter", hitter=right.hitter[:, swap]) > 5
    # The scores only count around the shots.
    elsewhere = right.hitter.clone()
    elsewhere[targets.hit_times.sum(0) == 0] = 0
    assert loss("hitter", hitter=elsewhere) == best["hitter"]


def test_a_hitter_known_by_side_may_be_either_partner(world):
    table = clip()
    table["events"][0] |= dict(hitter=None, hitter_state="side_only")
    e = rally()
    targets = of_view(known(table), e, (0, 1, 2, 3), EVENTS, PHYSICS, CPU)
    right = said(targets)

    def loss(scores):
        hitter = right.hitter.clone()
        hitter[TIME < FIRST] = torch.tensor(scores)
        found = event_losses(right._replace(hitter=hitter), targets, EVENTS)
        return float(found["hitter"])

    assert loss([12.0, 0, 0, 0]) == pytest.approx(loss([0, 12.0, 0, 0]))
    assert loss([6.0, 6.0, 0, 0]) < 0.01 < 2 < loss([0, 0, 12.0, 0])


@pytest.mark.parametrize("flights", [[], [[SERVE, FIRST]]])
def test_without_targets_a_loss_is_zero_and_moves_nothing(flights):
    e = rally()
    if not flights:
        e.teacher["ball_in_play"] = e.teacher["ball_in_play"] & False
    nothing: dict[str, list] = dict(shot=[], bounce=[], net=[])
    table = dict(known=nothing, events=[], flights=flights, disorder=[])
    targets = of_view(known(table), e, (0, 1, 2, 3), EVENTS, PHYSICS, CPU)
    x = (ball_of(e) + 1).requires_grad_()
    wrists = torch.randn(FRAMES, 4, 2, 3, requires_grad=True)
    heads = Events(*(torch.randn(FRAMES, n, requires_grad=True) for n in (3, 3, 4)))
    at = at_contacts(x, targets, DRAG)
    terms = event_losses(heads, targets, EVENTS)
    terms["reach"] = reach_loss(at, wrists, targets, EVENTS)[0]
    terms |= physics_losses(x, ball_of(e), at, targets, PHYSICS, DRAG)
    some = {k for k, v in terms.items() if v != 0}
    # The flight has differences of its own, also without the table's contacts.
    assert some <= ({"velocity", "dynamics"} if flights else set())
    torch.stack(list(terms.values())).sum().backward()
    for leaf in (x, wrists, *heads):
        assert leaf.grad is None or leaf.grad.isfinite().all()
        if not flights:
            assert leaf.grad is None or not leaf.grad.any()


@pytest.mark.parametrize("frames", [1, 2, 3, 4, 5])
def test_a_view_too_short_for_a_difference_has_none(frames):
    e = rally()
    first = int((TIME < SERVE + 6).sum())
    cut = slice(first, first + frames)
    keys = ("cam0_frame", "ball_3d", "ball_weight", "ball_in_play", "player_weight")
    e = replace(e, teacher={k: e.teacher[k][cut] for k in keys})
    targets = of_view(known(), e, (0, 1, 2, 3), EVENTS, PHYSICS, CPU)
    lag, w = max(PHYSICS.lags), PHYSICS.stride
    assert targets.move[-1].sum() == max(0, frames - lag)
    assert targets.bent.sum() == max(0, frames - 2 * w)
    assert not any(flight(ball_of(e), targets).values()) or frames > 2 * w
