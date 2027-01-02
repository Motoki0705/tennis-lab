"""The ratios behind the weights of the losses, and the rule for that of the likelihood."""

import math

import pytest
import torch

from src.tasks.mono_scene_fm.rollout.calibration import Calibration
from src.tasks.mono_scene_fm.rollout.config import load
from src.tasks.mono_scene_fm.rollout.gradients import (
    LOOKS,
    at_the_start,
    chosen,
    measure,
    nothing_is_drawn,
    percentiles,
    pulls,
    table,
    weight_of,
)
from src.tasks.mono_scene_fm.rollout.schedule import draws
from tests.support.tasks.mono_scene_fm.rollout import (
    draw,
    lively,
    one_update,
    tables,
    tiny,
)
from tests.support.tasks.mono_scene_fm.selfcorrect import (
    CPU,
    Sticks,
    example,
    statistics_of,
)

WEIGHTS = dict(
    nll="nll_weight",
    heatmap="event_weight",
    hitter="hitter_weight",
    reach="reach_weight",
    foot_state="state_weight",
    **{k: f"{k}_weight" for k in ("velocity", "floor")},
    **{k: k for k in ("player_pelvis", "player_turn", "player_turn_change")},
    **{k: k for k in ("player_floor", "player_slide")},
)


def weighted(**weights):
    """A network whose losses beside the basic ones have these weights, or none."""
    cfg = tiny()
    parts = {
        key: part.model_copy(
            update={
                k: weights.get(k, 0.0)
                for k in type(part).model_fields
                if k.endswith("_weight")
            }
        )
        for key, part in (("events", cfg.events), ("physics", cfg.physics))
    }
    parts["nll_weight"] = weights.get("nll_weight", 0.0)
    state = weights.get("state_weight", 0.0)
    parts["feet"] = cfg.feet.model_copy(update=dict(state_weight=state))
    names = type(cfg.player_weights).model_fields
    parts["player_weights"] = cfg.player_weights.model_copy(
        update={name: weights.get(f"player_{name}", 0.0) for name in names}
    )
    return lively(cfg.model_copy(update=parts))


def gradient(network, draws):
    """Of the whole loss, as an update takes it, in the layers that all losses share."""
    one_update(network, draws).total.backward()
    return torch.cat(
        [p.grad.flatten() for p in network.layers.parameters() if p.grad is not None]
    )


@pytest.mark.parametrize(
    "one", [draw("first", 1), draw("basic", 9, history=True), draw("rollout", 11)]
)
def test_a_norm_is_that_of_what_the_loss_adds_to_an_update(one):
    """However large the weights in the settings are. Time and shares count, and a rollout
    has two steps of one half each."""
    base = gradient(weighted(), [one])
    large = weighted(nll_weight=7.0, event_weight=9.0, dynamics_weight=3.0)
    found = pulls(large, one_update(large, [one]))
    assert found["base"]["norm"] == pytest.approx(base.norm().item(), rel=1e-4)
    # The flights are too short for the acceleration, for a contact and for a bounce from
    # both sides. The time until a contact counts within the heat map.
    assert found["terms"].keys() == WEIGHTS.keys() | {"tte"}
    for name, weight in WEIGHTS.items():
        added = (gradient(weighted(**{weight: 1.0}), [one]) - base).norm().item()
        norm = found["terms"][name]["norm"]
        assert norm == pytest.approx(added, rel=2e-3, abs=1e-7), name


def test_the_steps_of_a_rollout_by_themselves():
    network = weighted()
    found = pulls(network, one_update(network, [draw("rollout", 11)]))
    assert found["steps"] == [12, 13]
    assert found["roles"] == ["rollout_1", "rollout_2"]
    for i, step in enumerate(one_update(network, [draw("rollout", 11)]).scored):
        network.zero_grad()
        step.terms["total"].backward(retain_graph=True)  # no other loss counts
        grads = [p.grad for p in network.layers.parameters() if p.grad is not None]
        norm = torch.cat([g.flatten() for g in grads]).norm().item()
        assert found["base"]["norm_by_step"][i] == pytest.approx(norm, rel=1e-4)
        heads = network.ball_out, network.player_out, network.static_out
        grads = [p.grad.flatten() for head in heads for p in head.parameters()]
        norm = torch.cat(grads).norm().item()
        assert found["base"]["velocity_heads_by_step"][i] == pytest.approx(
            norm, rel=1e-4
        )
    # Two halves that do not point in the same direction.
    a, b = found["base"]["norm_by_step"]
    assert abs(a - b) / 2 < found["base"]["norm"] < (a + b) / 2


def row(nll, base=1.0, **changes):
    found = dict(
        roles=["first"],
        steps=[1],
        base=dict(norm=base, norm_by_step=[base]),
        terms=dict(nll=dict(norm=nll, norm_by_step=[nll])),
    )
    return found | changes


def test_the_weight_of_the_likelihood():
    """min(0.05 / P50, 0.30 / P95), with the percentiles by straight lines."""
    found = weight_of([row(2.0 * x, 2.0) for x in (1, 2, 3, 4, 5)])
    assert (found["p50"], found["p95"]) == pytest.approx((3, 4.8))
    assert found["weight"] == pytest.approx(0.05 / 3) and not found["capped"]
    # A few that are much larger limit it.
    found = weight_of([row(x) for x in (1, 1, 1, 1, 100)])
    assert found["p95"] == pytest.approx(80.2)
    assert found["weight"] == pytest.approx(0.3 / 80.2) and found["capped"]


def test_what_has_no_ratio_is_counted_and_left_out():
    rows = [
        *(row(1.0), row(3.0)),
        *(row(1.0, 0.0), row(math.inf), row(1.0, math.nan)),
        row(1.0, terms={}),
    ]
    found = weight_of(rows)
    assert (found["draws"], found["without_targets"]) == (6, 1)
    assert (found["left_out"], found["used"]) == (3, 2)
    assert found["p50"] == 2


@pytest.mark.parametrize("rows", [[], [row(0.0)] * 3, [row(1.0, 0.0)]])
def test_no_weight_without_a_positive_median(rows):
    found = weight_of(rows)
    assert found["weight"] is None and "no positive median" in found["reason"]


def test_the_table_is_by_what_came_before_and_by_step():
    rows = [
        row(1.0, steps=[4], roles=["basic"]),
        row(3.0, steps=[9], roles=["basic"]),
        dict(
            roles=["rollout_1", "rollout_2"],
            steps=[9, 10],
            base=dict(norm=1.0, norm_by_step=[2.0, 0.0]),
            terms=dict(nll=dict(norm=1.0, norm_by_step=[1.0, 1.0])),
        ),
    ]
    found = {(r["begun"], r["step"]): r for r in table(rows)}
    assert found["basic", None]["p50"] == 2 and found["basic", None]["used"] == 2
    assert found["basic", 9]["p50"] == 3
    assert found["rollout_1", 9]["p50"] == 0.5
    last = found["rollout_2", 10]
    assert (last["used"], last["left_out"], last["p50"]) == (0, 1, None)
    assert percentiles([]) == dict(p50=None, p95=None)


@pytest.mark.parametrize("name", ["run", "basic"])
def test_every_draw_of_a_look_is_measured_by_itself(name):
    network, view, look = weighted(), example(7), LOOKS[name]
    cfg, stats = network.cfg, statistics_of(view)
    saved: list[dict] = []
    known = Calibration(cfg.log_variance)
    arguments = network, Sticks(), stats, [(view, None)], tables(), look
    found = measure(*arguments, nothing_is_drawn, saved.append, known)
    expected = draws(cfg, f"gradients:{view.name}", look.rollout * cfg.rollout, 0.0)
    assert [(r["kind"], r["step"]) for r in found] == [
        (d.kind, d.step) for d in expected
    ]
    assert saved == found and {r["name"] for r in found} == {view.name}
    kinds = {r["kind"] for r in found}
    assert "rollout" in kinds if name == "run" else "rollout" not in kinds
    balls = {(r["kind"], r["begun"]): r for r in known.report() if r["part"] == "ball"}
    # Every prediction with a loss counts, a rollout with both of its steps.
    steps = sum(len(r["steps"]) for r in found)
    assert balls["depth", "all"]["points"] == 6 * steps


def test_the_looks_have_the_mix_of_the_end_of_the_rise():
    """First steps are 10 of 100 and the rollouts all others, as at update 40,000 of the
    run. Only the first steps have nothing to draw."""
    cfg = load()
    plain, drawn = (
        [d for i in range(500) for d in chosen(cfg, f"view {i}", LOOKS[name])]
        for name in ("run", "drawn")
    )
    kinds = [d.kind for d in plain]
    assert kinds.count("basic") == 0
    assert kinds.count("first") / len(kinds) == pytest.approx(0.1, abs=0.02)
    assert not any(d.visual for d in plain) and all(d.visual for d in drawn)
    rollouts = [d.step for d in plain if d.kind == "rollout"]
    assert [d.step for d in drawn] == rollouts
    # What the ratios are compared with earlier in the training has some of these draws.
    assert LOOKS["settled"]._replace(every=1, last=True) == LOOKS["run"]


def test_the_losses_at_the_start_are_those_of_the_first_network():
    cfg, view = tiny(), example(7)
    arguments = cfg, Sticks(), statistics_of(view)
    found = at_the_start(*arguments, [view], tables(), CPU)
    again = at_the_start(*arguments, [view, view], tables(), CPU)
    assert {"base", "nll", "player_slide", "foot_state"} <= found.keys()
    assert all(v >= 0 or k == "nll" for k, v in found.items())
    # The mean over the predictions, however many there are.
    assert again.keys() == found.keys()
    assert again["foot_state"] == pytest.approx(found["foot_state"], rel=0.2)
