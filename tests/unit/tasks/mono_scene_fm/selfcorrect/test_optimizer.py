import math

import pytest
import torch

from src.tasks.mono_scene_fm.selfcorrect.network import SceneNetwork
from src.tasks.mono_scene_fm.selfcorrect.optimizer import Optimizer, factor, split
from src.tasks.mono_scene_fm.selfcorrect.schedule import Kind
from src.tasks.mono_scene_fm.selfcorrect.updater import Updater
from tests.support.tasks.mono_scene_fm.selfcorrect import (
    Renderer,
    Sticks,
    awake,
    draw,
    example,
    film,
    names_behind,
    parameters,
    statistics_of,
    tiny,
)

PICTURE = ["redrawn", "change"]


def updater_of(net: SceneNetwork) -> Updater:
    e = example()
    rng = torch.Generator().manual_seed(0)
    return Updater(net, Sticks(), statistics_of(e), rng, Renderer())


def test_muon_gets_the_matrices_inside_the_blocks_and_nothing_else():
    net = SceneNetwork(tiny())
    groups = split(net)
    names = [name for group in groups.values() for name in group]
    assert sorted(names) == sorted(dict(net.named_parameters()))
    # Per layer 4 of the video, 4 of the scene and 3 of the FFN, and 4 of a drawing.
    assert len(groups["muon"]) == 6 * 11 + 3 * 4
    assert all(
        name.startswith("layers.")
        and name.split(".")[2] in ("video", "redrawn", "scene", "ffn")
        and value.ndim == 2
        for name, value in groups["muon"].items()
    )
    assert {n for n in groups["decay"] if "layers" in n} == {
        f"layers.{i}.modulate.weight" for i in range(6)
    }
    assert {"kind", "side", "partner", "layers.0.video.gain"} <= groups["plain"].keys()
    optimizer = Optimizer(net)
    decays = [g["weight_decay"] for g in optimizer.adamw.param_groups]
    assert decays == [0.05, 0.0]
    assert optimizer.muon.param_groups[0]["weight_decay"] == 0.05


def test_a_step_of_muon_has_the_size_of_one_of_adamw():
    """0.2 sqrt(max(m, n)) times an orthogonal matrix: about 0.2 per weight, near the
    size of a noisy step of AdamW, whatever the size of the gradient."""
    net = SceneNetwork(tiny(width=64, weight_decay=0.0))
    optimizer = Optimizer(net)
    before = parameters(net)
    rng = torch.Generator().manual_seed(1)
    for p in net.parameters():
        p.grad = torch.randn(p.shape, generator=rng) * 1e-3
    rate, _ = optimizer.step(1)  # the end of the warmup
    assert rate == 2e-4
    name = "layers.0.scene.query.weight"
    step = (before[name] - net.get_parameter(name)).square().mean().sqrt() / rate
    assert 0.1 < float(step) < 0.3


def test_learning_rate_rises_and_falls_to_zero():
    cfg = tiny(warmup_updates=4, updates=12)
    rates = [factor(cfg, i) for i in range(12)]
    assert rates[:4] == [0.25, 0.5, 0.75, 1.0]
    assert rates[7] == pytest.approx(0.5) and rates[11] == 0
    assert rates[5] == pytest.approx(0.5 * (1 + math.cos(math.pi / 4)))
    with pytest.raises(ValueError, match="after the timing"):
        factor(tiny(updates=None), 10)


def state_of(updater: Updater, names: set[str]) -> dict[str, dict[str, torch.Tensor]]:
    """Everything both optimizers hold for these weights."""
    found = {}
    for name in names:
        p = updater.network.get_parameter(name)
        for optimizer in (updater.optimizer.muon, updater.optimizer.adamw):
            if p in optimizer.state:
                state = optimizer.state[p]
                found[name] = {k: v.clone() for k, v in state.items()}
    return found


def test_an_update_without_a_drawing_leaves_what_reads_one_bit_for_bit():
    torch.manual_seed(0)
    net = awake(SceneNetwork(tiny()))
    updater, e = updater_of(net), example()
    behind = names_behind(net, PICTURE)
    plan: list[list[Kind]] = [
        ["redrawn", "alone"],
        ["projected", "alone"],
        ["redrawn", "projected"],
    ]
    asked = []

    def frames() -> torch.Tensor:
        asked.append(updater.done)
        return film(e.frames)

    snapshots = []
    for kinds in plan:
        chosen = [draw(net.cfg, 0.0 if k == "alone" else 0.6, k) for k in kinds]
        row = updater.step(e, frames, plan=chosen)
        snapshots.append((parameters(net), state_of(updater, set(parameters(net)))))
        assert row["redrawn"] == (row["tensors_without_gradient"] == 0)
    assert asked == [0, 2]
    (w0, s0), (w1, s1), (w2, s2) = snapshots
    # Momentum and moments exist after the first update, so they could have moved it.
    assert behind <= s0.keys() and all(v.any() for k in behind for v in s0[k].values())
    for name in w0:
        same = w0[name].equal(w1[name])
        assert same == (name in behind), name
        states = [s0[name][k].equal(s1[name][k]) for k in s0[name]]
        assert all(states) if name in behind else not any(states), name
        assert not w1[name].equal(w2[name]), name


def test_averages_follow_every_weight_at_their_own_pace():
    torch.manual_seed(0)
    net = awake(SceneNetwork(tiny()))
    updater, e = updater_of(net), example()
    start = parameters(net)
    expected = {
        k: {n: v.clone() for n, v in start.items()} for k in (0.999, 0.9995, 0.9999)
    }
    for _ in range(3):
        updater.step(e, lambda: film(e.frames))
        for decay, copy in expected.items():
            for name, value in parameters(net).items():
                copy[name] = decay * copy[name] + (1 - decay) * value
    assert updater.averages.copies.keys() == {"0.999", "0.9995", "0.9999"}
    for decay, copy in expected.items():
        for name, value in updater.averages.copies[str(decay)].items():
            torch.testing.assert_close(value, copy[name], atol=1e-6, rtol=1e-5)
    assert not updater.averages.copies["0.999"]["kind"].equal(start["kind"])


def test_a_bad_update_names_its_example_and_changes_nothing():
    net = awake(SceneNetwork(tiny()))
    updater, e = updater_of(net), example(name="clip_bad")
    e.teacher["ball_3d"][0] = float("nan")
    before = parameters(net)
    with pytest.raises(FloatingPointError) as found:
        updater.step(e, lambda: film(e.frames))
    assert "Update 1 of e035-selfcorrect: clip_bad-cam0" in found.value.__notes__
    assert all(v.equal(before[k]) for k, v in parameters(net).items())
