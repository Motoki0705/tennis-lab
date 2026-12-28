import json

import numpy as np
import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from src.tasks.mono_scene_fm.selfcorrect import schedule, timing
from src.tasks.mono_scene_fm.selfcorrect.network import SceneNetwork
from src.tasks.mono_scene_fm.selfcorrect.objective import losses
from src.tasks.mono_scene_fm.selfcorrect.timing import PARTS, summary, time_network
from src.utils.io import save_json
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
    statistics_of,
    tiny,
)

# The graphs and guards of torch.compile, without generating code for the CPU.
TRACED = "eager"


@pytest.fixture
def views():
    return [
        example(frames, slots, seed, f"clip_{seed:03}")
        for seed, (frames, slots) in enumerate(
            [(5, SINGLES), (8, DOUBLES), (11, DOUBLES), (12, SINGLES), (4, SINGLES)]
        )
    ]


def test_times_every_part_with_and_without_compilation(views, tmp_path):
    saved = []
    path = tmp_path / "timing.json"
    found = time_network(
        views,
        Sticks(),
        CPU,
        cfg=tiny(layers=1, redraw_layers=(1,)),
        updates=4,
        compiler=TRACED,
        save=lambda part: saved.append(
            sorted(json.loads(save_json(part, path).read_text()))
        ),
    )
    assert found["views"] == 10 and found["mean_frames"] == 8
    worst = found["largest_worst"]["rows"]
    assert {(r["frames"], r["players"]) for r in worst} == {(11, 4)}
    assert worst[0]["kinds"] == ["redrawn"] * 4
    parts = worst[-1]["parts"]
    assert parts.keys() == set(PARTS)
    assert all(parts[k] > 0 for k in PARTS)
    # The marks cover nearly all of the update.
    assert sum(parts.values()) == pytest.approx(worst[-1]["seconds"], rel=0.2, abs=0.02)
    assert found["largest_worst"]["too_large"] is None
    assert [r["calls"]["drawing"] for r in found["sampler"]] == [3, 3]
    # The compiled code gives the same updates, for one graph per function and case.
    compiled = found["compiled"]
    assert [r["name"] for r in compiled["rows"][:4]] == [
        r["name"] for r in found["plain"]["rows"]
    ]
    assert 0 < compiled["graphs"] <= 40 and compiled["updates_with_new_graphs"][0] >= 1
    assert "compiled" in summary(found)
    assert len(saved) == 5 and "compiled" in saved[-1] and "compiled" not in saved[-2]


def test_compiled_blocks_compute_the_same():
    torch.manual_seed(0)
    cfg = tiny(layers=1, redraw_layers=(1,))
    net = awake(SceneNetwork(cfg))
    e = example(7)
    plan = [draw(cfg, 0.6, "redrawn"), draw(cfg, 0.0, "alone")]

    def loss() -> tuple[torch.Tensor, list[torch.Tensor]]:
        net.zero_grad()
        rng = torch.Generator().manual_seed(0)
        stats, redraw = statistics_of(e), Renderer()
        total = losses(
            net, Sticks(), e, stats, plan, rng, redraw, film(7), regularized=False
        ).total
        total.backward()
        return total.detach(), [p.grad.clone() for p in net.parameters()]

    plain, before = loss()
    count = timing.compile_blocks(net, TRACED)
    again, after = loss()
    assert count["graphs"] > 0
    torch.testing.assert_close(plain, again, rtol=1e-5, atol=1e-6)
    for a, b in zip(before, after, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-5)


def test_a_case_that_does_not_fit_is_a_result_and_not_the_end(views, monkeypatch):
    update = timing.Trial.update

    def limited(self, view, plan):
        if [d.kind for d in plan] == list(timing.WORST):
            raise torch.OutOfMemoryError("80 GB")
        return update(self, view, plan)

    monkeypatch.setattr(timing.Trial, "update", limited)
    found = time_network(
        views,
        Sticks(),
        CPU,
        cfg=tiny(layers=1, redraw_layers=(1,)),
        updates=3,
        compiler=TRACED,
    )
    assert found["largest_worst"]["rows"] == []
    assert found["largest_worst"]["too_large"] == "80 GB"
    assert len(found["largest_usual"]["rows"]) == timing.REPEATS
    assert len(found["compiled"]["rows"]) == 6
    assert summary(found)["largest_worst"]["too_large"] == "80 GB"


def test_the_mean_time_is_that_of_the_whole_run(views):
    """Times that follow ``work`` exactly. The few updates are longer than the mean."""
    cfg = tiny()
    price = np.array([0.5, 0.01, 0.02, 0.03, 0.04, 0.05])
    planned = [(views[n % 3], schedule.draws(cfg, f"update:{n}")) for n in range(40)]
    rows = []
    for view, plan in planned:
        seconds = float(price @ timing.work(cfg, view.frames, plan))
        rows.append(dict(seconds=seconds, parts=dict.fromkeys(PARTS, seconds / 7)))
    found = timing.over_the_run(cfg, planned, rows, [e.frames for e in views])
    # Of 4 draws 3 have feedback and 0.6 a drawing, and 1 - 0.85^4 of the updates draw.
    after = np.mean(
        [
            sum(
                d.kind == "projected" and d.s >= 0.25
                for d in schedule.draws(cfg, str(n))
            )
            for n in range(20_000)
        ]
    )
    expected = 0.5 + 8 * (
        0.01 + 0.02 * 3 + 0.03 * after + 0.04 * (1 - 0.85**4) + 0.05 * 0.6
    )
    assert found["seconds"] == pytest.approx(expected, rel=0.02)
    assert found["loss"] == pytest.approx(found["seconds"] / 7)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_the_network_of_the_run_updates_and_compiles_on_the_gpu():
    """Half precision, fused attention, real graphs and the clock, on short clips."""
    short = [
        example(frames, slots, seed, f"clip_{seed:03}")
        for seed, (frames, slots) in enumerate(
            [(24, SINGLES), (33, DOUBLES), (48, DOUBLES), (40, SINGLES), (17, SINGLES)]
        )
    ]
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
        found = time_network(short, Sticks(), torch.device("cuda"), updates=8)
    print(json.dumps(summary(found), indent=1))
    assert found["parameters"] > 1e8
    worst, compiled = found["largest_worst"], found["compiled"]
    assert worst["too_large"] is None
    last = worst["rows"][-1]
    assert sum(last["parts"].values()) == pytest.approx(last["seconds"], rel=0.2)
    # The graph of the first prediction is still there after the second.
    kept = last["allocated_after"]
    assert kept["start"] < kept["first"] < kept["second"] <= worst["peak_allocated"]
    assert compiled["graphs"] <= 40 and compiled["updates_with_new_graphs"][1] == 0
