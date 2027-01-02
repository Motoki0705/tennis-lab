"""The timing from its first update to its tables, on a CPU and a small network."""

import json

import pytest
import torch

from src.tasks.mono_scene_fm.rollout import timing
from src.tasks.mono_scene_fm.rollout.timing import CASES, PARTS, WAYS, time_updates
from src.tasks.mono_scene_fm.selfcorrect.objective import RECOMPUTE_FROM
from tests.support.tasks.mono_scene_fm.rollout import (
    MarkedRenderer,
    draw,
    lively,
    one_update,
    tables,
    tiny,
)
from tests.support.tasks.mono_scene_fm.selfcorrect import (
    CPU,
    DOUBLES,
    SINGLES,
    Sticks,
    example,
    gradients,
    statistics_of,
)


@pytest.fixture(scope="module")
def timed():
    views = [
        example(frames, slots, seed, f"clip_{seed:03}")
        for seed, (frames, slots) in enumerate(
            [(5, SINGLES), (8, DOUBLES), (11, DOUBLES), (12, SINGLES), (4, SINGLES)]
        )
    ]
    saved: list[str] = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(timing, "PERIODS", (1, 7, 15))
        found = time_updates(
            views,
            Sticks(),
            tables(),
            CPU,
            tiny(),
            statistics_of(views[0]),
            updates=3,
            repeats=2,
            save=lambda row: saved.append(json.dumps(row, allow_nan=False)),
        )
    return found, [json.loads(line) for line in saved]


def test_every_update_is_kept_as_it_ends(timed):
    found, rows = timed
    assert rows == json.loads(json.dumps(found["rows"]))
    assert len(rows) == 1 + 3 * len(CASES) * 2 * len(WAYS) + 3 * 3
    for row in rows:
        assert row["parts"].keys() == set(PARTS)
        # The marks cover nearly all of it, and the attention to the video is within.
        assert sum(row["parts"].values()) == pytest.approx(
            row["seconds"], rel=0.3, abs=0.03
        )
        assert 0 < row["to_video_seconds"] < row["seconds"]
        assert row["to_video"].keys() == {
            "video_keys",
            "video_look",
            "video_keys_backward",
            "video_look_backward",
        }
        assert row["grad_norm_before_clip"] > 0


def test_the_cases_have_the_passes_of_their_kind(timed):
    cases = {(r["size"], r["case"], r["way"]): r for r in timed[0]["cases"]}
    assert len(cases) == 3 * len(CASES) * len(WAYS)
    passes = {case: cases["largest", case, "split"]["calls"] for case in CASES}
    alone = dict(
        forward_passes=1, forward_states=4, backward_passes=1, backward_states=4
    )
    assert passes["first"] == passes["basic"] == alone
    assert passes["basic_with_history"] == alone | dict(
        forward_passes=2, forward_states=8
    )
    assert passes["rollout"] == dict(
        forward_passes=3, forward_states=12, backward_passes=2, backward_states=8
    )
    assert passes["rollout_with_drawing"] == passes["rollout"]
    assert {r["frames"] for k, r in cases.items() if k[0] == "largest"} == {11}
    assert {r["frames"] for k, r in cases.items() if k[0] == "middle"} == {8}
    assert {r["frames"] for k, r in cases.items() if k[0] == "shortest"} == {4}
    assert len(timed[0]["ways"]) == 3 * len(CASES)
    for row in timed[0]["ways_from_the_same_weights"]:
        assert row["again"] == dict(loss=0, gradient=0)
        assert row["twice"]["loss"] < 1e-4 and row["twice"]["gradient"] < 1e-3
    run = timed[0]["run"]
    assert run["all"]["updates"] == 20 and run["with drawings"]["updates"] == 6


def test_a_period_has_the_draws_of_its_part_of_the_run(timed):
    """The rollouts of this small run rise from update 4 to 8, and it draws after 14."""
    begin, risen, drawn = (row["kinds"] for row in timed[0]["periods"])
    assert begin["rollout"] == begin["visual"] == 0 < begin["basic"]
    assert risen["visual"] == 0 < risen["rollout"]
    assert drawn["basic"] == 0
    for row in timed[0]["periods"]:
        every = [r for r in timed[0]["rows"] if r.get("period") == row["period"]]
        assert row["updates"] == len(every) == 3 and row["too_large"] == 0
        assert row["seconds"] == pytest.approx(sum(r["seconds"] for r in every) / 3)


def test_the_likelihood_and_the_velocity_pull_at_the_layers(timed):
    rows = timed[0]["gradients"]
    assert [row["case"] for row in rows] == list(CASES)
    for row in rows:
        assert row["base"]["norm"] > 0 and row["terms"]["nll"]["norm"] > 0
        assert len(row["base"]["norm_by_step"]) == len(row["steps"])


def test_both_ways_give_the_same_gradients():
    """With a drawing, and with points that are not valid."""
    found = []
    for way in WAYS.values():
        network = lively()
        timing.go(network, way, timing.Spans(CPU))
        plan = [draw("rollout", 5, visual=True), draw("basic", 3)]
        one_update(network, plan, redraw=MarkedRenderer()).total.backward()
        found.append(gradients(network))
    for name, value in found[0].items():
        torch.testing.assert_close(value, found[1][name], rtol=1e-3, atol=1e-4)


def test_to_compute_again_is_measured_too():
    """The blocks of a long view end early in their second pass."""
    network, spans = lively(), timing.Spans(CPU)
    timing.go(network, WAYS["split"], spans)
    one_update(network, [draw("rollout", 5)], recompute_from=1).total.backward()
    looks = len(spans.pairs["video_look"])
    # Three passes of two layers, and those with a loss once more.
    assert looks == 2 * 3 + 2 * 2
    assert all(len(pair) >= 2 for pairs in spans.pairs.values() for pair in pairs)
    assert RECOMPUTE_FROM > 1


def test_what_does_not_fit_is_a_result(monkeypatch):
    def too_much(*_, **__):
        raise torch.OutOfMemoryError("as large as the view")

    rows: list[dict[str, object]] = []
    view = example(5)
    cfg = tiny()
    trial = timing.Trial(
        cfg,
        Sticks(),
        statistics_of(view),
        tables(),
        timing.Random(cfg, 5, CPU),
        CPU,
        rows.append,
    )
    monkeypatch.setattr(trial.updater, "losses", too_much)
    plan = timing.plan_of(cfg, "basic", 2)
    trial.update(
        view, plan, "split", item="case", case="basic", size="middle", repeat=0
    )
    assert rows[0]["too_large"] == "as large as the view"
    assert timing.by_case(rows)[0]["too_large"] == 1
