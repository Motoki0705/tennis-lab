"""Stage A from made-up generations to its tables."""

import json

import pytest

from src.tasks.mono_scene_fm.rollout.conditions import (
    EARLIER,
    Condition,
    other_seeds,
    to_choose,
)
from src.tasks.mono_scene_fm.rollout.generations import IDENTITY
from src.tasks.mono_scene_fm.rollout.results import (
    cost_of,
    markdown,
    read_scores,
    result_of,
)
from tests.support.tasks.mono_scene_fm.generations import perfect, scorer, view

CLIPS = [f"match_001-clip_{i:03d}" for i in range(3)]
VIEWS = [(CLIPS[0], "cam0"), (CLIPS[0], "cam1"), (CLIPS[1], "cam0"), (CLIPS[2], "cam0")]


class Halved:
    """A drawing takes half of the error from the step that reads it, a quarter from the
    next one and a tenth from all later ones. The last drawing counts."""

    def __init__(self):
        self.last = {}  # the step that read a drawing last, on the way to each node

    def __call__(self, i, node, kept):
        redrawn = node.read is not None and node.read.redrawn
        self.last[i] = node.number if redrawn else self.last.get(node.parent)
        share = 1.0
        if self.last[i] is not None:
            share = {0: 0.5, 1: 0.75}.get(node.number - self.last[i], 0.9)
        # Of another sign in every frame, so that the velocity is wrong, too.
        kept.ball[i, ::2, 0] += 0.1 * share
        kept.ball[i, 1::2, 0] -= 0.1 * share
        kept.players[i, ..., 1] += 0.05 * share
        kept.static[i, :, -1] *= 1 + 0.1 * share


def saved(place, stage, conditions, trial=False):
    """What the job for the CPU leaves."""
    own = scorer(CLIPS)
    made_of = dict(
        stage=stage,
        trial=trial,
        run="run_1",
        updates=50_000,
        weights="ema 0.9999",
        views=dict(match_001=[f"{c}-{k}.npz" for c, k in VIEWS]),
        conditions={c.name: c._asdict() for c in conditions},
    )
    (place / "scores/match_001").mkdir(parents=True)
    (place / "scores" / IDENTITY).write_text(json.dumps(made_of))
    for clip, camera in VIEWS:
        e = view(clip, camera)
        record, kept = perfect(e, conditions, Halved())
        found = own.score("match_001", e, record, kept, [])
        path = place / f"scores/match_001/{clip}-{camera}.json"
        path.write_text(json.dumps(found))
    return place


@pytest.fixture(scope="module")
def steps(tmp_path_factory):
    place = tmp_path_factory.mktemp("steps")
    return read_scores(saved(place, "steps", to_choose(16, "step-before")))


def name(drawn, visual=True, rule="step-before", seed=0):
    return Condition(drawn, visual, rule, seed).name


def test_stage_a_from_the_scores_to_the_choice(steps):
    result = result_of(steps)
    (found,) = result["seeds"]
    rows = found["conditions"]
    assert (found["views"], found["clips"], len(rows)) == (4, 3, 37)
    ball = {n: r["scores"]["ball_m"]["mean"] for n, r in rows.items()}
    assert ball[name(())] == pytest.approx(0.1, rel=1e-4)
    assert ball[name((15,))] == pytest.approx(0.05, rel=1e-4)
    assert ball[name((14,))] == pytest.approx(0.075, rel=1e-4)
    assert ball[name(EARLIER)] == pytest.approx(0.09, rel=1e-4)
    assert ball[name((15,), False)] == pytest.approx(0.1, rel=1e-4)
    best = rows[name((15,))]
    assert best["better_than_none"]["pelvis_m"]["mean"] == pytest.approx(
        0.025, rel=1e-3
    )
    assert best["better_than_undrawn"]["ball_m"]["mean"] == pytest.approx(
        0.05, rel=1e-3
    )
    assert len(best["steps"]) == 16
    choice = result["choice"]
    # As good as all steps, which are not chosen for that.
    assert (choice["drawn"], choice["single"]) == ([15], [15])
    text = markdown(result)
    assert "**選んだ S: {15}**" in text and "直近の再描画から" in text
    assert "nan" not in text


def test_how_long_one_drawing_lasts(steps):
    (found,) = result_of(steps)["seeds"]
    lasting = {r["step"]: r for r in found["lasting"]}
    assert sorted(lasting) == list(range(1, 16))
    row = lasting[4]
    gains = {k: row["gains"][k]["ball_m"]["mean"] for k in ("read", "next", "end")}
    assert gains == pytest.approx(dict(read=0.05, next=0.025, end=0.01), rel=1e-2)
    assert row["kept"]["ball_m"] == pytest.approx(dict(next=0.5, end=0.2), rel=1e-2)
    assert row["sides"]["ball_m"]["better"]["views"] == 4
    assert row["sides"]["ball_m"]["worse"]["views"] == 0
    assert "next" not in lasting[15]["gains"]


def test_what_a_condition_costs(steps):
    view = steps.sets["match_001"][0]
    none, one = (cost_of(view, name(s)) for s in ((), (4,)))
    assert none == dict(
        drawings=0, step_seconds=9.0, redraw_seconds=0, peak_bytes=2_000_000_000
    )
    assert one == dict(
        drawings=1, step_seconds=9.0, redraw_seconds=2.0, peak_bytes=5_000_000_000
    )


def test_other_seeds_are_only_written_down(tmp_path):
    conditions = other_seeds("step-before", (15,), (14,))
    result = result_of(read_scores(saved(tmp_path, "seeds", conditions)))
    assert [s["seed"] for s in result["seeds"]] == [1, 2] and "choice" not in result
    rows = result["seeds"][1]["conditions"]
    assert rows[name((15,), seed=2)]["gain"]["mean"] > 0
    text = markdown(result)
    assert "## seed 1" in text and "選んだ S" not in text


def test_nothing_is_chosen_from_a_trial(steps):
    trial = steps._replace(made_of=steps.made_of | dict(trial=True))
    found = result_of(trial)
    assert "choice" not in found
    text = markdown(found)
    assert "何も選ばない" in text and "選んだ S" not in text
