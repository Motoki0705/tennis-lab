"""Which views go on the page of the steps, and which estimates it refuses."""

from __future__ import annotations

import json

import numpy as np
import pytest

from src.tasks.mono_scene_fm.evaluation.metrics import PRIMARY
from src.tasks.mono_scene_fm.selfcorrect.steps_page.build import (
    DRAWN,
    LIMITS,
    STEPS,
    read_estimates,
    require_close,
    require_tables,
)
from src.tasks.mono_scene_fm.selfcorrect.steps_page.choice import COUNT, chosen
from src.tasks.mono_scene_fm.selfcorrect.steps_page.numbers import (
    DIFFERENCE,
    GENERATIONS,
    PLACES,
    Numbers,
)
from src.tasks.mono_scene_fm.selfcorrect.tables import to_show

FRAMES = 5
ROW = dict(file="a-cam0.npz", frames=FRAMES, players_per_side=1)


def shown(errors):
    """As ``tables`` lists them. ``errors`` has a row for each view, by main error."""
    rows = [
        dict(
            condition="c",
            clip=f"clip_{i:02d}",
            camera="cam0",
            metrics=dict(zip(PRIMARY, own, strict=True)),
            worst=dict.fromkeys(PRIMARY, ()),
        )
        for i, own in enumerate(errors)
    ]
    return to_show(rows, "c")


def test_each_role_and_each_error_gets_two_views():
    rng = np.random.default_rng(3)
    errors = np.stack([rng.permutation(44) for _ in PRIMARY], 1) + 1.0
    found = chosen(shown(errors))
    assert len(found) == COUNT
    assert [v["role"] for v in found.values()] == [
        *("bad", "bad", "middle", "middle", "good", "good")
    ]
    for metric in PRIMARY:
        assert sum(v["metric"] == metric for v in found.values()) == 2
    # What the page says of a view is its real rank, whichever place it took.
    ranks = dict(bad=1, middle=23, good=44)
    for file, own in found.items():
        view = int(file[5:7])
        for reason in own["reasons"]:
            column = errors[:, PRIMARY.index(reason["metric"])]
            assert reason["error"] == column[view]
            assert reason["rank"] == 1 + (column > column[view]).sum()
        (its,) = [r for r in own["reasons"] if r["metric"] == own["metric"]]
        assert its["rank"] == ranks[own["role"]]


def test_a_view_that_has_a_place_leaves_the_next_one_to_another():
    # The same order for all errors: only three views have one of the three roles.
    errors = np.repeat(np.arange(1.0, 12)[:, None], 3, 1)
    found = chosen(shown(errors))
    assert [(v["metric"], v["role"]) for v in found.values()] == [
        ("ball_m", "bad"),
        ("pelvis_m", "middle"),
        ("mpjpe_mm", "good"),
    ]
    assert all(len(v["reasons"]) == 3 for v in found.values())


def test_an_error_that_no_view_has_gives_no_place():
    found = chosen(shown([(None, 1.0 + i, 9.0 - i) for i in range(7)]))
    assert {v["metric"] for v in found.values()} == {"pelvis_m", "mpjpe_mm"}


def arrays(**changes):
    n = STEPS + 1
    rng = np.random.default_rng(0)
    shapes = dict(
        ball_3d=(FRAMES, 3),
        player_position=(FRAMES, 4, 3),
        root_6d=(FRAMES, 4, 6),
        body_6d=(FRAMES, 4, 21, 6),
        smpl_betas=(4, 10),
        scale=(4,),
    )
    found = {k: rng.normal(size=(n, *v)).astype(np.float32) for k, v in shapes.items()}
    for x in found.values():
        x[-1] = x[-2]
    found["s"] = np.arange(n, dtype=np.float32) / STEPS
    found["slots"] = np.array([True, False, True, False])
    return found | changes


def saved(tmp_path, found):
    path = tmp_path / "a-cam0.npz"
    np.savez(path, **found)
    return path


def test_every_step_comes_back_and_the_end_is_the_scene(tmp_path):
    given = arrays()
    found = read_estimates(saved(tmp_path, given), ROW)
    assert len(found.steps) == STEPS
    for i, scene in enumerate([*found.steps, found.end]):
        for name, x in scene.arrays().items():
            np.testing.assert_array_equal(x, given[name][i])


def moved_after_the_last_step():
    ball = arrays()["ball_3d"]
    ball[-1, 2, 0] += 0.01
    return dict(ball_3d=ball)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        (moved_after_the_last_step(), "moves 0.01"),
        (dict(slots=np.ones(4, bool)), "other slots"),
        (dict(s=np.arange(17, dtype=np.float32) / 17), "other steps"),
        (dict(scale=arrays()["scale"][:-1]), "scale"),
        (dict(scale=arrays()["scale"].astype(np.float64)), "scale"),
        (dict(more=np.zeros(1)), "six fields"),
    ],
)
def test_anything_else_stops(tmp_path, changes, message):
    with pytest.raises(ValueError, match=message):
        read_estimates(saved(tmp_path, arrays(**changes)), ROW)


def test_an_empty_slot_may_move(tmp_path):
    place = arrays()["player_position"]
    place[-1, :, 1] += 1  # nobody is there
    read_estimates(saved(tmp_path, arrays(player_position=place)), ROW)


def test_errors_have_to_be_those_of_the_job():
    expected = dict(ball_m=0.5, pelvis_m=None, mpjpe_mm=60.0)
    near = expected | dict(ball_m=0.5 + LIMITS["ball_m"] / 2)
    assert require_close(near, expected, "x")["ball_m"] == pytest.approx(0.0025)
    with pytest.raises(ValueError, match="x: mpjpe_mm"):
        require_close(expected | dict(mpjpe_mm=60.6), expected, "x")
    with pytest.raises(ValueError, match="one of the two"):
        require_close(expected | dict(pelvis_m=1.0), expected, "x")
    with pytest.raises(ValueError, match="x: ball_m"):
        require_close(expected | dict(ball_m=float("nan")), expected, "x")


def of_the_tables(**more):
    """The tables of the job before, next to the numbers of ``aggregated``."""
    end = {k: v["mean"][-1] for k, v in cells_of(aggregated()).items() if k in PRIMARY}
    means = {k: dict(mean=v + more.get(k, 0)) for k, v in end.items()}
    return dict(main="c", sets=dict(match_001=dict(scores=dict(c=means))))


def cells_of(given):
    return given["sets"]["match_001"]["scores"]["main"]


def test_the_tables_of_another_job_may_differ_by_its_rounding(tmp_path):
    found = numbers(tmp_path, aggregated())
    near = require_tables(
        found, of_the_tables(ball_m=0.04, mpjpe_mm=1.9), ["match_001"]
    )
    expected = dict(ball_m=0.04, pelvis_m=0, mpjpe_mm=1.9)
    assert near["match_001"] == pytest.approx(expected)
    for wrong in (dict(ball_m=0.06), dict(pelvis_m=-0.06), dict(mpjpe_mm=2.1)):
        with pytest.raises(ValueError, match="match_001, mean at the end"):
            require_tables(found, of_the_tables(**wrong), ["match_001"])


def aggregated():
    """``steps.json`` of one view in one set, with every measure of the page but one."""
    n = STEPS + 1
    left_out = "shake_px"
    keys = [k for own in PLACES.values() for k in own if k != left_out]
    scores = {k: [round(0.1 * i + len(k), 3) for i in range(n)] for k in keys}
    cells = {k: dict(mean=v, low=v, high=v, clips=[1] * n) for k, v in scores.items()}
    own = {name: scores for name in GENERATIONS}
    metric = dict(title="t", unit="m", digits=3, better="low", of="estimate")
    return dict(
        s=[i / STEPS for i in range(n)],
        generations={
            name: dict(
                label=name,
                reads_drawing=[name != "geometry" and i in DRAWN for i in range(n)],
            )
            for name in GENERATIONS
        },
        metrics=dict.fromkeys(keys, metric),
        checks=dict(
            one_step=dict(same_bits=False, largest=dict.fromkeys(PRIMARY, 0.001))
        ),
        sets=dict(
            match_001=dict(
                views=1,
                clips=1,
                teacher=dict(motion_mps2=1.5),
                scores=dict.fromkeys(GENERATIONS, cells),
                differences={DIFFERENCE: cells},
            )
        ),
        views={
            "a-cam0.npz": dict(set="match_001", teacher={}, scores=own),
            "b-cam0.npz": dict(set="match_001", teacher={}, scores=own),
        },
    )


def numbers(tmp_path, given):
    path = tmp_path / "steps.json"
    path.write_text(json.dumps(given))
    return Numbers(path, STEPS, DRAWN)


def test_the_page_gets_the_numbers_of_the_study_as_they_are(tmp_path):
    given = aggregated()
    found = numbers(tmp_path, given)
    page = found.of_page(["main", "geometry"], {"001-1": "a-cam0.npz"})
    assert page["missing"] == ["shake_px"]  # named on the page, and not made up
    assert page["first"] == given["checks"]["one_step"]
    assert page["views"].keys() == {"001-1"}  # and nothing of the views it leaves out
    own = given["views"]["a-cam0.npz"]["scores"]["main"]
    assert page["views"]["001-1"]["scores"] == dict(main=own, geometry=own)
    of_set = page["sets"]["match_001"]
    assert of_set["scores"].keys() == {"main", "geometry"}
    assert of_set["difference"] == given["sets"]["match_001"]["scores"]["main"]
    errors = found.errors("a-cam0.npz", "main")
    assert len(errors) == STEPS + 1
    assert errors[-1] == {k: own[k][-1] for k in PRIMARY}


def test_values_that_are_not_there_stay_so(tmp_path):
    given = aggregated()
    given["views"]["a-cam0.npz"]["scores"]["main"]["ball_m"] = [None] * 17
    page = numbers(tmp_path, given).of_page(["main"], {"x": "a-cam0.npz"})
    assert page["views"]["x"]["scores"]["main"]["ball_m"] == [None] * 17


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d["s"].pop(), "other steps"),
        (
            lambda d: d["generations"]["geometry"]["reads_drawing"].__setitem__(
                4, True
            ),
            "geometry is another",
        ),
        (lambda d: d["metrics"].pop("ball_m"), "expected ball_m"),
        (lambda d: d.pop("checks"), "how close the two jobs are"),
        (lambda d: d["checks"]["one_step"].pop("same_bits"), "how close the two jobs"),
        (
            lambda d: d["metrics"].update(ball_px=dict(title="t", unit="px")),
            "ball_px is not described",
        ),
        (
            lambda d: d["views"]["a-cam0.npz"]["scores"]["main"]["ball_px"].pop(),
            "ball_px: 16 values",
        ),
        (
            lambda d: d["sets"]["match_001"]["teacher"].update(shake_px=[1.0]),
            "one number of the teacher",
        ),
        (
            lambda d: d["views"]["a-cam0.npz"]["scores"]["main"].update(new=[0] * 17),
            "without a title",
        ),
    ],
)
def test_numbers_of_another_form_stop(tmp_path, change, message):
    given = aggregated()
    # The same lists stand in many places of the example. Here they must not.
    given = json.loads(json.dumps(given))
    change(given)
    with pytest.raises(ValueError, match=message):
        numbers(tmp_path, given).of_page(["main"], {"x": "a-cam0.npz"})


def test_every_scored_view_needs_every_generation(tmp_path):
    given = json.loads(json.dumps(aggregated()))
    given["sets"]["match_001"]["views"] = 2
    scored = {"match_001": [dict(file="a-cam0.npz"), dict(file="b-cam0.npz")]}
    numbers(tmp_path, given).require_all(GENERATIONS, scored)
    with pytest.raises(ValueError, match="of 1 views"):
        numbers(tmp_path, given).require_all(
            GENERATIONS, {"match_001": scored["match_001"][:1]}
        )
    del given["views"]["b-cam0.npz"]["scores"]["halfway"]
    numbers(tmp_path, given).require_all(("main", "geometry"), scored)
    with pytest.raises(ValueError, match="halfway"):
        numbers(tmp_path, given).require_all(GENERATIONS, scored)
