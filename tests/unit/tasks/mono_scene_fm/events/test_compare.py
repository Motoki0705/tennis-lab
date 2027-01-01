"""What the comparison does with the counts of every view, and what it writes."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pytest

from src.tasks.mono_scene_fm.events import compare, report, scores
from src.tasks.mono_scene_fm.events.compare import (
    averaged,
    compared,
    heard,
    left_out,
    not_compared,
    thresholds,
    whole,
)
from src.tasks.mono_scene_fm.events.detections import THRESHOLDS
from src.tasks.mono_scene_fm.events.scores import PARTS
from src.tasks.mono_scene_fm.events.sources import KINDS

RUN = "e036-d"


def counts(found: float, right: float) -> dict[str, float]:
    row = dict(true=2.0)
    for n in (1, 2):
        row |= {f"pairs_{n}": right, f"found_{n}": found, f"hits_{n}": right}
        row |= {f"late_{n}": 0.0, f"off_{n}": 0.0}
    return row


def view(best: float) -> dict[str, dict[str, float]]:
    """All contacts are found at this threshold, and nothing at another one."""
    hitter = dict(asked=2.0, right=1.0, right_side=1.0)
    hitter |= {f"{a}_{p}": 1.0 for a in ("asked", "right") for p in report.SURE}
    return dict(hitter=hitter) | {
        f"{kind}/{t}": counts(2, 2) if t == best else counts(2, 0)
        for kind in KINDS
        for t in THRESHOLDS
    }


VIEWS = {
    f"{match}-clip_{i}-cam0.npz": dict(
        clip=f"{match}-clip_{i}", camera="cam0", match=match, recording="r"
    )
    for match, clips in (("match_001", 3), ("match_006", 1))
    for i in range(clips)
}


@pytest.fixture(autouse=True)
def sets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(compare, "sets_of", lambda row: [row["match"]])


def test_a_clip_does_not_choose_the_threshold_that_it_is_counted_at() -> None:
    a, b, c, other = VIEWS
    # match_006 would choose 0.9, and has no say.
    counted = {a: view(0.3), b: view(0.3), c: view(0.7), other: view(0.9)}
    assert thresholds(counted, VIEWS) == dict.fromkeys(KINDS, 0.3)
    at = left_out(counted, VIEWS)
    assert at["match_001-clip_2"] == dict.fromkeys(KINDS, 0.3)
    # 0.3 and 0.7 are as good for the others. The lower one of an even number is taken.
    assert at["match_001-clip_0"] == dict.fromkeys(KINDS, 0.3)
    files = [a, b, c]
    fixed = {RUN: dict.fromkeys(at, thresholds(counted, VIEWS))}
    found = heard({RUN: counted}, files, VIEWS, fixed)["scores"][RUN]
    assert found["f1_2/shot"]["mean"] == pytest.approx(2 / 3)

    # Every clip has its own best one, which the others never choose for it.
    lonely = {a: view(0.3), b: view(0.5), c: view(0.7)}
    own = heard({RUN: lonely}, files, VIEWS, {RUN: left_out(lonely, VIEWS)})
    assert own["scores"][RUN]["f1_2/shot"]["mean"] == 0
    assert own["scores"][RUN]["hitter"]["mean"] == 0.5


def test_a_single_clip_has_no_others_that_choose() -> None:
    (first, *_), last = VIEWS, "match_006-clip_0-cam0.npz"
    assert left_out({first: view(0.3), last: view(0.3)}, VIEWS) == {}


def test_parts_that_are_not_the_whole_error_stop_the_comparison() -> None:
    parts: dict[str, Any] = {f"ball_part_m/{name}": 0.25 for name in PARTS}
    row = dict(clip="match_001-clip_0", camera="cam0", contact=parts)
    whole([row | dict(metrics=dict(ball_m=1.0))])
    with pytest.raises(ValueError, match="not the error of the ball"):
        whole([row | dict(metrics=dict(ball_m=1.1))])
    nothing = dict.fromkeys(parts)
    whole([row | dict(metrics=dict(ball_m=None), contact=nothing)])
    with pytest.raises(ValueError, match="not the error of the ball"):
        whole([row | dict(metrics=dict(ball_m=1.0), contact=nothing)])


def test_what_a_condition_was_trained_to_lower_is_marked() -> None:
    heads = {
        key: head + report.MARKS.get(key, "")
        for group in report.GROUPS
        for head, key, _ in group.columns
    }
    assert set(report.MARKS) - {"velocity_mps/net"} < set(heads)
    marked = {key: re.findall("◆.*", head) for key, head in heads.items()}
    assert marked["reach_outside"] == ["◆D・E"]
    for key in ("motion_mps2", "bounce_height_m", "acceleration_mps2"):
        assert marked[key] == ["◆E"]
    for key in ("ball_m", "pelvis_m", "mpjpe_mm", "hitter_is_nearest", "ball_m/shot"):
        assert marked[key] == []
    assert marked["jerk_mps3"] == marked["change_mps/shot"] == []


def test_the_error_of_the_acceleration_is_made_of_residuals_of_the_velocity() -> None:
    """So it has the mark of that loss."""
    rng, w = np.random.default_rng(0), scores.STRIDE
    time = np.cumsum(rng.uniform(0.01, 0.04, 40))
    ball, truth = rng.normal(size=(2, 40, 3))
    step = (time[w:] - time[:-w])[:, None]
    wrong = ((ball - truth)[w:] - (ball - truth)[:-w]) / step  # as in physics_losses
    made = 2 * (wrong[w:] - wrong[:-w]) / (step[w:] + step[:-w])
    found = scores.rate(time, ball, 2, w) - scores.rate(time, truth, 2, w)
    np.testing.assert_allclose(found, made, rtol=1e-6, atol=1e-6)


def test_the_teacher_stands_only_beside_the_same_shots() -> None:
    for group in report.GROUPS:
        for key, teacher in group.teacher.items():
            assert teacher.endswith("_teacher")
            assert key in {k for _, k, _ in group.columns}
        for _, key, _ in group.columns:
            if key in ("reach_m", "hitter_is_nearest", "others_m", "others_in_reach"):
                assert not group.teacher


A, B, C, D, E = compare.LETTERS


def test_every_difference_is_measured_or_has_its_reason() -> None:
    assert [*compared([C, D, A, "e005-vjepa-fm"])] == ["C − A", "D − C"]
    assert compared([A, C, D, E])["C − A"] == (C, A)
    for given in ([], [C], [C, D], [A, C, D, E]):
        measured, lacking = compared(given), not_compared(given)
        assert {*measured, *lacking} == {*report.SEEN}
        assert not measured.keys() & lacking.keys()
        # B was never trained, whatever else is missing.
        for pair in ("B − A", "C − B"):
            assert lacking[pair]["untrained"] == ["B"]
            assert "B は学習していないので測れない" in report.lacks(lacking[pair])
    lacking = not_compared([C, D])
    assert lacking["E − D"] == dict(untrained=[], not_given=["E"])
    assert "A の評価を渡していない" in report.lacks(lacking["C − A"])
    assert [f"{a} − {b}" for a, b in compare.PAIRS] == [*report.SEEN]


def test_a_run_of_what_was_not_trained_is_refused() -> None:
    with pytest.raises(ValueError, match="B: a run of what was not trained"):
        not_compared([B, C])


def errors(x: float) -> dict[str, float]:
    keys = [key for _, key, _ in report.GROUPS[0].columns]
    return dict.fromkeys(keys, x)


def test_c_minus_a_is_that_of_the_same_clips() -> None:
    """C is better by 1 on the first clip and by 3 on the second one. The first one has
    two views, which count as one clip."""
    a = {("one", "cam0"): 5.0, ("one", "cam1"): 7.0, ("two", "cam0"): 20.0}
    c = {("one", "cam0"): 6.0, ("one", "cam1"): 4.0, ("two", "cam0"): 17.0}
    rows = {
        run: [dict(clip=k[0], camera=k[1], metrics=errors(x)) for k, x in own.items()]
        for run, own in {A: a, C: c}.items()
    }
    found = averaged(rows, "metrics")
    assert [*found["differences"]] == ["C − A"]
    value = found["differences"]["C − A"]["ball_m"]
    assert value["mean"] == pytest.approx(-2)
    assert value["ci95"] == pytest.approx([-3, -1])

    lacking = not_compared(rows)
    text = report.values(
        report.GROUPS[0], dict(main=found), 2, compare.LETTERS, lacking
    )
    lines = {line.split("|")[1].strip(): line for line in text if line.startswith("|")}
    assert "-2.000 [-3.000, -1.000]" in lines["C − A"]
    for pair in ("B − A", "C − B"):
        (line,) = (v for k, v in lines.items() if k.startswith(pair))
        assert "測れない" in line and not re.search(r"\d", line)
    # What was only not given is named once, at the top.
    assert not any(k.startswith(("D − C", "E − D")) for k in lines)
    top = "\n".join(report.pairs(lacking, {}))
    assert "| C − A |" in top and "D の評価を渡していない" in top
