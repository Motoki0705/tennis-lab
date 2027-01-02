"""Stage B from made-up generations to its tables."""

import json

import numpy as np
import pytest

from src.tasks.mono_scene_fm.allmatch.tables import ADDED, FIRST, MATCH001
from src.tasks.mono_scene_fm.rollout.conditions import to_report
from src.tasks.mono_scene_fm.rollout.config import load
from src.tasks.mono_scene_fm.rollout.foot_teacher import STATES
from src.tasks.mono_scene_fm.rollout.report import markdown, result_of
from src.tasks.mono_scene_fm.rollout.results import Scored
from src.tasks.mono_scene_fm.selfcorrect.contacts import RATE
from tests.support.tasks.mono_scene_fm.generations import perfect, scorer, view
from tests.support.tasks.mono_scene_fm.rally import FIRST as BOUNCE
from tests.support.tasks.mono_scene_fm.rally import RETURN, SECOND, SERVE, clock

CONDITIONS = to_report("step-before", (15,))
MAIN, NONE, UNDRAWN = (c.name for c in CONDITIONS)
VIEWS = dict(
    match_001=[("match_001-clip_000", "cam0"), ("match_001-clip_001", "cam0")],
    match_006=[
        ("video_002-clip_000", "cam0"),
        ("video_002-clip_000", "cam1"),
        ("match_006-clip_037", "cam0"),
    ],
)
SAID = np.array([[SERVE, RETURN], [BOUNCE, SECOND]])
TIME = clock()


def change(i, node, kept):
    """Only the last step that reads a drawing knows the contacts and stands still."""
    drawn = node.read is not None and node.read.redrawn
    kept.ball[i, :, 1] += 0.2 if drawn else 0.4
    kept.log_variance[i, :, 0, 1] = np.log(0.04)
    kept.feet[i, ..., STATES.index("still" if drawn else "air")] = 1
    near = np.abs(TIME[:, None, None] - SAID) / RATE
    kept.logits[i, :, :2] = np.where(near.min(-1) < 0.02, 5 if drawn else -2, -9)
    kept.logits[i, :, 2] = -9
    kept.hitter[i, :50, 1] = kept.hitter[i, 50:, 2] = 5


@pytest.fixture(scope="module")
def result():
    clips = {clip for views in VIEWS.values() for clip, _ in views}
    own = scorer(sorted(clips))
    sets: dict[str, list] = {}
    for part, views in VIEWS.items():
        sets[part] = []
        for clip, camera in views:
            e = view(clip, camera, part)
            found = own.score(part, e, *perfect(e, CONDITIONS, change), own_names())
            sets[part].append(json.loads(json.dumps(found)))
    made_of = dict(
        stage="report",
        trial=False,
        run="run_1",
        updates=50_000,
        weights="ema 0.9999",
        config=json.loads(json.dumps(load().record())),
        conditions=json.loads(json.dumps({c.name: c._asdict() for c in CONDITIONS})),
    )
    return result_of(Scored(made_of, sets, {}))


def own_names():
    return [c.name for c in CONDITIONS]


def test_the_matches_are_never_averaged_together(result):
    sizes = {k: (v["clips"], v["views"]) for k, v in result["sets"].items()}
    assert sizes == {
        MATCH001: (2, 2),
        "match_006": (2, 3),
        FIRST: (1, 2),
        ADDED: (1, 1),
    }
    for found in result["sets"].values():
        ball = {n: found["scores"][n]["ball_m"]["mean"] for n in own_names()}
        assert ball == pytest.approx({MAIN: 0.2, NONE: 0.4, UNDRAWN: 0.4}, rel=1e-3)
        better = found["better_than"][NONE]["ball_m"]["mean"]
        assert better == pytest.approx(0.2, rel=1e-3)
        assert found["cost"][MAIN]["drawings"] == 1


def test_whether_a_step_is_as_sure_as_it_should_be(result):
    rows = result["sets"][MATCH001]["certainty"][MAIN]
    assert [r["step"] for r in rows if r["redrawn"]] == [16]
    size = load().nll_metres
    for row, error in ((rows[14], 0.4), (rows[15], 0.2)):
        depth = row["ball_depth"]
        assert depth["variance"] == pytest.approx(0.04, rel=1e-3)
        assert depth["square"] == pytest.approx((error / size) ** 2, rel=1e-2)
        ratio = depth["variance_ratio"]["mean"]
        assert ratio == pytest.approx(0.04 / depth["square"], rel=1e-3)
        # One variance for all points could not have done better at last.
        wrong = (1 / ratio - 1 + np.log(ratio)) / 2
        assert depth["gain"]["mean"] == pytest.approx(-wrong, abs=1e-3)
        assert len(depth["bins"]) == 1


def test_the_feet_are_a_ratio_of_sums(result):
    for found in result["sets"].values():
        still, air = (found["feet"][MAIN][s] for s in ("still", "air"))
        # All are said to stand: the left ones do, a third of the right ones does not.
        assert still["precision"]["mean"] == pytest.approx(400 / 532)
        assert still["recall"]["mean"] == 1
        assert air["precision"]["mean"] is None and air["recall"]["mean"] == 0
        assert found["feet"][NONE]["air"]["recall"]["mean"] == 1


def test_the_contacts_of_the_head_and_of_the_scene(result):
    contacts = result["contacts"]
    # What is said with 0.12 alone is found with a threshold of its own.
    assert contacts["thresholds"][f"{NONE}/said"]["shot"] < 0.12
    assert contacts["sets"].keys() == result["sets"].keys()
    for found in contacts["sets"].values():
        own = found["scores"][f"{MAIN}/said"]
        assert own["f1_1/shot"]["mean"] == own["f1_2/bounce"]["mean"] == 1
        assert own["hitter"]["mean"] == 1
        seen = found["scores"][f"{MAIN}/scene"]["f1_2/bounce"]["mean"]
        apart = found["said_minus_scene"][MAIN]["f1_2/bounce"]["mean"]
        assert apart == pytest.approx(1 - seen)


def test_all_of_it_is_written(result):
    text = markdown(result)
    for head in ("001", "### 信頼度", "### 足の状態", "### 接触と打者", "許容帯の打球"):
        assert head in text
    assert text.count("### 足の状態") == 4
    assert "nan" not in text and "None" not in text
    json.dumps(result)
