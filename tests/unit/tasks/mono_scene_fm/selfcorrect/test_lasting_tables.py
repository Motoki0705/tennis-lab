"""Made-up generations whose differences are known, through the rules and the text."""

import json

import pytest

from src.tasks.mono_scene_fm.selfcorrect.lasting_tables import (
    CARRIED,
    DRAWN,
    MOVING,
    SHORT,
    guesses,
    markdown,
    summarize,
)
from src.tasks.mono_scene_fm.selfcorrect.score import (
    BEFORE,
    LASTING,
    REGISTERED,
    SHOWN,
    STEADY,
)

SETS = dict(match_001=(11, 4), match_006=(37, 3))
MAIN = dict(ball_m=0.6, pelvis_m=0.4, mpjpe_mm=78.0)
SHAKE, SWING = 1.0, 50.0
FIRST = {CARRIED: 5, DRAWN: 5, MOVING: 5, SHORT: 1}  # steps as in the registered one


def metrics(size, k, better):
    """Of step ``k``, with the errors less by ``better``. The clips differ by a factor."""
    base = {key: 0.0 for key in SHOWN} | MAIN
    return {
        key: size * (base[key] + 0.01 * (16 - k)) - better.get(key, 0.0) for key in base
    }


def rows(part, sampler, better):
    clips, cameras = SETS[part]
    found = []
    for i in range(clips):
        size = 1 + 0.02 * (i % 7)
        # The gains differ between the clips, but not on average.
        own = {k: x * (1 + 0.1 * (i - (clips - 1) / 2) / clips) for k, x in better.items()}

        def steps(gains, count=sampler.steps, size=size, sampler=sampler):
            return [
                dict(
                    step=k,
                    metrics=metrics(size, k, gains if k > FIRST.get(sampler, 16) else {}),
                )
                for k in range(1, count + 1)
            ]

        steady = dict(
            shake_px=size * SHAKE * better.get("shake", 1.0),
            smpl22_accel_mm=size * SWING * better.get("swing", 1.0),
        )
        for c in range(cameras):
            row = dict(
                clip=f"{part}-clip_{i:03d}",
                camera=f"cam{c}",
                metrics=metrics(size, 16, own),
                steps=steps(own),
                seconds=5.0,
            )
            if sampler in LASTING:
                row[STEADY] = steady
            if sampler == CARRIED:
                row[BEFORE] = {
                    "metrics": metrics(size, 16, {}),
                    "steps": steps({}),
                    STEADY: dict(shake_px=size * SHAKE, smpl22_accel_mm=size * SWING),
                }
            found.append(row)
    return found


GOOD = dict(ball_m=0.03, pelvis_m=0.03)


@pytest.fixture
def jobs(tmp_path):
    """Writes the two jobs. ``gains`` are by generation, or by generation and match."""

    def write(gains, sets=tuple(SETS), geometry=None, **other):
        summary = dict(
            source_run="R", source_sha256="w", training_commit="c", commit="e",
            generation_weights="ema 0.999", config=dict(total=50_000),
            dataset=dict(inputs_sha256="i", teacher_sha256="t", features={"v": "f"}),
        )  # fmt: skip
        made = dict(
            lasting={s: gains.get(s, {}) for s in LASTING},
            geometry={REGISTERED: geometry or {}},
        )
        for job, samplers in made.items():
            for sampler, better in samplers.items():
                for part in sets if job == "lasting" else SETS:
                    place = tmp_path / job / sampler.name / part
                    place.mkdir(parents=True)
                    own = better.get(part, better)
                    text = json.dumps(rows(part, sampler, own))
                    (place / "views.json").write_text(text)
            own = summary | dict(planned=[s.name for s in LASTING], result={})
            if job == "lasting":
                own |= other
            (tmp_path / job / "summary.json").write_text(json.dumps(own))
        return tmp_path / "lasting", tmp_path / "geometry"

    return write


def test_the_best_on_the_line_is_chosen_and_then_confirmed(jobs):
    gains = {
        CARRIED: GOOD,
        DRAWN: dict(ball_m=0.05, pelvis_m=0.05),
        MOVING: dict(ball_m=0.09, pelvis_m=-0.01),
        SHORT: dict(ball_m=0.08, pelvis_m=0.08, mpjpe_mm=3.0, shake=1.6, swing=1.7),
    }
    result = summarize(*jobs(gains), partial=False)
    its = result["sets"]["match_001"]["generations"]
    assert its[CARRIED.name]["minus_main"]["ball_m"]["mean"] == pytest.approx(-0.03)
    assert its[SHORT.name]["times"]["shake_px"] == pytest.approx(1.6)
    failed = {
        s.name: [key for key, good in its[s.name]["line"].items() if not good]
        for s in LASTING
    }
    assert failed == {
        CARRIED.name: [],
        DRAWN.name: [],
        MOVING.name: ["pelvis_m"],
        SHORT.name: ["shake_px", "smpl22_accel_mm"],
    }
    found = result["verdict"]
    main = result["sets"]["match_001"]["main"]["scores"]
    share = 1 - sum(0.05 / main[k]["mean"] for k in ("ball_m", "pelvis_m")) / 2
    assert found["on_the_line"][DRAWN.name] == pytest.approx(share)
    assert found["chosen"] == DRAWN.name and found["adopted"] is True
    assert all(x["same"] for x in result["checks"].values())
    text = markdown(result)
    assert "選んだ生成: P2a" in text and "として採用する" in text


def test_what_fails_in_the_other_match_has_no_successor(jobs):
    """Although another one holds the line in both."""
    best = dict(ball_m=0.05, pelvis_m=0.05)
    gains = {
        CARRIED: GOOD,
        DRAWN: dict(match_001=best, match_006=best | dict(shake=1.21)),
    }
    result = summarize(*jobs(gains), partial=False)
    other = result["sets"]["match_006"]["generations"]
    assert all(other[CARRIED.name]["line"].values())
    assert result["verdict"]["chosen"] == DRAWN.name
    assert result["verdict"]["adopted"] is False
    assert "2 番目の生成には移らない" in markdown(result)


@pytest.mark.parametrize(
    "change",
    [
        dict(ball_m=0.0),
        dict(pelvis_m=-0.001),
        dict(mpjpe_mm=-0.51),
        dict(shake=1.21),
        dict(swing=1.21),
    ],
)
def test_every_part_of_the_line_counts(jobs, change):
    result = summarize(*jobs({CARRIED: GOOD | change}), partial=False)
    line = result["sets"]["match_001"]["generations"][CARRIED.name]["line"]
    assert sum(line.values()) == 4
    assert result["verdict"] == dict(on_the_line={}, chosen=None, adopted=False)
    assert "採用なし" in markdown(result)


def test_at_the_limits_the_line_holds(jobs):
    gains = GOOD | dict(mpjpe_mm=-0.49, shake=1.19, swing=1.19)
    result = summarize(*jobs({CARRIED: gains}), partial=False)
    assert result["verdict"]["chosen"] == CARRIED.name


def test_the_first_match_gives_the_choice_alone(jobs):
    places = jobs({CARRIED: GOOD}, sets=("match_001",))
    with pytest.raises(ValueError, match="--partial"):
        summarize(*places, partial=False)
    result = summarize(*places, partial=True)
    assert result["verdict"]["chosen"] == CARRIED.name
    assert result["verdict"]["adopted"] is None and [*result["sets"]] == ["match_001"]
    assert "まだ終わっていない" in markdown(result)
    assert len(guesses(result["sets"])) == 16


def test_generations_that_should_be_the_same_are_required_to_be(jobs):
    far = jobs({}, geometry=dict(ball_m=0.06))
    with pytest.raises(ValueError, match="not those of the evaluation"):
        summarize(*far, partial=False)


@pytest.mark.parametrize(
    ("other", "message"),
    [
        (dict(source_sha256="other"), "source_sha256"),
        (dict(planned=[CARRIED.name]), "planned other"),
    ],
)
def test_other_weights_or_another_plan_give_no_table(jobs, other, message):
    with pytest.raises(ValueError, match=message):
        summarize(*jobs({CARRIED: GOOD}, **other), partial=False)
