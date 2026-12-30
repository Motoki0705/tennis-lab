"""Made-up generations whose shares and differences are known, through the whole table."""

import json

import numpy as np
import pytest

from src.tasks.mono_scene_fm.selfcorrect import cause_tables, some
from src.tasks.mono_scene_fm.selfcorrect.cause_tables import (
    ALL,
    ALONE,
    LAST,
    WRITTEN,
    markdown,
    share,
    summarize,
)
from src.tasks.mono_scene_fm.selfcorrect.score import (
    EVERY,
    GEOMETRY_ONLY,
    REGISTERED,
    SHOWN,
    SOME,
)

SETS = dict(match_001=(11, 4), match_006=(37, 3))
READ = (5, 9, 13)
SCALE = {key: 100.0 if key == "mpjpe_mm" else 1.0 for key in SHOWN}


def scored():
    return {
        part: [
            dict(clip=f"{part}-clip_{i:03d}", camera=f"cam{c}", file=f"{i:03d}-{c}.npz")
            for i in range(clips)
            for c in range(cameras)
        ]
        for part, (clips, cameras) in SETS.items()
    }


def plain(k):
    """Without drawings."""
    return 0.5 - 0.004 * k


def drawn(kept):
    """The gain of a reading step is 6 cm, and ``kept`` of it stays for one step."""

    def error(k):
        gain = 0.06 if k in READ else 0.06 * kept if k - 1 in READ else 0.0
        return plain(k) - gain

    return error


def last(k):
    return plain(k) - (0.06 if k == 16 else 0)


def every(k, more=0.0):
    return plain(k) - (0.06 + more * (k > 2) if k > 1 else 0)


def rows(part, error, names=None):
    """The clips differ by a factor, and so do their gains."""
    found = []
    for row in scored()[part]:
        size = 1 + 0.02 * (int(row["clip"][-3:]) % 7)
        metrics = [
            {key: SCALE[key] * size * error(k) for key in SHOWN} for k in range(1, 17)
        ]
        if row["clip"].endswith("002") and part == "match_006":
            metrics = [m | dict(ball_m=None, ball_px=None) for m in metrics]
        steps = [dict(step=k, metrics=m) for k, m in enumerate(metrics, 1)]
        found.append(row | dict(metrics=metrics[-1], steps=steps, seconds=2.0))
    return found


@pytest.fixture
def runs(tmp_path):
    """Writes the three evaluations. ``change`` names what is other than usual."""

    def write(kept=0.2, more=0.0, lines=59, **change):
        views = [file for _, file in some.chosen(scored())]
        dataset = dict(inputs_sha256="i", teacher_sha256="t", features={"v": "f"})
        summary = dict(
            source_run="R", source_sha256="w", training_commit="c", commit="e",
            generation_weights="ema 0.999", config=dict(total=50_000), dataset=dataset,
        )  # fmt: skip
        made = dict(
            run={REGISTERED: drawn(0.2), EVERY: lambda k: every(k, more)},
            geometry={REGISTERED: drawn(0.2), GEOMETRY_ONLY: plain},
            causes={LAST: last, ALONE: plain, WRITTEN: drawn(kept)},
        )
        made["causes"] = change.pop("causes", made["causes"])
        for run, samplers in made.items():
            for sampler, error in samplers.items():
                for part in SETS:
                    place = tmp_path / run / sampler.name / part
                    place.mkdir(parents=True)
                    (place / "views.json").write_text(json.dumps(rows(part, error)))
            own = summary | change.pop(run, {})
            if run == "causes":
                own |= dict(
                    planned=[LAST.name, ALONE.name, WRITTEN.name],
                    result={s.name: {} for s in samplers},
                    some=dict(sampler=EVERY.name, views=views),
                )
            (tmp_path / run / "summary.json").write_text(json.dumps(own))
        by_file = {
            (part, r["file"]): dict(set=part, view=r["file"], **r)
            for part in SETS
            for r in rows(part, lambda k: every(k, more))
        }
        order = some.chosen(scored())[:lines]
        text = "".join(json.dumps(by_file[key]) + "\n" for key in order)
        (tmp_path / "causes" / EVERY.name).mkdir()
        (tmp_path / "causes" / EVERY.name / SOME).write_text(text)
        return [tmp_path / run for run in made]

    return write


@pytest.mark.parametrize(
    ("kept", "cause"), [(0.2, "taught"), (0.4, "both"), (0.7, "state")]
)
def test_what_stays_of_the_gain_decides(runs, kept, cause):
    result = summarize(*runs(kept), partial=False)
    for part in SETS:
        for its, stays in (("main", 0.2), ("written", kept)):
            for key in ("ball_m", "pelvis_m"):
                cells = result["kept"][its][part][key]
                assert cells.keys() == {"5", "9", "13", ALL}
                for cell in cells.values():
                    assert cell["mean"] == pytest.approx(stays)
                    # All clips lose the same share, so that of any draw is this one.
                    assert cell["ci95"] == pytest.approx([stays, stays])
    assert result["verdict"]["where_it_goes"]["cause"] == cause
    assert f"{100 * kept:.0f}% [" in markdown(result)


@pytest.mark.parametrize(
    ("more", "word"), [(0.0, "two"), (0.019, "open"), (0.05, "adds_up")]
)
def test_the_curves_are_two_only_if_the_history_has_no_say(runs, more, word):
    result = summarize(*runs(more=more), partial=False)
    assert result["some_views"] == dict(match_001=22, match_006=37)
    for part in SETS:
        found = result["verdict"]["two_curves"][part]
        # 1.9 cm in the smallest clips is more than 2 cm in the largest ones.
        assert found == dict(ball_m=word, pelvis_m=word)
    labels = result["labels"]
    shown = [labels[name] for name in result["same_views"]["match_006"]]
    assert shown == [
        "主（4 ステップごとに描く）",
        "Geometry だけ",
        "毎ステップ描く",
        "最後に 1 回",
    ]


def test_the_ends_and_the_guesses(runs):
    result = summarize(*runs(), partial=False)
    for part, clips in dict(match_001=11, match_006=37).items():
        size = np.mean([1 + 0.02 * (i % 7) for i in range(clips)])
        gap = result["ends"]["last_minus_main"][part]["pelvis_m"]
        assert gap["mean"] == pytest.approx(-0.06 * size) and gap["rallies"] == clips
        assert gap["ci95"][0] < gap["mean"] < gap["ci95"][1] < 0
        assert result["ends"]["last_minus_every"][part]["pelvis_m"]["mean"] == 0
        # The clip without labels of the ball is not a zero.
        ball = result["ends"]["last_minus_main"][part]["ball_m"]
        assert ball["rallies"] == clips - (part == "match_006")
    said = {(g["guess"], g["set"], g["metric"]): g for g in result["guesses"]}
    assert len(said) == len(result["guesses"]) == 8 + 20
    one = "読まないステップで、「Geometry だけ」と主の差が ±2 cm"
    found = said[one, "match_006", "pelvis_m"]
    assert found["right"] and found["value"] == pytest.approx(0.012, rel=0.1)
    one = "「最後に 1 回」の最後が 0.36〜0.39 m"
    assert said[one, "match_001", "pelvis_m"]["value"] == pytest.approx(0.376, rel=0.1)
    text = markdown(result)
    assert "途中まで" not in text and "（36本）" in text and "全部同じ" in text


def test_a_job_that_ended_early_says_so_and_decides_nothing_from_a_part(runs):
    places = runs(lines=9)
    with pytest.raises(ValueError, match="Only 9 of 59"):
        summarize(*places, partial=False)
    result = summarize(*places, partial=True)
    assert result["verdict"].keys() == {"where_it_goes"}
    text = markdown(result)
    assert (
        "途中まで: 59 視点のうち 9" in text and "そろっていないので、判定しない" in text
    )


def test_without_the_last_generations_there_is_the_first(runs):
    places = runs(causes={LAST: last, ALONE: plain}, lines=0)
    with pytest.raises(ValueError, match="only 2 generations"):
        summarize(*places, partial=False)
    result = summarize(*places, partial=True)
    assert result["ends"].keys() == {"last_minus_main", "last_minus_every"}
    assert not result["verdict"] and "same_views" not in result
    assert "「書き込み」の生成がないので" in markdown(result)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (dict(geometry=dict(source_sha256="other")), "source_sha256"),
        (dict(geometry=dict(config=dict(total=20_000))), "config"),
        (dict(causes={LAST: last, ALONE: every, WRITTEN: drawn(0.2)}), "not those of"),
        (dict(causes={LAST: every, ALONE: plain, WRITTEN: drawn(0.2)}), "not those of"),
    ],
)
def test_what_may_not_be_compared_is_refused(runs, change, message):
    with pytest.raises(ValueError, match=message):
        summarize(*runs(**change), partial=False)


def test_other_views_are_refused(runs):
    places = runs()
    file = places[2] / WRITTEN.name / "match_006" / "views.json"
    file.write_text(json.dumps(json.loads(file.read_text())[1:]))
    with pytest.raises(ValueError, match="other views"):
        summarize(*places, partial=False)


def test_there_is_no_share_of_no_gain():
    rng = np.random.default_rng(0)
    after, reading = rng.normal(0.02, 0.01, 11), rng.normal(0.05, 0.01, 11)
    found = share(after, reading)
    assert found["mean"] == pytest.approx(after.mean() / reading.mean())
    assert found["ci95"][0] < found["mean"] < found["ci95"][1]
    assert share(after, -reading)["mean"] is share(after, -reading)["ci95"] is None
    # One clip carries all of the gain, so many draws have none.
    lonely = np.array([0.2, *[-0.01] * 10])
    found = share(after, lonely)
    assert (
        found["mean"] > 0 and found["ci95"] is None and found["draws_without_gain"] > 0
    )
    assert "区間なし" in cause_tables.percent(found)
