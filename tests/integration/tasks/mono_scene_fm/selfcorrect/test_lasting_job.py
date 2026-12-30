"""The generations that try to keep the gain of a drawing, from one training on."""

import copy

import numpy as np
import pytest
import torch

from src.tasks.mono_scene_fm.selfcorrect import estimates, job, lasting_tables
from src.tasks.mono_scene_fm.selfcorrect.config import NAME
from src.tasks.mono_scene_fm.selfcorrect.score import (
    BEFORE,
    LASTING,
    REGISTERED,
    SHOWN,
    STEADY,
)
from src.utils.io import load_json, save_json
from tests.integration.tasks.mono_scene_fm.selfcorrect.test_job import (
    RUN,
    compare_conditions,
    host,
    world,
)

__all__ = ["host", "world"]  # the fixtures
CARRIED, DRAWN, MOVING, SHORT = LASTING
VIEWS = dict(match_001=1, match_006=4)
CHANGED = ("ball_3d", "player_position")


@pytest.fixture
def changed(host):
    """After so few updates a drawing changes nothing that would be seen here."""
    real = job.finished

    def finished(*arguments):
        network, *others = real(*arguments)
        rng = torch.Generator().manual_seed(0)
        with torch.no_grad():
            for p in network.parameters():
                p += 0.1 * torch.randn(p.shape, generator=rng)
        return network, *others

    host.patch.setattr(job, "check_first", lambda *_: dict(passed=True))
    host.patch.setattr(job, "finished", finished)
    return host


def test_each_leaves_its_scenes_its_errors_and_all_its_estimates(changed):
    host = changed
    host.start(RUN, "train", NAME)
    main = host.start("20261231T000000Z-00ab", "evaluate", NAME, RUN, "main")
    output = host.start("20261231T000001Z-00ab", "evaluate", NAME, RUN, "lasting")
    kept = output.parent / job.ESTIMATES
    summary = load_json(output / "summary.json")
    assert [*summary["result"]] == [s.name for s in LASTING] == summary["planned"]
    assert not list(output.rglob(job.ESTIMATES))  # nothing of it goes to Drive
    for sampler in LASTING:
        for part, count in VIEWS.items():
            place = output / sampler.name / part
            views = load_json(place / "views.json")
            assert len(views) == count == len([*(place / "predictions").iterdir()])
            for view in views:
                name = f"{view['clip']}-{view['camera']}.npz"
                its = estimates.load(kept / sampler.name / part / name)
                assert len(its.scenes) == sampler.steps + 1
                with np.load(place / "predictions" / name) as scored:
                    last = its.scenes[-1].arrays()
                    assert all(np.array_equal(last[k], scored[k]) for k in scored)
                    check(sampler, view, scored, main, kept / sampler.name / part, name)
    # The tables take the files as they are. On the CPU two jobs make the same.
    result = lasting_tables.summarize(output, main, partial=False)
    assert all(found["same"] for found in result["checks"].values())
    assert {p: x["views"] for p, x in result["sets"].items()} == VIEWS
    text = lasting_tables.markdown(result)
    assert all(label in text for label in result["labels"].values())


def check(sampler, view, scored, main, kept, name):
    assert view["calls"]["drawing"] == 3
    assert all(x > 0 for x in view[STEADY].values())
    assert [s["step"] for s in view["steps"]] == [*range(1, sampler.steps + 1)]
    reads = [s["step"] for s in view["steps"] if s["redrawn"]]
    assert (
        reads
        == {
            CARRIED: [5, 9, 13],
            DRAWN: [*range(5, 17)],
            MOVING: [*range(5, 17)],
            SHORT: [2, 3, 4],
        }[sampler]
    )
    assert (BEFORE in view) == (kept / BEFORE).exists() == (sampler == CARRIED)
    if sampler != CARRIED:
        return
    # Without what was added it is the registered generation, of another job.
    part = kept.name
    (usual,) = (
        v
        for v in load_json(main / REGISTERED.name / part / "views.json")
        if f"{v['clip']}-{v['camera']}.npz" == name
    )
    before = view[BEFORE]
    assert before["metrics"] == usual["metrics"] != view["metrics"]
    assert before["steps"] == usual["steps"] != view["steps"]
    assert STEADY not in usual and before[STEADY] != view[STEADY]
    assert before["metrics"].keys() == {*SHOWN}
    path = estimates.load(kept / BEFORE / name)
    assert len(path.scenes) == 17
    with np.load(main / REGISTERED.name / part / "predictions" / name) as x:
        end = path.scenes[-1].arrays()
        assert all(np.array_equal(end[k], x[k]) for k in x)
        for key in x:
            assert np.array_equal(x[key], scored[key]) == (key not in CHANGED)


CHOSEN = "chosen", "--generation", DRAWN.name


@pytest.mark.parametrize(
    ("name", "line", "message"),
    [
        ("e036-a", ("lasting",), "draws nothing"),
        ("e036-a", CHOSEN, "draws nothing"),
        (NAME, CHOSEN, "makes all of them at once"),
        ("e036-d", ("chosen",), "belong together"),
        ("e036-d", ("main", *CHOSEN[1:]), "belong together"),
        ("e036-d", (*CHOSEN[:2], REGISTERED.name), "invalid choice"),
    ],
)
def test_only_a_condition_that_draws_makes_the_one_that_was_chosen(
    name, line, message, host, capsys
):
    with pytest.raises(SystemExit):
        host.start(RUN, "evaluate", name, RUN, *line)
    assert message in capsys.readouterr().err


def test_the_chosen_generation_is_compared_beside_the_registered_one(changed, tmp_path):
    host = changed
    runs = {
        name: f"20261231T00001{i}Z-00ab"
        for i, name in enumerate(("e036-a", NAME, "e036-d"))
    }
    for name, run in runs.items():
        host.start(run, "train", name)

    def evaluate(i, name, *line):
        return host.start(
            f"20261231T00002{i}Z-00ab", "evaluate", name, runs[name], *line
        )

    a, c, d = (
        evaluate(i, name, "all" if name == NAME else "main")
        for i, name in enumerate(runs)
    )
    lasting, own = evaluate(3, NAME, "lasting"), evaluate(4, "e036-d", *CHOSEN)
    made = load_json(own / "summary.json")
    assert [*made["result"]] == made["planned"] == [DRAWN.name]
    for part, count in VIEWS.items():
        views = load_json(own / DRAWN.name / part / "views.json")
        assert [v["calls"]["drawing"] for v in views] == [3] * count
        assert len([*(own / DRAWN.name / part / "events").iterdir()]) == count
    main = compare_conditions(host, tmp_path, "main", a, c, d)

    choice = lasting_tables.summarize(lasting, c, partial=False)
    choice["verdict"] = dict(on_the_line={}, chosen=DRAWN.name, adopted=True)
    save_json(choice, tmp_path / "choice/lasting.json")

    def compare(name, *scored, **others):
        options = dict(chosen=tmp_path / "choice", main=tmp_path / "main") | others
        return compare_conditions(host, tmp_path, name, *scored, **options)

    found = compare("chosen", a, lasting, own)
    assert {k: r["sampler"] for k, r in found["runs"].items()} == {
        "e036-a": REGISTERED.name,
        NAME: DRAWN.name,
        "e036-d": DRAWN.name,
    }
    assert found["job"]["compared"] == main["job"]["compared"] == 3 * 2 * 6
    whole = load_json(lasting / "summary.json")["result"] | made["result"]
    jobs = {NAME: load_json(lasting / "summary.json")["result"], "e036-d": whole}
    assert found["beside_main"].keys() == VIEWS.keys()
    for part, both in found["beside_main"].items():
        before = main["sets"][part]["main"]
        its = found["sets"][part]["main"]
        assert both["scores"].keys() == {*runs}
        for name, sides in both["scores"].items():
            assert ("chosen" in sides) == (name != "e036-a")
            for key, cell in sides["main"].items():
                assert cell == before["scores"][name][key]
                if name == "e036-a":
                    assert its["scores"][name][key] == cell
                    continue
                mean = sides["chosen"][key]["mean"]
                assert mean == its["scores"][name][key]["mean"] != cell["mean"]
                job_found = jobs[name][DRAWN.name][part]["errors"][key]
                assert mean == pytest.approx(job_found, rel=1e-5)
                assert sides["gain"][key]["mean"] == pytest.approx(mean - cell["mean"])
        assert both["differences"].keys() == {"C − A", "D − C"}
        for pair, sides in both["differences"].items():
            for key in sides["main"]:
                assert sides["main"][key] == before["differences"][pair][key]
                assert sides["chosen"][key] == its["differences"][pair][key]
    text = (tmp_path / "chosen/compare.md").read_text()
    assert "A、主の生成（e036-a）" in text and "**A は主の生成のまま**" in text
    assert "主の値ではない" in text and "絵を読んだ値" in text
    text = (tmp_path / "main/compare.md").read_text()
    assert "主の生成" not in text and "選んだ生成" not in text

    refuse_other_generations(host, tmp_path, compare, (a, c, d), lasting, own, choice)


def refuse_other_generations(host, tmp_path, compare, usual, lasting, own, choice):
    a, c, d = usual
    # None of them stands beside another one without a word, in either direction.
    for scored in ((a, c, own), (a, lasting, d)):
        with pytest.raises(ValueError, match="expected every registered sampler"):
            compare_conditions(host, tmp_path, "refused", *scored)
    for scored in ((a, lasting, d), (a, c, own)):
        with pytest.raises(
            ValueError, match="not the generations of|expected steps-16"
        ):
            compare("refused", *scored)
    with pytest.raises(ValueError, match="e036-d: given twice"):
        compare("refused", own, own)
    with pytest.raises(ValueError, match="A alone"):
        compare("refused", a)
    with pytest.raises(SystemExit):
        compare_conditions(host, tmp_path, "refused", own, chosen=tmp_path / "choice")
    # The one of the rule, from the very job that the rule has seen.
    other = copy.deepcopy(choice)
    other["verdict"] |= dict(adopted=False)
    save_json(other, tmp_path / "failed/lasting.json")
    with pytest.raises(ValueError, match="no generation was adopted"):
        compare("refused", own, chosen=tmp_path / "failed")
    other["verdict"] |= dict(chosen=MOVING.name, adopted=True)
    save_json(other, tmp_path / "moving/lasting.json")
    with pytest.raises(
        ValueError, match=f"expected {MOVING.name}, and has {DRAWN.name}"
    ):
        compare("refused", own, chosen=tmp_path / "moving")
    other = copy.deepcopy(choice)
    other["runs"]["lasting"]["summary_sha256"] = "0" * 64
    save_json(other, tmp_path / "another/lasting.json")
    with pytest.raises(ValueError, match="not the generations of"):
        compare("refused", lasting, own, chosen=tmp_path / "another")
    # Beside the registered generation of the same weights, and never without it.
    compare_conditions(host, tmp_path, "without-d", a, c)
    with pytest.raises(ValueError, match="the main comparison is without e036-d"):
        compare("refused", lasting, own, main=tmp_path / "without-d")
    doc = load_json(tmp_path / "main/compare.json")
    for change in (dict(checkpoint="0" * 64), dict(sampler=MOVING.name)):
        runs = doc["runs"] | {"e036-d": doc["runs"]["e036-d"] | change}
        save_json(doc | dict(runs=runs), tmp_path / "changed/compare.json")
        with pytest.raises(ValueError, match="e036-d: other weights"):
            compare("refused", own, main=tmp_path / "changed")
    save_json(doc | dict(code_sha256={}), tmp_path / "changed/compare.json")
    with pytest.raises(ValueError, match="has other code_sha256"):
        compare("refused", own, main=tmp_path / "changed")
    assert not (tmp_path / "refused").exists()
