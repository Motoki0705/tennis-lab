"""The generations that ask where the gain of a drawing goes, from one training on."""

import json

import pytest

from src.tasks.mono_scene_fm.selfcorrect import cause_tables, job, some
from src.tasks.mono_scene_fm.selfcorrect.config import NAME
from src.tasks.mono_scene_fm.selfcorrect.score import (
    CAUSES,
    EVERY,
    GEOMETRY_ONLY,
    REGISTERED,
    SHOWN,
    SOME,
)
from src.utils.io import load_json, save_json
from tests.integration.tasks.mono_scene_fm.selfcorrect.test_job import (
    RUN,
    host,
    world,
)

__all__ = ["host", "world"]  # the fixtures
((LAST, ALONE), (WRITTEN,)) = CAUSES
DRAWINGS = {LAST: 1, ALONE: 0, WRITTEN: 3}


@pytest.fixture
def trained(host, tmp_path, monkeypatch):
    """The plan names the views of this small world, in the order of the rule."""
    host.patch.setattr(job, "check_first", lambda *_: dict(passed=True))
    host.start(RUN, "train", NAME)
    monkeypatch.setattr(some, "PLAN", tmp_path / "plan.json")

    def write(scored):
        files = [file for _, file in some.chosen(scored)]
        save_json(dict(views=files), some.PLAN)
        return some.planned(scored)

    monkeypatch.setattr(job, "some_views", write)
    return host


def test_every_view_has_the_errors_of_all_steps(trained):
    output = trained.start("20261230T000000Z-00ab", "evaluate", NAME, RUN, "causes")
    summary = load_json(output / "summary.json")
    names = [s.name for s in DRAWINGS]
    assert summary["planned"] == names == [*summary["result"]]
    assert load_json(output / "samplers.json") == summary["result"]
    for sampler, drawings in DRAWINGS.items():
        for part, count in dict(match_001=1, match_006=4).items():
            place = output / sampler.name / part
            views = load_json(place / "views.json")
            assert len(views) == count == len([*(place / "predictions").iterdir()])
            for view in views:
                check(view, drawings, written=3 * sampler.written)
    # The one that draws after every step has some of the views, in their order.
    lines = (output / EVERY.name / SOME).read_text().splitlines()
    rows = [json.loads(line) for line in lines]
    assert summary["some"] == dict(
        sampler="steps-16-draw-every", views=[r["view"] for r in rows]
    )
    assert load_json(some.PLAN)["views"] == summary["some"]["views"]
    for row in rows:
        check(row, 15, written=0)
        path = output / EVERY.name / row["set"] / "predictions" / row["view"]
        assert path.is_file()
    assert {r["set"] for r in rows} == {"match_001", "match_006"}


def test_the_tables_take_the_files_of_the_jobs(trained, monkeypatch):
    """Three jobs of the same weights. They share all but the generations."""
    places = []
    for i, samplers in enumerate(
        [(REGISTERED, EVERY), (REGISTERED, GEOMETRY_ONLY), None]
    ):
        with monkeypatch.context() as patch:
            if samplers:
                patch.setattr(job, "CAUSES", (samplers,))
                patch.setattr(job, "generate_some", lambda *_: None)
            run = f"20261230T00000{i}Z-00ab"
            places.append(trained.start(run, "evaluate", NAME, RUN, "causes"))
    result = cause_tables.summarize(*places, partial=False)
    # On the CPU the same generation is the same in every job.
    assert len(result["checks"]) == 6
    assert all(found["same"] for found in result["checks"].values())
    assert result["views"] == dict(match_001=1, match_006=4)
    assert result["verdict"].keys() == {"where_it_goes", "two_curves"}
    text = cause_tables.markdown(result)
    assert all(label in text for label in result["labels"].values())


def check(view, drawings, written):
    assert view["calls"].get("drawing", 0) == drawings
    assert view["calls"].get("written", 0) == written
    assert [s["step"] for s in view["steps"]] == [*range(1, 17)]
    assert sum(s["redrawn"] for s in view["steps"]) == drawings
    assert all(s["metrics"].keys() == {*SHOWN} for s in view["steps"])
    for key in SHOWN:
        # The estimate of the last step is the scene that is scored.
        assert view["steps"][-1]["metrics"][key] == pytest.approx(
            view["metrics"][key], rel=1e-3
        )


def test_what_is_complete_stays_when_a_later_generation_fails(trained, monkeypatch):
    real, asked = job.generate, []

    def generate(*arguments):
        asked.append(arguments[-1])
        if len(asked) == 2:
            raise RuntimeError("out of time")
        return real(*arguments)

    monkeypatch.setattr(job, "generate", generate)
    with pytest.raises(RuntimeError, match="out of time"):
        trained.start("20261230T000001Z-00ab", "evaluate", NAME, RUN, "causes")
    assert asked == [*CAUSES]
    (output,) = (p.parent for p in trained.runs.rglob("samplers.json"))
    summary = load_json(output / "summary.json")
    assert [*summary["result"]] == [LAST.name, ALONE.name] == summary["planned"][:2]
    assert len(load_json(output / LAST.name / "match_006/views.json")) == 4


def test_another_list_of_views_stops_before_the_grids(trained, monkeypatch):
    monkeypatch.setattr(job, "some_views", some.planned)
    save_json(dict(views=["clip_000-cam0.npz"]), some.PLAN)
    monkeypatch.setattr(job, "Grids", None)
    with pytest.raises(ValueError, match="other views than the rule"):
        trained.start("20261230T000002Z-00ab", "evaluate", NAME, RUN, "causes")
