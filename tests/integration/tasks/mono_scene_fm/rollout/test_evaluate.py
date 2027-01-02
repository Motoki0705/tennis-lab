"""From a trained E038 to the choice of its drawings, on the small server."""

from __future__ import annotations

from contextlib import nullcontext
from multiprocessing import dummy
from types import SimpleNamespace

import pytest
import torch

from src.tasks.mono_scene_fm.rollout import evaluate, results, study
from src.tasks.mono_scene_fm.rollout.config import NAME
from src.tasks.mono_scene_fm.rollout.evaluate import conditions_of
from src.tasks.mono_scene_fm.rollout.generations import IDENTITY
from src.tasks.mono_scene_fm.rollout.tables import Tables
from tests.integration.tasks.mono_scene_fm.rollout.test_job import (
    RUN,
    host,
    read,
    server,
    world,
)
from tests.integration.tasks.mono_scene_fm.selfcorrect import test_job as earlier
from tests.support.tasks.mono_scene_fm.rollout import StickSoles
from tests.support.tasks.mono_scene_fm.selfcorrect import Sticks

__all__ = ["host", "server", "world"]  # the fixtures
RULE = ("--rule", "step-before")
TRAINED = (RUN, "--training", NAME, *RULE)


@pytest.fixture
def evaluator(server, monkeypatch):
    """Scores in threads, for other processes would not know of the small server."""
    threads = torch.get_num_threads()
    cfg = server.cfg.model_copy(update=dict(undecided=()))
    monkeypatch.setattr(study, "load", lambda name=NAME: cfg)
    server.begin(RUN, "train")
    for where, name, value in (
        (evaluate, "load", lambda name: cfg),
        (evaluate, "with_soles", lambda files, *_: Tables(files, StickSoles())),
        (evaluate, "sdpa_kernel", lambda _: nullcontext()),
        (evaluate, "LimbFK", lambda _: Sticks()),
        (evaluate, "Body", earlier.job.Body),
        (evaluate, "multiprocessing", SimpleNamespace(get_context=lambda _: dummy)),
    ):
        monkeypatch.setattr(where, name, value)

    def start(run, *arguments):
        monkeypatch.setattr(earlier.job, "main", evaluate.main)
        return server.start(run, *arguments)

    yield start
    torch.set_num_threads(threads)


def run_of(i):
    return f"20270103T00000{i}Z-00ab"


def test_the_choice_and_the_report_of_a_run(evaluator, server, tmp_path):
    made = evaluator(run_of(0), "generate", "steps", *TRAINED)
    summary = read(made / evaluate.SUMMARY)
    place = evaluate.directories() / summary["name"]
    views = summary["views"]
    assert list(views) == ["match_001"] and summary["training_commit"] == "abc"
    assert summary["result"]["made"] == len(views["match_001"])
    # Nothing that is large, or shows a player, is among the outputs.
    assert [p.name for p in made.iterdir()] == [evaluate.SUMMARY]
    # The same words go on in the same place, where nothing is left to do.
    again = read(evaluator(run_of(1), "generate", "steps", *TRAINED) / evaluate.SUMMARY)
    assert (again["name"], again["result"]["made"]) == (summary["name"], 0)

    scored = evaluator(run_of(2), "score", summary["name"], "--workers", "2")
    assert read(scored / evaluate.SCORES / IDENTITY)["name"] == summary["name"]
    found = results.result_of(results.read_scores(scored))
    assert len(found["seeds"][0]["conditions"]) == 37
    assert "choice" in found and results.markdown(found)

    trial = evaluator(run_of(6), "generate", "steps", *TRAINED, "--trial")
    assert read(trial / evaluate.SUMMARY)["name"] != summary["name"]

    # A view that is missing stops the scores, and not the ones that are there.
    (place / "match_001" / views["match_001"][0]).with_suffix(".json").unlink()
    with pytest.raises(ValueError, match="1 views missing"):
        evaluator(run_of(3), "score", summary["name"], "--workers", "2")

    last = ("generate", "report", *TRAINED, "--drawn", "4,8")
    summary = read(evaluator(run_of(4), *last) / evaluate.SUMMARY)
    assert list(summary["views"]) == ["match_001", "match_006"]
    scored = evaluator(run_of(5), "score", summary["name"], "--workers", "2")
    target = tmp_path / "tables"
    server.patch.setattr("sys.argv", ["results", str(scored), "--output", str(target)])
    results.main()
    assert "### 足の状態" in (target / "results.md").read_text()
    assert read(target / "results.json")["made_of"]["stage"] == "report"


def test_a_trial_takes_the_longest_and_the_shortest_view():
    rows = [dict(file=f, frames=n) for f, n in zip("abcd", (5, 9, 9, 7), strict=True)]
    assert [r["file"] for r in evaluate.ends(rows)] == ["b", "a"]


def test_a_stage_gets_what_it_needs_and_nothing_else():
    def made(stage, drawn=None, second=None):
        return len(conditions_of(stage, 16, "step-before", drawn, second))

    assert made("steps") == 37
    assert made("seeds", (9,), (4, 8, 12)) == 6
    assert made("report", (9,)) == 3
    for stage, *sets in (
        ("steps", (9,)),
        ("seeds", (9,)),
        ("report",),
        ("report", (9,), (4,)),
    ):
        with pytest.raises(ValueError, match="not with these sets"):
            made(stage, *sets)
