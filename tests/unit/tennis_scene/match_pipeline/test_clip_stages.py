"""Record, bound and stop the stages of several clips, without worker processes."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator
from pathlib import Path
from threading import Barrier, Event, get_ident

import pytest

from src.tennis_scene.match_pipeline import clip_stages
from src.tennis_scene.match_pipeline.clip_stages import ClipStages
from src.tennis_scene.match_pipeline.deadline import WORKER_FD
from src.tennis_scene.match_pipeline.progress import MatchProgress, StageResult
from tests.support.tennis_scene.clip_stages import CallingThreadPool
from tests.support.time_limit import time_limit

SECONDS = 10


@pytest.fixture
def progress(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MatchProgress:
    monkeypatch.setattr(clip_stages, "CpuPool", CallingThreadPool)
    return MatchProgress(tmp_path / "progress.json", tmp_path, {})


def _statuses(progress: MatchProgress) -> dict[str, str]:
    stages = json.loads(progress.path.read_bytes())["stages"]
    return {name: stage["status"] for name, stage in stages.items()}


def test_clips_run_side_by_side_and_return_their_own_details(
    progress: MatchProgress,
) -> None:
    both = Barrier(2)

    def measure(frames: int) -> StageResult:
        both.wait(SECONDS)
        return StageResult((), {"frames": frames})

    with time_limit(SECONDS), ClipStages(progress, workers=2) as stages:
        details = stages.run("tracking", measure, {"a": (3,), "b": (5,)})
    assert details == {"a": {"frames": 3}, "b": {"frames": 5}}
    assert _statuses(progress) == {"tracking/a": "complete", "tracking/b": "complete"}


def test_clip_that_already_runs_finishes_after_a_failure(
    progress: MatchProgress,
) -> None:
    running, failing, returned = Event(), Event(), Event()

    def fail() -> StageResult:
        assert running.wait(SECONDS)
        failing.set()
        raise ValueError("no court")

    def finish() -> StageResult:
        running.set()
        assert failing.wait(SECONDS)
        assert not returned.wait(0.2)
        return StageResult(())

    steps = {"a": fail, "b": finish}
    with time_limit(SECONDS), ClipStages(progress, workers=2) as stages:
        with pytest.raises(ValueError, match="^no court$"):
            stages.run("tracking", lambda clip: steps[clip](), {"a": ("a",), "b": ("b",)})
        returned.set()
    assert _statuses(progress) == {"tracking/a": "failed", "tracking/b": "complete"}


def test_no_clip_starts_after_a_failure(progress: MatchProgress) -> None:
    def fail(clip: str) -> StageResult:
        raise ValueError(f"no court in {clip}")

    with (
        time_limit(SECONDS),
        pytest.raises(ValueError, match="^no court in a$"),
        ClipStages(progress, workers=1) as stages,
    ):
        stages.run("tracking", fail, {"a": ("a",), "b": ("b",)})
    assert _statuses(progress) == {"tracking/a": "failed"}


@pytest.fixture
def deadlines(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[], dict[int, str]]]:
    """The stage with a deadline of each thread, read as the supervisor reads it."""
    read_fd, write_fd = os.pipe()
    monkeypatch.setenv(WORKER_FD, str(write_fd))
    current: dict[int, str] = {}

    def received() -> dict[int, str]:
        for record in os.read(read_fd, 65536).splitlines():
            event = json.loads(record)
            if event["timeout_factor"] is None:
                current.pop(event["thread"], None)
            else:
                current[event["thread"]] = event["stage"]
        return dict(current)

    try:
        yield received
    finally:
        os.close(read_fd)
        os.close(write_fd)


def test_only_the_clip_has_a_deadline_while_it_runs(
    progress: MatchProgress, deadlines: Callable[[], dict[int, str]]
) -> None:
    during = {}

    def measure() -> StageResult:
        during.update(deadlines())
        return StageResult((), {"thread": get_ident()})

    with time_limit(SECONDS), ClipStages(progress, workers=1) as stages:
        details = stages.run("tracking", measure, {"a": ()})
    assert during == {details["a"]["thread"]: "tracking/a"}
    assert list(deadlines().values()) == ["tracking"]
