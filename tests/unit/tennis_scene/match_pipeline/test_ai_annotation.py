"""Annotate clips beside the build, with a replaced Codex turn."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from threading import Event, current_thread, main_thread
from types import SimpleNamespace
from typing import Any

import pytest

from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.match_pipeline import ai_annotation
from src.tennis_scene.match_pipeline.progress import (
    MatchProgress,
    StageFailure,
    StageResult,
)
from tests.support.time_limit import time_limit

SECONDS = 10


def _clip(number: int) -> Any:
    record = SimpleNamespace(clip_name=f"clip_{number:03d}")
    return SimpleNamespace(inputs=SimpleNamespace(record=record))


class _Build:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.waiting = Event()
        self.turns: dict[str, Callable[[], None]] = {}

    def annotate_clip(self, _layout: Any, clip: Any, *_: Any, **__: Any) -> StageResult:
        self.turns.get(clip.inputs.record.clip_name, lambda: None)()
        return StageResult(())

    def announce(self, name: str, *_: Any, timeout_factor: int | None = 1) -> None:
        if current_thread() is main_thread() and timeout_factor is None:
            assert name == "ai_annotation"
            self.waiting.set()

    def annotating(self, parallel: int) -> Any:
        progress = MatchProgress(self.root / "progress.json", self.root, {})
        return ai_annotation.annotate_beside(
            MatchLayout(self.root / "match_001"),
            self.root / "ai_annotation",
            progress,
            binary="codex",
            worker=Any,
            players_per_side=1,
            parallel=parallel,
        )

    @property
    def statuses(self) -> dict[str, str]:
        stages = json.loads((self.root / "progress.json").read_bytes())["stages"]
        return {
            name.removeprefix("ai_annotation/"): stage["status"]
            for name, stage in stages.items()
        }


@pytest.fixture
def build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Build:
    build = _Build(tmp_path)
    monkeypatch.setattr(ai_annotation, "_require_command_sandbox", lambda *_: None)
    monkeypatch.setattr(ai_annotation, "annotate_clip", build.annotate_clip)
    monkeypatch.setattr(ai_annotation, "announce_stage", build.announce)
    monkeypatch.setattr(ai_annotation.shutil, "which", lambda _: "ffmpeg")
    return build


def test_build_goes_on_while_a_clip_is_annotated(build: _Build) -> None:
    started, released = Event(), Event()

    def turn() -> None:
        started.set()
        assert released.wait(SECONDS)

    build.turns["clip_000"] = turn
    with time_limit(SECONDS), build.annotating(parallel=1) as annotate:
        annotate(_clip(0))
        assert started.wait(SECONDS)
        assert build.statuses == {"clip_000": "running"}
        released.set()
    assert build.statuses == {"clip_000": "complete"}


def test_failed_clip_stops_the_build_after_every_clip_was_tried(build: _Build) -> None:
    def fail() -> None:
        raise StageFailure("no valid answer", {})

    build.turns["clip_000"] = fail
    reached = False
    with (
        time_limit(SECONDS),
        pytest.raises(ValueError, match="failed: clip_000: no valid answer$"),
        build.annotating(parallel=1) as annotate,
    ):
        for number in range(3):
            annotate(_clip(number))
        reached = True
    assert reached
    assert build.statuses == {
        "clip_000": "failed",
        "clip_001": "complete",
        "clip_002": "complete",
    }


def test_failed_build_finishes_only_the_clips_in_progress(build: _Build) -> None:
    started = Event()

    def turn() -> None:
        started.set()
        # The build waits for this clip and has no deadline of its own meanwhile.
        assert build.waiting.wait(SECONDS)

    build.turns["clip_000"] = turn
    with (
        time_limit(SECONDS),
        pytest.raises(RuntimeError, match="GPU stage failed"),
        build.annotating(parallel=1) as annotate,
    ):
        for number in range(3):
            annotate(_clip(number))
        assert started.wait(SECONDS)
        raise RuntimeError("GPU stage failed")
    assert build.statuses == {"clip_000": "complete"}
