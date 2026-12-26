"""Run the clip stages of a match build in real worker processes."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from src.tennis_scene.match_pipeline.clip_stages import ClipStages
from src.tennis_scene.match_pipeline.progress import MatchProgress, StageResult
from src.tennis_scene.pipeline.runtime.cpu_workers import CpuWorkerError
from src.utils.checksum import FileIntegrityError
from tests.support.time_limit import time_limit


class _NeedsTwoValues(Exception):
    """Pickle can send this exception, but the receiver cannot build it again."""

    def __init__(self, camera: str, frame: int) -> None:
        super().__init__(f"{camera} stops at frame {frame}")


def _write(path: Path) -> StageResult:
    path.write_text("tracks")
    return StageResult(
        (path,),
        {"worker": os.getpid(), "cuda": os.environ["CUDA_VISIBLE_DEVICES"]},
    )


def _worker(clip: str) -> tuple[str, int]:
    return clip, os.getpid()


def _fail(error: str) -> StageResult:
    if error == "integrity":
        raise FileIntegrityError("providers disagree", details={"path": "cam0.mp4"})
    raise _NeedsTwoValues("cam0", 7)


def test_workers_write_clip_files_and_report_their_errors(tmp_path: Path) -> None:
    progress = MatchProgress(tmp_path / "progress.json", tmp_path, {})
    inputs = {name: (tmp_path / f"{name}.txt",) for name in ("a", "b", "c")}
    with time_limit(120), ClipStages(progress, workers=2) as stages:
        details = stages.run("tracking", _write, inputs)
        with pytest.raises(FileIntegrityError, match="providers disagree.*cam0.mp4"):
            stages.run("ball_3d", _fail, {"a": ("integrity",)})
        # The pool still works after an error that cannot travel between processes.
        with pytest.raises(CpuWorkerError, match="a/ball_3d: _NeedsTwoValues: cam0 stops"):
            stages.run("ball_3d", _fail, {"a": ("unknown",)})
        again = stages.run("tracking", _write, inputs)
        mapped = stages.map("export", _worker, {"a": ("a",), "b": ("b",)})

    workers = {row["worker"] for row in details.values()}
    assert os.getpid() not in workers and len(workers) <= 2
    assert {row["cuda"] for row in details.values()} == {""}
    # The files and their digests are in the record, so nothing runs a second time.
    assert again == details
    stage = progress.document["stages"]["tracking/a"]
    assert list(stage["files"]) == ["a.txt"] and stage["attempt"] == 1
    assert {clip: name for clip, (name, _) in mapped.items()} == {"a": "a", "b": "b"}
    assert os.getpid() not in {worker for _, worker in mapped.values()}
