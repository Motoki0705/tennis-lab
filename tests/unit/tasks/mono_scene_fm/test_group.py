"""Group scheduling, timing and clip-paired comparisons without a GPU."""

import json
import sys
from pathlib import Path
from subprocess import CalledProcessError, CompletedProcess, TimeoutExpired
from threading import Barrier
from unittest.mock import Mock

import numpy as np
import pytest

from src.tasks.mono_scene_fm.evaluation.compare import paired
from src.tasks.mono_scene_fm.evaluation.metrics import motion_error
from src.tasks.mono_scene_fm.scripts import group
from src.tasks.mono_scene_fm.training import benchmark


@pytest.mark.parametrize("parallel", [1, 3])
def test_failure_keeps_later_experiments_and_returns_nonzero(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    parallel: int,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run = "20261222T015100Z-00ff"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "group",
            "train-group",
            "match001-v1",
            str(parallel),
            "e003a",
            "e003b",
            f"e003c@{run}",
        ],
    )
    monkeypatch.setenv("TENNIS_MEIJI_IA_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setenv("TENNIS_MEIJI_IA_DRIVE_OUTPUTS", "gdrive:test")
    commands = []
    copied = []
    query = Mock(return_value="Default\n")
    monkeypatch.setattr(group.subprocess, "check_output", query)

    def simulate(command, check):
        if command[0] == "rclone":
            copied.append(command[-1])
            if parallel == 3 and command[-1] == "gdrive:test/group.json":
                raise CalledProcessError(1, command)
            return CompletedProcess(command, 0)
        assert query.call_count == int(parallel > 1)
        commands.append(command)
        return CompletedProcess(command, 7 if "e003b" in command else 0)

    monkeypatch.setattr(group.subprocess, "run", simulate)
    with pytest.raises(SystemExit) as stop:
        group.main()
    assert stop.value.code == 1
    report = json.loads((tmp_path / "group.json").read_text())
    assert report["failed"] and [j["returncode"] for j in report["runs"]] == [0, 7, 0]
    assert report == json.loads((tmp_path / "summary.json").read_text())
    assert report["runs"][1]["experiment"] == "e003b"
    assert any(command[-2:] == ["e003c", run] for command in commands)
    assert len(commands) == 3
    assert set(copied) == {
        "gdrive:test/summary.json",
        "gdrive:test/group.json",
        "gdrive:test/e003a",
        "gdrive:test/e003c",
    }
    if parallel == 1:
        assert commands[-1][-2:] == ["e003c", run]
    else:
        assert "--query-gpu=compute_mode" in query.call_args.args[0]
        assert "Failed to publish group.json" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("stage", "result", "reason"),
    [
        ("train-group", "Exclusive_Process", "Exclusive_Process"),
        ("time-group", "Exclusive_Process", "Exclusive_Process"),
        ("evaluate-group", CalledProcessError(1, "nvidia-smi"), "compute_mode"),
        ("train-group", TimeoutExpired("nvidia-smi", 8), "compute_mode"),
        ("train-group", FileNotFoundError("nvidia-smi"), "compute_mode"),
        ("train-group", "", "compute_mode"),
        ("train-group", "Default\nDefault", "compute_mode"),
    ],
)
def test_parallel_refuses_unconfirmed_sharing_before_launch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    stage: str,
    result: str | Exception,
    reason: str,
) -> None:
    name = "e003c@20261222T015100Z-00ff" if stage == "evaluate-group" else "e003c"
    monkeypatch.setattr(sys, "argv", ["group", stage, "match001-v1", "2", name])
    monkeypatch.setenv("TENNIS_MEIJI_IA_OUTPUT_DIR", str(tmp_path))
    query = Mock(side_effect=[result])
    launch = Mock()
    monkeypatch.setattr(group.subprocess, "check_output", query)
    monkeypatch.setattr(group.subprocess, "run", launch)
    monkeypatch.setattr(benchmark, "benchmark", launch)
    with pytest.raises(SystemExit) as stop:
        group.main()
    assert stop.value.code == 2
    assert reason in capsys.readouterr().err
    query.assert_called_once()
    launch.assert_not_called()


def test_parallel_runs_are_bounded_and_isolated() -> None:
    jobs = group.parse_jobs(["e003a", "e003c", "e003f", "e003e"], "train-group")
    barrier = Barrier(2, timeout=4)

    def execute(job):
        barrier.wait()
        if job.name == "e003c":
            raise RuntimeError("worker died")
        return 0

    reports = group.supervise(jobs, 2, execute)
    assert [r["returncode"] for r in reports] == [0, 1, 0, 0]
    assert "worker died" in reports[1]["error"]
    with pytest.raises(ValueError):
        group.parse_jobs(["e003a", "e003a"], "train-group")
    with pytest.raises(ValueError):
        group.parse_jobs(["e003a"], "evaluate-group")
    with pytest.raises(ValueError):
        group.parse_jobs(["missing"], "train-group")


def test_throughput_counts_overlap_once() -> None:
    rows = [
        dict(
            start=0,
            end=10,
            updates=40,
            excluded_updates=4,
            predicted_update_seconds=0.2,
        ),
        dict(
            start=1,
            end=12,
            updates=40,
            excluded_updates=4,
            predicted_update_seconds=0.25,
        ),
    ]
    result = benchmark.throughput(rows)
    assert result["updates_per_second"] == 6
    assert result["predicted_train_updates_per_second"] == 9
    assert result["seconds_per_update"] == pytest.approx(1 / 3)


def test_paired_interval_resamples_the_same_clip_on_both_sides() -> None:
    a = {f"c{i}": {"m": i * 10.0} for i in range(11)}
    b = {f"c{i}": {"m": i * 10.0 + 3} for i in reversed(range(11))}
    report = paired(a, b)["m"]
    assert report["mean"] == -3 and report["ci95"] == [-3, -3]
    assert len(report["clips"]) == 11
    with pytest.raises(ValueError, match="11 clips"):
        paired(a, {k: v for k, v in b.items() if k != "c8"})


def test_motion_residual_removes_per_object_offsets_and_invalid_frames() -> None:
    x = np.zeros((3, 2, 3))
    x[:, :, 0] = [[8, 12], [12, 12], [200, 12]]
    mask = np.array([[1, 1], [1, 1], [0, 1]], bool)
    assert motion_error(x, np.zeros_like(x), mask) == pytest.approx(0.8)
    assert motion_error(x[:, 0], np.zeros_like(x[:, 0]), mask[:, 0]) == 2.0
