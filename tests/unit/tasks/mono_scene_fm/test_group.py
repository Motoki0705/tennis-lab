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
            "--feature-placement",
            "host" if parallel == 1 else "gpu",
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

    prepared = Mock()
    prepared.verified.specs = [Mock(version="v1")]
    prepared.summary.return_value = {"shared_train_bytes": 128}
    prepare = Mock(
        return_value=(Mock(), dict.fromkeys(["e003a", "e003b", "e003c"], prepared))
    )
    monkeypatch.setattr(group, "prepare_group", prepare)

    def launch(target, command, data):
        assert query.call_count == int(parallel > 1)
        assert data is prepared
        commands.append(command)
        return 7 if "e003b" in command else 0

    def publish(command, check):
        assert command[0] == "rclone"
        copied.append(command[-1])
        if parallel == 3 and command[-1] == "gdrive:test/group.json":
            raise CalledProcessError(1, command)
        return CompletedProcess(command, 0)

    monkeypatch.setattr(group, "spawn_and_join", launch)
    monkeypatch.setattr(group.subprocess, "run", publish)
    with pytest.raises(SystemExit) as stop:
        group.main()
    assert stop.value.code == 1
    report = json.loads((tmp_path / "group.json").read_text())
    placement = "host" if parallel == 1 else "gpu"
    prepare.assert_called_once_with(
        ["e003a", "e003b", "e003c"], "match001-v1", placement, timing=False
    )
    assert report["feature_placement"] == placement
    assert report["feature_data"] == {"v1": {"shared_train_bytes": 128}}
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
    placement = [] if stage == "evaluate-group" else ["--feature-placement", "gpu"]
    count = "1" if stage == "time-group" else "2"
    monkeypatch.setattr(
        sys, "argv", ["group", stage, "match001-v1", count, *placement, name]
    )
    monkeypatch.setenv("TENNIS_MEIJI_IA_OUTPUT_DIR", str(tmp_path))
    query = Mock(side_effect=[result])
    launch = Mock()
    monkeypatch.setattr(group.subprocess, "check_output", query)
    monkeypatch.setattr(group.subprocess, "run", launch)
    monkeypatch.setattr(benchmark, "benchmark", launch)
    monkeypatch.setattr(group, "prepare_group", launch)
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


@pytest.mark.parametrize(
    ("where", "timing"),
    [("gpu", True), ("gpu", False), ("host", True), ("host", False)],
)
def test_prepare_once_across_runs_or_counts(
    monkeypatch: pytest.MonkeyPatch, where: str, timing: bool
) -> None:
    from src.tasks.mono_scene_fm.scripts import flow
    from src.tasks.mono_scene_fm.training import placement

    source = Mock()
    verified = Mock(train=list(range(2 if timing and where == "host" else 176)))
    verify = Mock(return_value=verified)
    allocate = Mock(return_value=Mock(nbytes=1234))
    device = Mock(return_value="device")
    monkeypatch.setattr(placement, "VideoInputs", Mock(return_value=source))
    monkeypatch.setattr(placement, "verify_dataset", verify)
    monkeypatch.setattr(placement, "resident_storage", allocate)
    monkeypatch.setattr(flow, "gpu_device", device)
    monkeypatch.setattr(
        placement.torch.cuda, "mem_get_info", Mock(return_value=(4567, 8901))
    )
    _, data = placement.prepare_group(
        ["e003a", "e003d"], "match001-v1", where, timing=timing
    )
    assert data["e003a"] is data["e003d"]
    verify.assert_called_once()
    assert verify.call_args.kwargs["smoke"] == (timing and where == "host")
    info = data["e003a"].summary()
    assert info["feature_placement"] == where
    if where == "gpu":
        allocate.assert_called_once_with(verified, "device", 4567)
        assert info["shared_train_bytes"] == 1234
    else:
        device.assert_not_called()
        allocate.assert_not_called()
        assert info["shared_train_bytes"] == 0


def test_failed_timing_does_not_suppress_later_trials_or_claim_speedup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LSB_JOBID", "1")
    monkeypatch.setattr(benchmark.subprocess, "check_output", Mock(return_value="abc"))
    starts = []

    def simulated_worker(
        target, index, name, directory, arrived, start, source, prepared
    ):
        starts.append((directory.name, index))
        if directory.name == "workers-2" and index == 0:
            return 7
        arrived.release()
        assert start.acquire(timeout=3)
        (directory / f"{index}.json").write_text(
            json.dumps(
                dict(
                    updates=40,
                    excluded_updates=4,
                    start=1,
                    end=10,
                    predicted_update_seconds=0.3,
                    config=dict(updates=30000),
                )
            )
        )
        return 0

    monkeypatch.setattr(benchmark, "spawn_and_join", simulated_worker)
    prepared = Mock()
    prepared.summary.return_value = dict(
        feature_placement="gpu", shared_train_bytes=456
    )
    with pytest.raises(SystemExit) as failure:
        benchmark.benchmark("e003c", "match001-v1", tmp_path, 3, Mock(), prepared)
    assert failure.value.code == 1 and len(starts) == 6
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["failed"] and summary["feature_placement"] == "gpu"
    _, failed, last = summary["results"]
    assert failed["returncodes"] == [7, 0] and "speedup" not in failed
    assert last["speedup"] == pytest.approx(3)


def test_gpu_capacity_failure_is_recorded_without_launch_or_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TENNIS_MEIJI_IA_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "group",
            "train-group",
            "match001-v1",
            "1",
            "--feature-placement",
            "gpu",
            "e003c",
        ],
    )
    monkeypatch.setattr(group.subprocess, "check_output", Mock(return_value="Default"))
    prepare = Mock(side_effect=MemoryError("require 101 bytes, 100 bytes free"))
    launch = Mock()
    monkeypatch.setattr(group, "prepare_group", prepare)
    monkeypatch.setattr(group, "spawn_and_join", launch)
    with pytest.raises(SystemExit, match="101 bytes, 100 bytes free"):
        group.main()
    launch.assert_not_called()
    prepare.assert_called_once()
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["failed"] and summary["feature_placement"] == "gpu"
    assert summary["error"] == "require 101 bytes, 100 bytes free"


def test_mixed_group_shares_pose_and_skips_visual_files_for_m(monkeypatch):
    import torch

    from src.tasks.mono_scene_fm.scripts import flow
    from src.tasks.mono_scene_fm.training import placement
    from src.tasks.mono_scene_fm.training.data import VerifiedDataset

    def verify(source, roots, teacher, *, specs, skeleton, smoke):
        assert not smoke and len(roots) == len(specs)
        return VerifiedDataset(
            [], [], {}, specs, torch.arange(42.0) if skeleton else None
        )

    grids = Mock(return_value=torch.zeros(4, dtype=torch.bfloat16))
    monkeypatch.setattr(placement, "verify_dataset", verify)
    monkeypatch.setattr(placement, "VideoInputs", Mock())
    monkeypatch.setattr(placement, "resident_storage", grids)
    monkeypatch.setattr(placement, "feature_directory", Mock(return_value=Path("q4")))
    monkeypatch.setattr(flow, "gpu_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (4096, 8192))
    _, items = placement.prepare_group(
        ["e009m-fm", "e009i", "e009k", "e003c"], "teacher", "gpu", timing=False
    )
    m = items["e009m-fm"]
    assert m.storage is None and m.verified.specs == ()
    assert m.verified.poses is items["e009i"].verified.poses
    assert m.summary()["shared_pose_bytes"] == 168
    assert items["e009i"] is items["e009k"]
    assert items["e003c"].verified.poses is None
    assert items["e003c"].storage is items["e009i"].storage
    grids.assert_called_once()


def test_compare_skeleton_only_omits_only_inapplicable_controls(tmp_path):
    from src.tasks.mono_scene_fm.evaluation.compare import compare
    from src.tasks.mono_scene_fm.evaluation.metrics import DEVELOPMENT

    scores = {str(i): dict.fromkeys(DEVELOPMENT, 1.0) for i in range(11)}
    examples = [
        dict(clip=str(i), camera=str(j), frames=3) for i in range(11) for j in range(4)
    ]
    data = dict(examples=examples, overall=dict(clips=scores))
    for name, visual in (("e009m-fm", False), ("e009i", True)):
        directory = tmp_path / name
        directory.mkdir()
        summary = dict(
            experiment=name,
            result=dict(development_only=True),
            body_sha256={},
            source_run="x",
            source_sha256="y",
            dataset=dict(inputs_sha256="a", teacher_sha256="b", skeleton_sha256="c"),
            config=dict(skeleton=True, visual=visual),
        )
        split = dict(examples=examples, real=data["overall"], constant=data["overall"])
        if visual:
            split["wrong"] = data["overall"]
        diag = dict(
            pairs={"val": name},
            wrong_video=data if visual else None,
            s0=dict(train=split, val=split),
        )
        for key, obj in dict(
            summary=summary, diagnostics=diag, seed0=data, constant=data
        ).items():
            (directory / f"{key}.json").write_text(json.dumps(obj))
    out = compare([tmp_path / "e009m-fm", tmp_path / "e009i"])
    assert set(out["comparisons"]["e009i minus e009m-fm"]) == {
        "seed0",
        "s0_train_real",
        "s0_val_real",
    }
    assert "seed0 minus wrong" in out["controls"]["e009i"]
    assert "seed0 minus wrong" not in out["controls"]["e009m-fm"]
