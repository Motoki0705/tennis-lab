"""Group scheduling, timing and clip-paired comparisons without a GPU."""

import json
import os
import subprocess
import sys
from pathlib import Path
from subprocess import CalledProcessError, CompletedProcess, TimeoutExpired
from threading import Barrier
from typing import Any
from unittest.mock import ANY, Mock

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
    monkeypatch.setenv("TENNIS_MEIJI_IA_DRIVE_OUTPUTS", "no-such-remote:test")
    commands = []
    copied = []
    query = Mock(return_value="Default\n")
    monkeypatch.setattr(group.subprocess, "check_output", query)

    prepared = Mock(web=None, meiji=None)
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
        if parallel == 3 and command[-1] == "no-such-remote:test/group.json":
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
        ["e003a", "e003b", "e003c"],
        "match001-v1",
        placement,
        timing=False,
        parallel=parallel,
        resources=ANY,
    )
    assert report["feature_placement"] == placement
    assert report["feature_data"] == {"v1": {"shared_train_bytes": 128}}
    assert report["failed"] and [j["returncode"] for j in report["runs"]] == [0, 7, 0]
    assert report == json.loads((tmp_path / "summary.json").read_text())
    assert report["runs"][1]["experiment"] == "e003b"
    assert any(command[-2:] == ["e003c", run] for command in commands)
    assert len(commands) == 3
    assert set(copied) == {
        "no-such-remote:test/summary.json",
        "no-such-remote:test/group.json",
        "no-such-remote:test/e003a",
        "no-such-remote:test/e003c",
    }
    if parallel == 1:
        assert commands[-1][-2:] == ["e003c", run]
    else:
        assert "--query-gpu=compute_mode" in query.call_args.args[0]
        assert "Failed to publish group.json" in capsys.readouterr().err


ALL_MATCHES = "e034-allmatch-video"
RUN = "20261228T015100Z-00ff"


@pytest.fixture
def allmatch_host(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    """``group`` on all matches. Its processes only note their arguments."""
    monkeypatch.setenv("TENNIS_MEIJI_IA_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setenv("TENNIS_MEIJI_IA_DRIVE_OUTPUTS", "no-such-remote:test")
    prepared = Mock(web=None, meiji=None)
    prepared.verified.specs = [Mock(version="v1")]
    prepared.summary.return_value = {}
    calls: list[Any] = []

    def note(kind: str, result: Any) -> Any:
        def called(*args: Any, **_: Any) -> Any:
            calls.append((kind, *args))
            return result

        return called

    for name, value in dict(
        require_shared_gpu=note("shared", None),
        prepare_group=note("prepare", (None, {ALL_MATCHES: prepared})),
        check_first=note("check", dict(passed=True)),
        spawn_and_join=note("spawn", 0),
    ).items():
        monkeypatch.setattr(group, name, value)
    monkeypatch.setattr(group.subprocess, "run", note("run", CompletedProcess([], 0)))

    def start(arguments: str) -> list[Any]:
        calls.clear()
        monkeypatch.setattr(sys, "argv", ["group", *arguments.split()])
        group.main()
        return list(calls)

    return start


def test_only_a_new_run_on_all_matches_is_checked_first(
    allmatch_host: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    train = "train-group allmatch-v1 1 --feature-placement pinned"
    calls = allmatch_host(f"{train} {ALL_MATCHES}")
    assert [c[0] for c in calls] == ["shared", "prepare", "check", "spawn"]
    # The run reads the features that the check has read.
    assert calls[2][1:3] == (ALL_MATCHES, tmp_path) and calls[2][3] is calls[3][3]
    calls = allmatch_host(f"{train} {ALL_MATCHES}@{RUN}")
    assert [c[0] for c in calls] == ["shared", "prepare", "spawn"]
    assert calls[-1][2] == ["train", "configured", "allmatch-v1", ALL_MATCHES, RUN]

    # The limit holds for the process that reads: here this one, then the evaluation.
    prepare = Mock(side_effect=group.prepare_group)
    with monkeypatch.context() as patch:
        patch.setattr(group, "prepare_group", prepare)
        allmatch_host(f"{train} {ALL_MATCHES}")
        assert "read_limit" not in prepare.call_args.kwargs
        allmatch_host(f"{train} --read-limit 250 {ALL_MATCHES}")
        assert prepare.call_args.kwargs["read_limit"] == 250
    limited = f"evaluate-group allmatch-v1 1 --read-limit 250 {ALL_MATCHES}@{RUN}"
    ((_, command),) = allmatch_host(limited)
    assert command[-1] == "--read-limit=250"

    calls = allmatch_host(f"evaluate-group allmatch-v1 1 {ALL_MATCHES}@{RUN}")
    assert [c[0] for c in calls] == ["run"]
    # The tables follow on the CPU, and need no second run.
    assert not (tmp_path / "paired.json").exists()


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (f"evaluate-group allmatch-v1 1 {ALL_MATCHES}@{RUN} e033-b@{RUN}", "itself"),
        (
            f"train-group allmatch-v1 2 --feature-placement pinned {ALL_MATCHES}",
            "itself",
        ),
        (
            f"time-group allmatch-v1 1 --feature-placement pinned {ALL_MATCHES}",
            "before it starts",
        ),
        (
            "train-group match001-v1 1 --feature-placement pinned --read-limit 9 e033-b",
            "all matches",
        ),
        (
            f"evaluate-group allmatch-v1 1 --read-limit 0 {ALL_MATCHES}@{RUN}",
            "above 0",
        ),
    ],
)
def test_the_run_on_all_matches_has_its_job_for_itself(
    arguments: str, message: str, allmatch_host: Any, capsys: Any
) -> None:
    with pytest.raises(SystemExit):
        allmatch_host(arguments)
    assert message in capsys.readouterr().err


def test_web_val_reaches_every_evaluation_and_is_compared(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from src.tasks.mono_scene_fm.evaluation import compare

    run = "20261224T015100Z-00ff"
    names = ["e013-vjepa-fm", "e026-vjepa-web"]
    flags = ["--web-val", "--meiji-val"]
    argv = ["group", "evaluate-group", "match001-v1", "1", *flags]
    monkeypatch.setattr(sys, "argv", [*argv, *(f"{n}@{run}" for n in names)])
    monkeypatch.setenv("TENNIS_MEIJI_IA_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(compare, "compare", Mock(return_value={}))
    # Mean errors of two source videos. The baseline has no ball in the second.
    errors = {names[0]: ({"a": 9.0, "b": 5.0}, None), names[1]: ({"a": 7, "b": 6}, 3)}
    commands = []

    def launch(command, **_):
        commands.append(command)
        name = next(n for n in names if n in command)
        limbs, ball = errors[name]
        scores = {
            part: {
                **{g: dict(videos=limbs) for g in ("limbs", "near_limbs", "far_limbs")},
                "ball": dict(videos={"a": 4.0, "b": ball}),
            }
            for part in ("hidden", "visible")
        }
        doc = dict(
            web_manifest_sha256="w",
            features={},
            examples=[dict(clip="web_003", frames=750)],
            scores=scores,
        )
        (tmp_path / name).mkdir()
        (tmp_path / name / "web_val.json").write_text(json.dumps(doc))
        return CompletedProcess(command, 0)

    monkeypatch.setattr(group.subprocess, "run", launch)
    group.main()
    assert len(commands) == 2 and all(c[-2:] == flags for c in commands)
    report = json.loads((tmp_path / "web_paired.json").read_text())
    pair = report["comparisons"]["e013-vjepa-fm minus e026-vjepa-web"]["hidden"]
    assert pair["limbs"] == dict(videos={"a": 2.0, "b": -1.0}, mean_px=0.5)
    assert pair["ball"] == dict(videos={"a": 0.0, "b": None}, mean_px=None)

    for flag in flags:
        train = ["group", "train-group", "match001-v1", "1", flag, names[0]]
        monkeypatch.setattr(sys, "argv", train)
        with pytest.raises(SystemExit):
            group.main()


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


def test_a_group_reads_the_common_teacher_that_its_runs_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.tasks.mono_scene_fm.training import placement

    verify = Mock(return_value=Mock(train=[]))
    monkeypatch.setattr(placement, "VideoInputs", Mock())
    monkeypatch.setattr(placement, "verify_dataset", verify)

    def prepare(names: list[str], teacher: str) -> None:
        placement.prepare_group(names, teacher, "host", timing=False)

    prepare(["e033-b", "e033-ms-43"], "m001-common-new-v1")
    verify.assert_called_once()
    assert verify.call_args.kwargs["teacher_version"] == "m001-common-new-v1"
    for names, teacher in (
        (["e033-apair", "e033-b"], "m001-common-new-v1"),
        (["e029-vjepa-comb", "e033-b"], "m001-common-new-v1"),
        (["e033-b"], "match001-v1"),
    ):
        with pytest.raises(ValueError, match="One group"):
            prepare(names, teacher)
    verify.assert_called_once()


def test_failed_timing_does_not_suppress_later_trials_or_claim_speedup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LSB_JOBID", "1")
    monkeypatch.setattr(benchmark.subprocess, "check_output", Mock(return_value="abc"))
    starts = []

    def simulated_worker(
        target, index, name, directory, arrived, start, source, prepared, recovery
    ):
        starts.append((directory.name, index))
        assert not recovery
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


@pytest.mark.parametrize(
    ("name", "broken", "checked"),
    [
        ("e033-ms", None, True),
        ("e033-ms", "updates", True),
        ("e033-ms", "recovery", True),
        ("e005-vjepa-fm", None, False),
    ],
)
def test_pinned_timing_checks_recovery_and_memory_with_all_processes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, broken, checked: bool
) -> None:
    from src.tasks.mono_scene_fm.scripts import flow

    monkeypatch.setenv("LSB_JOBID", "1")
    monkeypatch.setattr(benchmark.subprocess, "check_output", Mock(return_value="abc"))
    monkeypatch.setattr(flow, "gpu_device", Mock(return_value="cuda:0"))
    memory = Mock(return_value=(30, 80))
    monkeypatch.setattr("torch.cuda.mem_get_info", memory)
    asked = []

    def simulated_worker(
        target, index, name, directory, arrived, start, source, prepared, recovery
    ):
        asked.append((directory.name, recovery))
        arrived.release()
        assert start.acquire(timeout=3)
        last = recovery and index == 1
        report: dict[str, Any] = dict(
            updates=180,
            excluded_updates=4,
            start=1,
            end=10,
            predicted_update_seconds=0.3,
            config=dict(updates=30000),
            **({"recovery": dict(updates=96)} if recovery else {}),
        )
        if last and broken == "updates":
            report["updates"] -= 1
        (directory / f"{index}.json").write_text(json.dumps(report))
        if last and broken == "recovery":
            (directory / f"{index}-error.txt").write_text("C: scheduler differs")
            return 1
        return 0

    monkeypatch.setattr(benchmark, "spawn_and_join", simulated_worker)
    prepared = Mock()
    prepared.summary.return_value = dict(feature_placement="pinned")
    arguments = name, "v1", tmp_path, 2, Mock(), prepared
    if broken:
        with pytest.raises(SystemExit):
            benchmark.benchmark(*arguments)
    else:
        benchmark.benchmark(*arguments)
    assert asked == [("workers-1", False)] + [("workers-2", checked)] * 2
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["failed"] == bool(broken)
    assert ("at the same time" in summary["recovery_check"]) == checked
    first, last = summary["results"]
    assert first["updates_per_process"] == [180] and len(last["workers"]) == 2
    if broken == "recovery":
        assert last["errors"] == {"1-error.txt": "C: scheduler differs"}
    else:
        extra = 96 if checked else 0
        expected = [180 + extra, 180 + extra - (broken == "updates")]
        assert last["updates_per_process"] == expected
    for result in summary["results"]:
        used = result["memory"]
        assert (used["gpu_total_bytes"], used["gpu_min_free_bytes"]) == (80, 30)
        assert used["ram_min_available_bytes"] > 0
        assert used["parent"]["peak_rss_bytes"] > 0
    memory.assert_called_with("cuda:0")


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

    def verify(
        source,
        roots,
        teacher,
        *,
        specs,
        skeleton,
        ball_2d,
        smoke,
        ball_version,
        teacher_version,
    ):
        assert ball_version is None and teacher_version is None
        assert not smoke and len(roots) == len(specs)
        return VerifiedDataset(
            [],
            [],
            {},
            specs,
            torch.arange(42.0) if skeleton else None,
            torch.ones(3, 4) if ball_2d else None,
        )

    grids = Mock(return_value=torch.zeros(4, dtype=torch.bfloat16))
    monkeypatch.setattr(placement, "verify_dataset", verify)
    monkeypatch.setattr(placement, "VideoInputs", Mock())
    monkeypatch.setattr(placement, "resident_storage", grids)
    monkeypatch.setattr(
        placement, "shared_feature_directory", Mock(return_value=Path("q4"))
    )
    monkeypatch.setattr(flow, "gpu_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (4096, 8192))
    _, items = placement.prepare_group(
        [
            "e009m-fm",
            "e009i",
            "e009k",
            "e003c",
            "e010d-fm",
            "e012a-fm",
            "e012b-fm",
            "e012b-diffusion",
            "e012c-fm",
        ],
        "teacher",
        "gpu",
        timing=False,
    )
    m = items["e009m-fm"]
    assert items["e010d-fm"] is m
    assert m.storage is None and m.verified.specs == ()
    assert m.verified.poses is items["e009i"].verified.poses
    assert m.summary()["shared_pose_bytes"] == 168
    assert items["e009i"] is items["e009k"]
    assert items["e003c"].verified.poses is None
    assert items["e003c"].storage is items["e009i"].storage
    a = items["e012a-fm"]
    c = items["e012c-fm"]
    assert a is items["e012b-fm"] is items["e012b-diffusion"]
    assert a.storage is items["e009k"].storage and c.storage is None
    assert a.verified.poses is c.verified.poses is m.verified.poses
    assert a.verified.balls is c.verified.balls
    assert c.summary()["shared_ball_bytes"] == 48
    assert m.verified.balls is items["e009k"].verified.balls is None
    grids.assert_called_once()


def test_pinned_only_charges_visual_runs_in_a_mixed_group(monkeypatch):
    from contextlib import ExitStack, nullcontext

    import torch

    from src.tasks.mono_scene_fm.scripts import flow
    from src.tasks.mono_scene_fm.training import placement
    from src.tasks.mono_scene_fm.training.data import VerifiedDataset

    pose = torch.arange(21.0)
    skeleton = VerifiedDataset([], [], {}, (), pose)
    visual = Mock(train=[1])
    visual.train_sizes.return_value = [123]
    directory = Mock(return_value=Path("q4"))
    allocate = Mock(return_value=nullcontext((Mock(elements=123), 0.1)))
    budget = Mock(return_value={"shared_bytes": 4096})
    verify = Mock(side_effect=[skeleton, visual])
    monkeypatch.setattr(placement, "shared_feature_directory", directory)
    monkeypatch.setattr(placement, "VideoInputs", Mock())
    monkeypatch.setattr(placement, "verify_dataset", verify)
    monkeypatch.setattr(placement, "share_train", allocate)
    monkeypatch.setattr(placement, "budget", budget)
    monkeypatch.setattr(flow, "gpu_device", lambda: torch.device("cpu"))
    with ExitStack() as resources:
        _, items = placement.prepare_group(
            ["e010d-fm", "e009k"],
            "teacher",
            "pinned",
            timing=False,
            resources=resources,
        )
        d = items["e010d-fm"]
        assert d.region is None and d.verified.poses is pose
        assert d.summary()["shared_train_bytes"] == 0
        assert d.summary()["feature_placement"] == "pinned"
        assert items["e009k"].summary()["shared_train_bytes"] == 246
    assert verify.call_args_list[0].args[1] == ()
    directory.assert_called_once_with("m001-qwen4-v1")
    budget.assert_called_once_with([123], 1)
    allocate.assert_called_once_with(visual, torch.device("cpu"))


def test_compare_skeleton_only_omits_only_inapplicable_controls(tmp_path, monkeypatch):
    from src.tasks.mono_scene_fm.configuration.experiments import experiments
    from src.tasks.mono_scene_fm.evaluation.compare import compare
    from src.tasks.mono_scene_fm.evaluation.metrics import DEVELOPMENT

    scores = {str(i): dict.fromkeys(DEVELOPMENT, 1.0) for i in range(11)}
    examples = [
        dict(clip=str(i), camera=str(j), frames=3) for i in range(11) for j in range(4)
    ]
    data = dict(examples=examples, overall=dict(clips=scores))
    configs = experiments()
    from src.tasks.mono_scene_fm.ball.store import AI_SHA, MANIFEST_SHA

    dp = "e020-vjepa-a1024"
    monkeypatch.setattr("src.tasks.mono_scene_fm.ball.store.DP_SHA", "d" * 64)
    reference = "e016-vjepa-fm-ai2d"
    runs = ["e009m-fm", "e009i", "e009k", "e010d-fm", "e013-vjepa-fm", dp, reference]
    for name in runs:
        visual = configs[name].visual
        directory = tmp_path / name
        directory.mkdir()
        dataset: dict[str, str | None] = dict(
            inputs_sha256="a", teacher_sha256="b", skeleton_sha256="c"
        )
        summary = dict(
            experiment=name,
            result=dict(development_only=True),
            body_sha256={},
            source_run="x",
            source_sha256="y",
            dataset=dataset,
            config=configs[name].model_dump(),
        )
        if name == dp:
            dataset.update(
                ball_version=configs[name].ball_version, ball_sha256="d" * 64
            )
        elif name == reference:
            dataset.update(ball_version=configs[name].ball_version, ball_sha256=AI_SHA)
        elif configs[name].ball_2d:
            dataset["ball_sha256"] = MANIFEST_SHA
        split = dict(examples=examples, real=data["overall"], constant=data["overall"])
        if visual:
            split["wrong"] = data["overall"]
        diag = dict(
            pairs={"val": "donor"} if visual else {},
            wrong_video=data if visual else None,
            s0=dict(train=split, val=split),
        )
        for key, obj in dict(
            summary=summary, diagnostics=diag, seed0=data, constant=data
        ).items():
            (directory / f"{key}.json").write_text(json.dumps(obj))
    out = compare([tmp_path / name for name in runs])
    assert set(out["comparisons"]["e009i minus e009m-fm"]) == {
        "seed0",
        "s0_train_real",
        "s0_val_real",
    }
    assert "seed0 minus wrong" in out["controls"]["e009i"]
    assert "seed0 minus wrong" not in out["controls"]["e009m-fm"]
    assert "seed0 minus wrong" not in out["controls"]["e010d-fm"]
    assert f"e013-vjepa-fm minus {dp}" in out["comparisons"]
    assert out["reference_only"] == [reference]
    assert f"e013-vjepa-fm minus {reference}" in out["comparisons"]
    dataset["ball_sha256"] = MANIFEST_SHA
    (tmp_path / reference / "summary.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="ball inputs"):
        compare([tmp_path / name for name in runs])
    for baseline in ("e009m-fm", "e009k"):
        assert out["comparisons"][f"{baseline} minus e010d-fm"].keys() == {
            "seed0",
            "s0_train_real",
            "s0_val_real",
        }


def test_gpu_placement_accepts_4b_and_charges_one_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    from src.tasks.mono_scene_fm.scripts import flow
    from src.tasks.mono_scene_fm.training import placement

    names = ["e004-4b-fm", "e004-4b-diffusion"]
    device = torch.device("cpu")
    monkeypatch.setattr(placement, "VideoInputs", Mock())
    monkeypatch.setattr(flow, "gpu_device", lambda: device)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (51 * 10**9, 80 * 10**9))
    verify = Mock(return_value=Mock(train=[1]))
    allocate = Mock(return_value=Mock(nbytes=48 * 10**9))
    monkeypatch.setattr(placement, "verify_dataset", verify)
    monkeypatch.setattr(placement, "resident_storage", allocate)
    _, result = placement.prepare_group(names, "test", "gpu", timing=True)
    assert result[names[0]] is result[names[1]]
    assert verify.call_args.kwargs["specs"][0].dim == 2560
    allocate.assert_called_once_with(verify.return_value, device, 51 * 10**9)


def test_pinned_capacity_checks_the_job_and_the_available_ram() -> None:
    from src.tasks.mono_scene_fm.training.pinned import check_capacity

    gb = 10**9
    # The match and the three-camera recordings, for three workers.
    plan = check_capacity(193 * gb, 3, 360 * gb)
    assert plan["ram_required_bytes"] == 221 * gb
    assert plan["shared_bytes"] == 193 * gb
    with pytest.raises(MemoryError, match=r"257000000000 .*\(256000000000 job"):
        check_capacity(229 * gb, 3, 360 * gb)
    with pytest.raises(MemoryError, match="220000000000 available"):
        check_capacity(193 * gb, 3, 220 * gb)


def test_the_job_asks_for_the_memory_that_pinned_features_may_use() -> None:
    from src.tasks.mono_scene_fm.training.pinned import JOB_BYTES

    script = "src/tasks/mono_scene_fm/scripts/meiji/submit_fm.sh"

    def plan(*args: str) -> str:
        command = ["bash", script, "plan", *args]
        done = subprocess.run(command, check=True, text=True, capture_output=True)
        return done.stdout

    name = "e031-vjepa-meiji-a"
    where = ("match001-v1", "1", "--feature-placement")
    for stage, minutes in (("train-group", 600), ("time-group", 45)):
        found = plan(stage, *where, "pinned", name)
        assert f"--mem 256G --wall-minutes {minutes} " in found
    assert JOB_BYTES <= 256 * 2**30
    assert "--mem 192G " in plan("train-group", *where, "host", name)


def test_shared_features_do_not_live_on_a_mount() -> None:
    from src.tasks.mono_scene_fm.training.pinned import anonymous_file

    with anonymous_file() as file:
        # A file of /dev/shm would count against the size of that mount.
        assert os.readlink(f"/proc/self/fd/{file.fileno()}").startswith("/memfd:")
        assert os.fstat(file.fileno()).st_dev != os.stat("/dev/shm").st_dev
        assert not os.get_inheritable(file.fileno())


def test_pinned_group_checks_all_versions_before_allocating(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from src.tasks.mono_scene_fm.scripts import flow
    from src.tasks.mono_scene_fm.training import pinned, placement

    names = ["e004-27b-fm", "e004-27b-diffusion", "e005-vjepa-fm"]
    monkeypatch.setattr(
        sys,
        "argv",
        ["group", "train-group", "v1", "3", "--feature-placement", "pinned", *names],
    )
    monkeypatch.setenv("TENNIS_MEIJI_IA_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(group.subprocess, "check_output", Mock(return_value="Default"))
    monkeypatch.setattr(flow, "gpu_device", Mock())
    monkeypatch.setattr(placement, "VideoInputs", Mock())
    datasets = [Mock(), Mock()]
    for data, gb in zip(datasets, [97, 126], strict=True):
        data.train_sizes.return_value = [gb * 10**9 // 2]
    verify = Mock(side_effect=datasets)
    monkeypatch.setattr(placement, "verify_dataset", verify)
    allocate, launch = Mock(), Mock()
    monkeypatch.setattr(placement, "share_train", allocate)
    monkeypatch.setattr(group, "spawn_and_join", launch)
    required = sum(pinned.mapped_bytes(gb * 10**9 // 2) for gb in (97, 126))
    with pytest.raises(SystemExit, match=f"{required} shared"):
        group.main()
    assert verify.call_count == 2
    allocate.assert_not_called()
    launch.assert_not_called()
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["failed"] and summary["feature_placement"] == "pinned"
    assert str(required + 28 * 10**9) in summary["error"]


def test_pinned_timing_accounts_for_overlapping_transfers() -> None:
    row = dict(
        start=0,
        end=10,
        updates=180,
        excluded_updates=4,
        predicted_update_seconds=0.1,
        feature_bytes=100_000_000_000,
        transfer_seconds=5.0,
        prefetch_wait_seconds=0.2,
    )
    result = benchmark.throughput(
        [row, dict(row, start=1, end=12, transfer_seconds=3.0)]
    )
    assert result["transfer_seconds"] == 8
    assert result["transfer_gb_per_s"] == 25
    assert result["effective_gb_per_s"] == pytest.approx(200 / 12)
    assert result["prefetch_wait_seconds"] == pytest.approx(0.4)


def test_pinned_registration_cleanup_and_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    from src.tasks.mono_scene_fm.training.pinned import register

    runtime = Mock()
    runtime.cudaHostRegister.side_effect = [0, 2]
    runtime.cudaHostUnregister.return_value = 0
    monkeypatch.setattr(torch.cuda, "cudart", lambda: runtime)
    sync = Mock()
    monkeypatch.setattr(torch.cuda, "synchronize", sync)
    data = torch.empty(64, dtype=torch.bfloat16)
    cpu = torch.device("cpu")
    with pytest.raises(KeyboardInterrupt), register(data, cpu):
        raise KeyboardInterrupt
    with (
        pytest.raises(MemoryError, match="cudaHostRegister.*error 2"),
        register(data, cpu),
    ):
        pytest.fail("registration failure must not fall back")
    sync.assert_called_once_with(cpu)
    runtime.cudaHostUnregister.assert_called_once_with(data.data_ptr())


def test_pinned_queues_next_transfer_before_compute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import nullcontext
    from types import SimpleNamespace

    import torch

    from src.tasks.mono_scene_fm.training.data import Example
    from src.tasks.mono_scene_fm.training.runner import updates

    samples = [
        Example({}, {}, {}, torch.full((i,), i, dtype=torch.bfloat16))
        for i in (1, 2, 3)
    ]
    log = []
    cpu_empty = torch.empty
    copy = torch.Tensor.copy_

    def transfer(dst, src, *, non_blocking):
        assert non_blocking
        log.append(("enqueue", src.numel()))
        return copy(dst, src)

    class Event:
        def __init__(self, *, enable_timing):
            assert enable_timing

        def record(self):
            pass

        def synchronize(self):
            log.append(("wait", 0))

        def elapsed_time(self, end):
            return 3.5

    def step(sample, *, overlap):
        assert overlap
        log.append(("compute", int(sample.features[0])))
        return dict(seconds=0.1)

    stream = Mock()
    monkeypatch.setattr(
        torch, "empty", lambda shape, dtype, device: cpu_empty(shape, dtype=dtype)
    )
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *args: None)
    monkeypatch.setattr(torch.Tensor, "copy_", transfer)
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kw: stream)
    monkeypatch.setattr(torch.cuda, "current_stream", Mock())
    monkeypatch.setattr(torch.cuda, "stream", lambda s: nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", Event)
    updater = Mock(rng=SimpleNamespace(device=torch.device("cuda:0")), step=step)
    rows = list(updates(updater, samples, [0, 2, 1], pinned=True))
    assert log == [
        ("enqueue", 1),
        ("wait", 0),
        ("enqueue", 3),
        ("compute", 1),
        ("wait", 0),
        ("enqueue", 2),
        ("compute", 3),
        ("wait", 0),
        ("compute", 2),
    ]
    assert [r["feature_bytes"] for r in rows] == [2, 6, 4]
    assert all(r["transfer_seconds"] == 0.0035 for r in rows)
