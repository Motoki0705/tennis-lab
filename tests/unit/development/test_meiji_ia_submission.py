"""Check the GPU allocation and supervisor with no Git, LSF or GPU commands."""

import csv
import importlib
import json
import os
import shlex
import signal
import subprocess
from pathlib import Path
from unittest.mock import Mock, call

import pytest

REMOTE = (
    Path(__file__).resolve().parents[3]
    / ".agents/skills/tennis-meiji-ia/scripts/remote"
)


@pytest.mark.parametrize(
    ("options", "mode"),
    [([], "exclusive_process"), (["--gpu-mode", "shared"], "shared")],
)
def test_gpu_mode_preserves_job_exclusivity_and_all_other_bsub_args(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    options: list[str],
    mode: str,
) -> None:
    monkeypatch.syspath_prepend(str(REMOTE))
    submission = importlib.import_module("submission")
    args = submission._parser().parse_args(
        [
            "submit",
            "--session",
            "test",
            "--commit",
            "a" * 40,
            "--cpus",
            "1",
            "--mem",
            "192G",
            "--wall-minutes",
            "600",
            *options,
            "--",
            "true",
        ]
    )
    args.command = args.command[1:]
    run = tmp_path / "runs/20261222T120000Z-123a"
    (run / "checkout").mkdir(parents=True)
    monkeypatch.setattr(submission, "create_run", lambda _: run)
    monkeypatch.setattr(submission, "require_compatible", lambda *_: "b" * 64)
    monkeypatch.setattr(submission, "branch_at", lambda *_: None)
    monkeypatch.setattr(submission, "git", Mock())
    monkeypatch.setattr(submission, "seed_drive", Mock())
    bsub = Mock(
        return_value=subprocess.CompletedProcess([], 0, "Job <123> is submitted")
    )
    monkeypatch.setattr(submission, "run_text", bsub)
    submission.submit(tmp_path, args)

    record = run / "record"
    bsub.assert_called_once()
    assert bsub.call_args.args[0] == [
        "bsub",
        "-q",
        "gpu",
        "-gpu",
        f"num=1:mode={mode}:j_exclusive=yes",
        "-n",
        "1",
        "-R",
        "span[hosts=1] rusage[mem=196608]",
        "-J",
        "tl-" + run.name,
        "-o",
        str(record / "lsf.%J.out"),
        "-e",
        str(record / "lsf.%J.err"),
        "-W",
        "600",
        shlex.join(["bash", str(run / "control/lsf_job.sh"), str(tmp_path), run.name]),
    ]
    assert (
        json.loads((record / "status.json").read_text())["resources"]["gpu_mode"]
        == mode
    )


def test_multiple_workers_are_not_foreign_but_other_users_still_are(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(REMOTE))
    probes = importlib.import_module("probes")
    runtime = importlib.import_module("lsf_job")
    monkeypatch.setattr(probes, "process_owner", lambda pid: os.getuid() + (pid == 44))
    job = runtime.Job(tmp_path, "20261222T120000Z-123a")
    job.record.mkdir(parents=True)
    job.status = {
        "state": "preflight",
        "warnings": [],
        "gpu": {"peak_memory_mib": 0, "foreign_process_detections": 0},
    }

    gpu = "A100, 100, 0, 42"
    own = probes.gpu_sample(Mock(side_effect=[gpu, "11\n22\n33"]))
    other = probes.gpu_sample(Mock(side_effect=[gpu, "11\n22\n33\n44"]))
    monkeypatch.setattr(job, "_pause", Mock())
    monkeypatch.setattr(job, "_query_gpu", Mock(return_value=own))
    job._gpu_preflight(None, "command")
    assert job.status["gpu"]["preflight"]["blocked_by"] == []
    job.status["state"] = "running"
    job._record_gpu(own)
    assert not job.status["warnings"]
    job._record_gpu(other)
    assert job.status["gpu"]["foreign_process_detections"] == 1
    with (job.record / "gpu.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert rows[-2]["compute_pids"] == "11 22 33"
    assert rows[-2]["foreign_pids"] == ""
    assert rows[-1]["foreign_pids"] == "44"


def test_interruption_signals_only_the_private_workload_group(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(REMOTE))
    runtime = importlib.import_module("lsf_job")
    job = runtime.Job(tmp_path, "20261222T120000Z-123a")
    job.record.mkdir(parents=True)
    process = Mock(pid=123)
    process.communicate.side_effect = runtime.JobCancelled()
    spawn = Mock(return_value=process)
    killpg = Mock()
    monkeypatch.setattr(runtime.subprocess, "Popen", spawn)
    monkeypatch.setattr(runtime.os, "killpg", killpg)
    with pytest.raises(runtime.JobCancelled):
        job._command(["bash", "command.sh"])
    assert spawn.call_args.kwargs["start_new_session"] is True
    assert killpg.call_args_list == [
        call(123, signal.SIGTERM),
        call(123, signal.SIGKILL),
    ]
