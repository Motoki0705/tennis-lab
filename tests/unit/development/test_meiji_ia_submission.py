"""Check the GPU allocation and supervisor with no Git, LSF or GPU commands."""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import os
import shlex
import signal
from pathlib import Path
from unittest.mock import Mock, call

import pytest

REMOTE = Path(__file__).resolve().parents[3] / ".agents/skills/tennis-meiji-ia/scripts/remote"
RUN = "20261222T120000Z-123a"


@pytest.mark.parametrize(("options", "mode"), [
    ([], "exclusive_process"), (["--gpu-mode", "shared"], "shared"),
])
def test_gpu_mode_keeps_the_job_exclusive_and_the_other_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, options: list[str], mode: str,
) -> None:
    monkeypatch.syspath_prepend(str(REMOTE))
    submission = importlib.import_module("submission")
    parser = argparse.ArgumentParser()
    submission.add_arguments(parser)
    args = parser.parse_args([
        "--session", "test", "--commit", "a" * 40, "--mem", "192G", "--wall-minutes", "600", *options, "--", "true",
    ])
    submission.finish_arguments(parser, args)
    args.run_id = args.fetch = None
    run = tmp_path / "runs" / RUN
    (run / "checkout").mkdir(parents=True)
    monkeypatch.setattr(submission, "create_run", lambda *_: run)
    monkeypatch.setattr(submission, "require_compatible", lambda *_: "b" * 64)
    monkeypatch.setattr(submission, "branch_at", lambda *_: None)
    monkeypatch.setattr(submission, "require_space", Mock())
    monkeypatch.setattr(submission, "git", Mock())
    monkeypatch.setattr(submission, "publish", lambda _root, record, status: submission.write_json(
        record / "status.json", status))
    queue_job = Mock(return_value="123")
    monkeypatch.setattr(submission, "queue_job", queue_job)

    assert submission.submit(tmp_path, args)["lsf_job_id"] == "123"
    record = run / "record"
    queue_job.assert_called_once_with(
        "-q", "gpu", "-gpu", f"num=1:mode={mode}:j_exclusive=yes", "-n", "1",
        "-R", "span[hosts=1] rusage[mem=196608]", "-J", "tl-" + RUN,
        "-o", str(record / "lsf.%J.out"), "-e", str(record / "lsf.%J.err"),
        "-Ep", submission.finish_command(run), "-W", "600",
        shlex.join(["bash", str(run / "control/launch.sh"), "lsf_job.py", str(tmp_path), RUN]),
    )
    assert json.loads((record / "status.json").read_text())["resources"]["gpu_mode"] == mode


def test_a_job_can_give_back_its_reservation_once_its_memory_is_in_use(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """The form is that of ``man bsub`` on the server: amounts, then the minutes of all but the last one."""
    monkeypatch.syspath_prepend(str(REMOTE))
    submission = importlib.import_module("submission")

    def parse(*options: str) -> argparse.Namespace:
        parser = argparse.ArgumentParser()
        submission.add_arguments(parser)
        args = parser.parse_args(["--session", "test", "--wall-minutes", "120", *options, "--", "true"])
        submission.finish_arguments(parser, args)
        return args

    args = parse("--mem", "256G", "--mem-later", "40G@90m")
    assert submission.reservation(args.mem, args.mem_later) == "mem=(262144 40960):duration=(90):decay=(0)"
    assert args.mem_later == json.loads(json.dumps(args.mem_later))  # it travels as JSON
    assert parse("--mem-later", "1G@1h").mem_later == {"mb": 1024, "after_minutes": 60}
    assert submission.reservation(parse("--mem", "2G").mem, None) == "mem=2048"
    for wrong in ("40G", "40G@", "40@90m", "256G@90m", "40G@2h", "40G@90m "):
        with pytest.raises(SystemExit):
            parse("--mem", "256G", "--mem-later", wrong)
    assert "MEM@TIME" in capsys.readouterr().err


def test_multiple_workers_are_not_foreign_but_other_users_still_are(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(REMOTE))
    probes = importlib.import_module("probes")
    runtime = importlib.import_module("lsf_job")
    monkeypatch.setattr(probes, "process_owner", lambda pid: os.getuid() + (pid == 44))
    job = runtime.Job(tmp_path, RUN)
    job.record.mkdir(parents=True)
    job.status = {
        "state": "preflight", "warnings": [], "gpu": {"peak_memory_mib": 0, "foreign_process_detections": 0},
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
    assert (rows[-2]["compute_pids"], rows[-2]["foreign_pids"]) == ("11 22 33", "")
    assert rows[-1]["foreign_pids"] == "44"


def test_interruption_signals_only_the_private_workload_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(REMOTE))
    runtime = importlib.import_module("lsf_job")
    job = runtime.Job(tmp_path, RUN)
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
    assert killpg.call_args_list == [call(123, signal.SIGTERM), call(123, signal.SIGKILL)]
