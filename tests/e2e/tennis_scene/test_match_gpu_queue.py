"""The match queue client and private worker through the real queue runtime."""

from __future__ import annotations

import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager, suppress
from hashlib import sha256
from pathlib import Path
from select import POLLIN, poll
from typing import Any
from urllib.request import urlopen
from uuid import uuid4

import pytest

from src.tasks.base.annotation.workers.processes import open_pidfd
from src.tennis_scene.match_pipeline import gpu_queue, gpu_worker
from src.tennis_scene.match_pipeline.deadline import STAGE_TIMEOUT
from src.tennis_scene.match_pipeline.gpu_queue import (
    GPU_WORKER_ARGS,
    QUEUE_SCRIPT,
    GPUStage,
    GPUStageTimeout,
    MatchGPUQueue,
)
from src.tennis_scene.match_pipeline.progress import StageFailure, StageResult
from src.utils.checksum import FileIntegrityError
from src.utils.paths import PROJECT_ROOT
from src.utils.training_queue import named_jobs, read_completion, state_values
from tests.support.d_capacity import PROBE_PATH
from tests.support.d_capacity import fake_d_drive as fake_d_drive
from tests.support.process_end import wait_until
from tests.support.time_limit import time_limit

FIXTURE_ARGS = ("-m", "tests.e2e.tennis_scene.test_match_gpu_queue")


def _probe_clips(workspace: Path, names: list[str], processes: int) -> StageResult:
    """Leave a file per clip. Three names fail, get killed and do not end."""
    call = uuid4().hex  # A process that is done early can take another call.
    (workspace / f"{os.getpid()}.started").touch()
    wait_until(
        lambda: len(list(workspace.glob("*.started"))) == processes, seconds=60
    )
    if "broken" in names:
        raise FileIntegrityError("changed input", details={"clip": "broken"})
    if "killed" in names:
        os.kill(os.getpid(), signal.SIGKILL)
    if "endless" in names:
        time.sleep(600)
    files = tuple(workspace / f"{name}.txt" for name in names)
    for path in files:
        path.write_text(f"{call} {os.environ.get('OPENBLAS_NUM_THREADS')}")
    return StageResult(files)


def _probe(stage: GPUStage, workspace: Path, payload: dict[str, Any]) -> StageResult:
    if "clips" in payload:
        names = [clip["inputs"]["record"]["clip_name"] for clip in payload["clips"]]
        return _probe_clips(workspace, names, payload["processes"])
    if payload.get("cuda"):
        import torch

        values = torch.tensor([2, 3], device="cuda")
        assert (values * 4).tolist() == [8, 12]
    if "ready" in payload:
        if "pid_file" in payload:
            Path(payload["pid_file"]).write_text(str(os.getpid()))
        Path(payload["ready"]).write_text("running\n")
        Path(payload["release"]).read_text()
    if (workspace / "inject-failure").is_file():
        raise RuntimeError("fixture GPU operation failed")
    artifact = workspace / f"{stage}.txt"
    artifact.write_text("complete")
    return StageResult((artifact,))


@pytest.fixture
def queue_root(tmp_path, monkeypatch, fake_d_drive):
    queue = tmp_path / "queue"
    monkeypatch.setenv("TRAINING_QUEUE_DIR", str(queue))
    monkeypatch.setenv("TRAINING_QUEUE_LOCK_FILE", str(tmp_path / "gpu.lock"))
    paths = (PROBE_PATH, str(PROJECT_ROOT), os.environ.get("PYTHONPATH", ""))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, paths)))
    monkeypatch.setattr(gpu_queue, "GPU_WORKER_ARGS", FIXTURE_ARGS)
    monkeypatch.setattr(gpu_queue, "POLL_SECONDS", 0.05)
    return queue


@contextmanager
def _serve_queue(queue: Path, name: str):
    ready = queue.parent / f"{name}-ready"
    os.mkfifo(ready)
    with (
        (queue.parent / f"{name}.log").open("w") as output,
        subprocess.Popen(
            ["bash", QUEUE_SCRIPT, "serve", "--idle-timeout", "60"],
            cwd=PROJECT_ROOT,
            env={**os.environ, "TRAINING_QUEUE_START_READY_FILE": str(ready)},
            stdout=output,
            stderr=subprocess.STDOUT,
        ) as worker,
    ):
        try:
            assert ready.read_text().strip() == str(worker.pid)
            yield worker
        finally:
            worker.terminate()
            worker.wait(timeout=120)


@pytest.fixture
def queue_service(queue_root):
    with ExitStack() as service:
        with time_limit(10):
            service.enter_context(_serve_queue(queue_root, "worker"))
        yield queue_root


def _completion(queue: Path, job: str) -> dict[str, Any]:
    record = read_completion(queue, job)
    assert record is not None
    return record


def _fifos(tmp_path: Path, name: str) -> dict[str, str]:
    endpoints = {key: str(tmp_path / f"{name}-{key}") for key in ("ready", "release")}
    for path in endpoints.values():
        os.mkfifo(path)
    return endpoints


def test_reconnect_to_the_same_fifo_job(
    tmp_path, monkeypatch, queue_service, capsys
):
    blocker = _fifos(tmp_path, "ahead")
    stage_gate = _fifos(tmp_path, "stage")
    prior = (
        subprocess.run(
            [
                "bash",
                QUEUE_SCRIPT,
                "add",
                f"printf 'running\\n' > {shlex.quote(blocker['ready'])}\n"
                f"read -r release < {shlex.quote(blocker['release'])}",
                "--name",
                "prior",
                "--resource",
                "all",
            ],
            cwd=PROJECT_ROOT,
            capture_output=True,
            check=True,
            text=True,
            timeout=120,
        )
        .stdout.strip()
        .removeprefix("queued: ")
    )
    client = MatchGPUQueue(tmp_path / "build", tmp_path / "dino.so", "")
    stage = GPUStage.COURT_SEEDS
    registered: list[str] = []

    def interrupt_in(location):
        def wait(_client, queue, name, job):
            assert name == stage and (queue / location / job).is_file()
            registered.append(job)
            raise KeyboardInterrupt

        return wait

    with time_limit(45):
        assert Path(blocker["ready"]).read_text() == "running\n"
        with monkeypatch.context() as patch:
            patch.setattr(MatchGPUQueue, "_wait", interrupt_in("jobs"))
            with pytest.raises(KeyboardInterrupt):
                client.run(stage, stage_gate)

        job = registered[0]
        launch = client.workspace / "gpu-queue" / stage / "launch.json"
        spoofed = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.tennis_scene.match_pipeline",
                "--gpu-stage-worker",
                str(launch),
                sha256(launch.read_bytes()).hexdigest(),
                "--compute",
            ],
            cwd=PROJECT_ROOT,
            env={
                **os.environ,
                "TENNIS_RUN_ID": job.removesuffix(".job"),
                "TENNIS_GPU_RESOURCE": "all",
            },
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert spoofed.returncode == 2
        assert "requires the shared training queue allocation" in spoofed.stderr
        Path(blocker["release"]).write_text("go\n")
        assert Path(stage_gate["ready"]).read_text() == "running\n"
        with monkeypatch.context() as patch:
            patch.setattr(MatchGPUQueue, "_wait", interrupt_in("running"))
            with pytest.raises(KeyboardInterrupt):
                client.run(stage, stage_gate)
        wait_for_job = MatchGPUQueue._wait

        def release_and_wait(*arguments):
            # Not earlier: a job that has already ended leaves nothing to report.
            Path(stage_gate["release"]).write_text("go\n")
            return wait_for_job(*arguments)

        with monkeypatch.context() as patch:
            patch.setattr(MatchGPUQueue, "_wait", release_and_wait)
            result = client.run(stage, stage_gate)
        assert registered == [job, job]
        assert result.details["queue_job"] == job
        assert result.files[0].read_text() == "complete"
        assert _completion(queue_service, prior)["state"] == "done"
        assert _completion(queue_service, job)["state"] == "done"

    assert "GPU job" in capsys.readouterr().out


def test_resume_gpu_stage_after_queue_and_workload_are_killed(
    tmp_path, monkeypatch, queue_root, capsys
):
    workspace = tmp_path / "build"
    workspace.mkdir()
    client = MatchGPUQueue(workspace, tmp_path / "dino.so", "")
    stage = GPUStage.COURT_SEEDS
    gate = _fifos(tmp_path, "crash")
    gate["pid_file"] = str(tmp_path / "compute-pid")
    job = ""

    def leave_client(_client, _queue, _stage, job_id):
        nonlocal job
        job = job_id
        raise KeyboardInterrupt

    # Shorter than in production, but longer than the publication of a record.
    monkeypatch.setattr(gpu_queue, "PUBLICATION_GRACE_SECONDS", 2)
    with time_limit(45), _serve_queue(queue_root, "first-worker") as worker:
        with monkeypatch.context() as patch:
            patch.setattr(MatchGPUQueue, "_wait", leave_client)
            with pytest.raises(KeyboardInterrupt):
                client.run(stage, gate)
        assert Path(gate["ready"]).read_text() == "running\n"
        stem = job.removesuffix(".job")
        owner = queue_root / "state" / f"{stem}.owner"
        owner_before = owner.read_bytes()
        owner_fields = dict(line.split(b"=", 1) for line in owner_before.splitlines())
        owner_pid = int(owner_fields[b"pid"])
        pgid = int(state_values(queue_root, job)["pgid"])
        try:
            worker.kill()
            worker.wait(timeout=120)
            os.kill(owner_pid, signal.SIGKILL)
            with _serve_queue(queue_root, "restarted-worker"):
                with pytest.raises(StageFailure, match="workload has not been proven stopped"):
                    client.run(stage, gate)
                assert named_jobs(queue_root, f"match-gpu-{stage}") == {job}

                # Leave the old queue files in place, as after a host reset.
                compute_pid = int(Path(gate["pid_file"]).read_text())
                with ExitStack() as descriptors:
                    exited = poll()
                    for pid in (pgid, compute_pid):
                        fd = open_pidfd(pid)
                        descriptors.callback(os.close, fd)
                        exited.register(fd, POLLIN)
                    os.killpg(pgid, signal.SIGKILL)
                    remaining = 2
                    while remaining:
                        assert (events := exited.poll(5000)), "workload survived SIGKILL"
                        for fd, _flags in events:
                            exited.unregister(fd)
                        remaining -= len(events)
                # The test host can retain zombies from the killed process group.
                assert read_completion(queue_root, job) is None
                assert (queue_root / "running" / job).is_file()
                Path(gate["ready"]).unlink()
                Path(gate["ready"]).touch()
                Path(gate["release"]).unlink()
                Path(gate["release"]).touch()
                result = client.run(stage, gate)
                new_job = result.details["queue_job"]
                assert new_job != job
                assert result.files[0].read_text() == "complete"
                assert _completion(queue_root, new_job)["state"] == "done"
                assert (queue_root / "running" / job).is_file()
                assert owner.read_bytes() == owner_before
                assert read_completion(queue_root, job) is None
        finally:
            with suppress(ProcessLookupError):
                os.killpg(pgid, signal.SIGKILL)
    assert "lost its owner and workload; registering a new attempt" in capsys.readouterr().out


def _run_match_fixture(argv: list[str]) -> int:
    from src.tennis_scene import point_outcome_review
    from src.tennis_scene.match_pipeline import __main__ as command
    from tests.support.tennis_scene.analytics_identity import make_reviewable_match

    root = Path(argv[0])
    match = make_reviewable_match(root)
    source = root / "source" / match.match_id
    source.mkdir(parents=True)

    def reconstruct(_args, *, destination, cuda_devices, **_inputs):
        workspace = root / "fixture-build"
        workspace.mkdir()
        MatchGPUQueue(workspace, workspace / "dino.so", cuda_devices).run(
            GPUStage.COURT_SEEDS, {}
        )
        assert destination.root == match.root
        return {"status": "complete"}

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(gpu_queue, "GPU_WORKER_ARGS", FIXTURE_ARGS)
        patch.setattr(command, "_run", reconstruct)
        patch.setattr(command, "missing_human_inputs", lambda *_: None)
        patch.setattr(
            point_outcome_review, "_review_video",
            lambda _clip, _layout, _start, _stop, dst: dst.write_bytes(b"review video"),
        )
        status: int = command.main(
            [
                str(source), "--output", str(match.root), "--players-per-side", "2",
                "--statistics-output", str(root / "statistics"),
                "--statistics-database", "cleanup", "--strict", "--review-port", "0",
            ]
        )
        return status


def test_another_all_slot_job_finishes_while_match_waits_for_http_review(
    tmp_path, queue_service
):
    root = tmp_path / "match-fixture"
    root.mkdir()
    with subprocess.Popen(
        [sys.executable, *FIXTURE_ARGS, "--match-fixture", str(root)],
        cwd=PROJECT_ROOT, stderr=subprocess.PIPE, text=True,
    ) as match:
        assert match.stderr is not None
        try:
            with time_limit(40):
                lines = []
                for line in match.stderr:
                    lines.append(line)
                    if found := re.search(r"http://localhost:\d+/", line):
                        url = found[0]
                        break
                else:
                    pytest.fail("The real review server did not start:\n" + "".join(lines))
                review_files = list(root.glob("identity-match/*/human_annotation/point_outcome_review.json"))
                (review,) = review_files
                pending = review.read_bytes()
                assert json.loads(pending)["rounds"] == []
                with urlopen(url, timeout=5) as response:
                    assert response.status == 200
                (first,) = named_jobs(queue_service, "match-gpu-court_seeds")
                assert _completion(queue_service, first)["state"] == "done"

                other = MatchGPUQueue(tmp_path / "other", tmp_path / "dino.so", "")
                other.workspace.mkdir()
                result = other.run(GPUStage.OBSERVATIONS, {})
                assert _completion(queue_service, result.details["queue_job"])["state"] == "done"
                assert match.poll() is None
                with urlopen(url, timeout=5) as response:
                    assert response.status == 200
                assert review.read_bytes() == pending
        finally:
            match.terminate()
            match.wait(timeout=120)


def test_failure_and_stage_timeout_are_reported_and_capacity_returns(
    tmp_path, monkeypatch, queue_service
):
    client = MatchGPUQueue(tmp_path / "build", tmp_path / "dino.so", "")
    client.workspace.mkdir()
    marker = client.workspace / "inject-failure"
    marker.touch()
    stage = GPUStage.OBSERVATIONS
    with time_limit(45):
        with pytest.raises(
            StageFailure,
            match="observations: RuntimeError: fixture GPU operation failed",
        ) as failed:
            client.run(stage, {})
        job = failed.value.details["queue_job"]
        assert _completion(queue_service, job)["state"] == "failed"
        marker.unlink()
        retry = client.run(stage, {})
        assert retry.details["queue_job"] != job
        assert (
            _completion(queue_service, retry.details["queue_job"])["state"]
            == "done"
        )

        with monkeypatch.context() as patch:
            patch.setenv(STAGE_TIMEOUT, "1")
            gate = _fifos(tmp_path, "timed-out")
            with pytest.raises(
                GPUStageTimeout, match="tracked_scenes exceeded its 1-second deadline"
            ) as timeout:
                client.run(GPUStage.TRACKED_SCENES, gate)
        assert (
            _completion(queue_service, timeout.value.details["queue_job"])["state"]
            == "failed"
        )
        assert list((client.workspace / "timeouts").glob("*.json"))
        later = MatchGPUQueue(tmp_path / "later", tmp_path / "dino.so", "")
        assert later.run(stage, {}).files[0].read_text() == "complete"


def _clips(**frames: int) -> list[dict[str, Any]]:
    return [
        {"inputs": {"record": {"clip_name": name, "num_frames": length}}}
        for name, length in frames.items()
    ]


def test_processes_divide_the_clips_of_people_and_bodies_but_not_of_the_court(
    tmp_path, queue_service
):
    client = MatchGPUQueue(tmp_path / "build", tmp_path / "dino.so", "", processes=2)
    clips = _clips(first=100, long=900, last=300)
    for stage, processes in {
        GPUStage.COURT_SEEDS: 1,
        GPUStage.OBSERVATIONS: 2,
        GPUStage.TRACKED_SCENES: 2,
    }.items():
        for old in client.workspace.glob("*.started"):
            old.unlink()
        with time_limit(60):
            result = client.run(stage, {"clips": clips, "processes": processes})
        calls, blas_threads = {}, set()
        for path in result.files:
            calls[path.stem], count = path.read_text().split()
            blas_threads.add(count)
        assert set(calls) == {"first", "long", "last"}
        assert calls["first"] == calls["last"]
        assert len(set(calls.values())) == processes
        assert blas_threads == {"1"}


@pytest.mark.parametrize(
    ("clip", "reason"),
    [
        ("broken", r"FileIntegrityError: changed input: .*broken"),
        ("killed", r"a process ended abruptly \(Killed\).* --gpu-processes below 2"),
    ],
)
def test_a_broken_clip_ends_the_other_processes_of_its_stage(
    tmp_path, queue_service, clip, reason
):
    client = MatchGPUQueue(tmp_path / "build", tmp_path / "dino.so", "", processes=2)
    payload = {"clips": _clips(**{"endless": 900, clip: 100}), "processes": 2}
    with (
        time_limit(60),
        pytest.raises(StageFailure, match=f"observations: {reason}") as failed,
    ):
        client.run(GPUStage.OBSERVATIONS, payload)
    job = failed.value.details["queue_job"]
    assert _completion(queue_service, job)["state"] == "failed"


def test_the_command_of_the_match_build_divides_a_stage_and_checks_its_code(
    tmp_path, monkeypatch, queue_service
):
    """Without a probe: the real worker, up to the last check before it loads a model."""
    monkeypatch.setattr(gpu_queue, "GPU_WORKER_ARGS", GPU_WORKER_ARGS)
    client = MatchGPUQueue(tmp_path / "build", None, "", processes=2)
    payload = {"clips": _clips(first=100, last=300), "code": ["another", "checkout"]}
    # The words differ while this checkout has a file that git does not know.
    refused = "tracked_scenes: ValueError: (the match build|source) checkout"
    with time_limit(180), pytest.raises(StageFailure, match=refused):
        client.run(GPUStage.TRACKED_SCENES, payload)


def test_stopped_worker_retains_the_pending_match_job(tmp_path, monkeypatch, capsys):
    queue = tmp_path / "stopped"
    monkeypatch.setenv("TRAINING_QUEUE_DIR", str(queue))
    monkeypatch.setattr(gpu_queue, "POLL_SECONDS", 0.05)
    monkeypatch.setattr(gpu_queue, "PUBLICATION_GRACE_SECONDS", 0.2)
    jobs, kept = [], "observations: the job of the earlier run goes on, with --gpu-processes 3"
    for processes, reported in ((3, False), (3, False), (1, True)):
        client = MatchGPUQueue(tmp_path / "build", None, "", processes)
        with pytest.raises(
            StageFailure,
            match="observations: the queue worker is stopped; rerun to reattach",
        ) as stopped:
            client.run(GPUStage.OBSERVATIONS, {})
        jobs.append(stopped.value.details["queue_job"])
        assert (kept in capsys.readouterr().out) == reported
    assert len(set(jobs)) == 1
    assert [path.name for path in (queue / "jobs").glob("*.job")] == jobs[:1]


if __name__ == "__main__":
    if sys.argv[1:2] == ["--match-fixture"]:
        raise SystemExit(_run_match_fixture(sys.argv[2:]))
    raise SystemExit(
        gpu_worker.run_worker(sys.argv[1:], python_args=FIXTURE_ARGS, operation=_probe)
    )
