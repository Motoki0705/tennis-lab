"""Test submission on the host and job supervision with real worktrees and stand-in host tools."""

from __future__ import annotations

import hashlib
import json
import os
import select
import signal
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from src.utils.configuration import PathResolver, PathRole, RuntimePathRoots
from tests.support.development.meiji_ia_host import (
    REMOTE,
    REPO,
    Host,
    commit,
    git,
    make_host,
    write_script,
)


@pytest.fixture
def host(tmp_path: Path) -> Host:
    return make_host(tmp_path)


def test_pins_git_import_and_publishes_input_and_output_receipts(host: Host) -> None:
    # An absolute script from another directory exercises the editable lookup,
    # independently of cwd-based Python import precedence.
    script = host.root.parent / "check_import.py"
    script.write_text(
        "import os, pathlib, src\n"
        'input_file = pathlib.Path(os.environ["TENNIS_MEIJI_IA_INPUT_DIR"], "data/test/frame.txt")\n'
        'target = pathlib.Path(os.environ["TENNIS_MEIJI_IA_OUTPUT_DIR"], "M2-tool_call/raw.jsonl")\n'
        'target.parent.mkdir(parents=True)\n'
        'target.write_text(f"{src.VERSION}:{input_file.read_text()}")\n'
        'from hashlib import sha256\n'
        'target.with_name("SHA256SUMS").write_text(f"{sha256(target.read_bytes()).hexdigest()}  raw.jsonl\\n")\n'
        'target.with_name("places").write_text(os.environ["TENNIS_MEIJI_IA_INPUT_DIR"] + " " + os.environ["TMPDIR"])\n'
        'print(src.VERSION)\n',
    )
    _, run = host.submit(
        "--input", "data/test", "--outputs", "outputs/test/eval/sample", "--cpus", "1", "--wall-minutes", "720",
        command=("bash", str(REMOTE / "run_with_outputs.sh"), "bash", "-c",
                 'cd "$TENNIS_MEIJI_IA_INPUT_DIR" && python "$1"', "run", str(script)),
        TEST_SCENARIO="transient",
    )
    bsub = json.loads((host.root.parent / "bsub.json").read_text())
    assert bsub[:10] == [
        "-q", "gpu", "-gpu", "num=1:mode=exclusive_process:j_exclusive=yes", "-n", "1",
        "-R", "span[hosts=1] rusage[mem=65536]", "-J", "tl-" + run.name,
    ]
    assert bsub[-3:-1] == ["-W", "720"]
    worktrees = git(host.root / "checkout", "worktree", "list", "--porcelain")
    worktree_paths = [Path(line.removeprefix("worktree ")) for line in worktrees.splitlines() if line.startswith("worktree ")]
    source, = (path for path in worktree_paths if path.parent == run)
    roots = RuntimePathRoots.from_mapping(
        {
            "project_root": ".",
            "data_root": "data",
            "checkpoint_root": "ckpt",
            "artifact_root": "outputs",
            "output_root": "outputs",
            "cache_root": ".cache",
            "external_asset_root": "third_party",
        },
        repository_root=source,
    )
    assert PathResolver(roots).resolve(PathRole.PROJECT, "src/__init__.py").is_file()
    assert source == run / "checkout"
    assert git(source, "rev-parse", "HEAD") == host.commit
    (host.root / "checkout/src/__init__.py").write_text('VERSION = "edited"\n')
    result = host.call(*host.job_args(), TEST_SCENARIO="transient")
    assert result.returncode == 0, result.stderr
    value = host.status(run)
    assert value["resources"]["wall_minutes"] == 720
    assert [event["state"] for event in value["history"]] == ["submitted", "preflight", "running", "finalizing", "completed"]
    assert value["git"]["uv_lock_sha256"] == hashlib.sha256(b"uv lock\n").hexdigest()
    receipt, = value["inputs"]
    assert receipt["elapsed_seconds"] > 0
    assert {key: item for key, item in receipt.items() if key != "elapsed_seconds"} == {
        "drive_path": "data/test", "total_files": 1, "total_bytes": 5, "expected_manifest_sha256": "a" * 64,
        "status": "completed", "verified": True, "reused": False,
    }
    assert value["outputs"]["last_saved_at"]
    assert value["gpu"]["device"] == "Fake A100"
    assert value["gpu"]["peak_memory_mib"] == 2048
    published = host.drive / value["outputs"]["drive_path"] / "M2-tool_call"
    assert (published / "raw.jsonl").read_text() == "pinned:12345"
    assert (published / "SHA256SUMS").read_text() == f"{hashlib.sha256(b'pinned:12345').hexdigest()}  raw.jsonl\n"
    assert json.loads(host.remote_record(run).read_text()) == value
    log = host.remote_record(run).with_name("job.log").read_text()
    assert log.index("input download started: data/test") < log.index(
        f"input download completed in {receipt['elapsed_seconds']:.3f}s: data/test"
    )
    record_copies = [
        json.loads(line) for line in (host.root.parent / "record-copies.jsonl").read_text().splitlines()
    ]
    assert {"submitted", "preflight", "finalizing"} <= {copy["state"] for copy in record_copies}
    assert all(copy["checksum"] and copy["no_traverse"] for copy in record_copies)

    # Inputs belong to the shared storage, and only small temporary files to the system disk.
    inputs, temporary = map(Path, (published / "places").read_text().split())
    assert inputs == run / "input-files"
    assert (temporary.parents[1], temporary.name) == (host.root.parent / "local", run.name)
    assert not temporary.exists()
    assert inputs.stat().st_mode & 0o777 == 0o700
    host.finish_job()  # The share is slow to delete them, so they do not hold the GPU meanwhile.
    assert sorted(path.name for path in run.iterdir()) == [".lock", "control", "record", "result-files"]


@pytest.mark.parametrize("file", [
    Path("uv.lock"), Path("setup.py"), REMOTE / "bootstrap.sh",
    Path("scripts/ci_metrics/system_deps.py"),
    Path("src/utils/models/components/ops/msda/added_kernel.cu"),
], ids=["lock", "setup", "cuda-rpm", "system-installer", "new-cuda-source"])
def test_incompatible_environment_refuses_before_bsub(host: Host, file: Path) -> None:
    checkout = host.root / "checkout"
    changed = checkout / file
    changed.parent.mkdir(parents=True, exist_ok=True)
    if file.name == "bootstrap.sh":
        previous = changed.read_text()
        modified = previous.replace("cuda-nvcc-13-2-13.2.86", "cuda-nvcc-13-2-13.2.87")
        assert modified != previous
        changed.write_text(modified)
    else:
        changed.write_text("changed\n")
    alternate = commit(checkout)
    result = host.call(
        "bash", str(REPO / REMOTE / "submit.sh"), "--session", "test", "--commit", alternate, "--", "true",
    )
    assert result.returncode == 1
    assert json.loads(result.stdout)["reason"] == "environment_incompatible"
    assert not host.queued


@pytest.mark.parametrize("reason", ["foreign", "memory", "utilization"])
def test_gpu_busy_stops_before_workload(host: Host, reason: str) -> None:
    _, run = host.submit("--gpu-wait", "0s", command=("false",))
    result = host.call(*host.job_args(), TEST_SCENARIO=reason)
    assert result.returncode == 75, result.stderr
    value = host.status(run)
    assert value["state"] == value["reason"] == "gpu_busy"
    assert all(event["state"] != "running" for event in value["history"])
    blocked = {"foreign": "foreign_process", "memory": "memory", "utilization": "utilization"}
    assert value["gpu"]["preflight"]["blocked_by"] == [blocked[reason]]
    assert json.loads(host.remote_record(run).read_text()) == value


@pytest.mark.parametrize(("scenario", "stage"), [
    ("gpu_during_input", "cuda"), ("gpu_after_cuda", "command"),
])
def test_gpu_is_rechecked_after_input_and_cuda(host: Host, scenario: str, stage: str) -> None:
    _, run = host.submit("--input", "data/test", "--gpu-wait", "0s", command=("false",))
    result = host.call(*host.job_args(), TEST_SCENARIO=scenario)
    assert result.returncode == 75, result.stderr
    value = host.status(run)
    assert value["inputs"][0]["total_files"] == 1
    assert value["gpu"]["preflight"]["stage"] == stage
    assert value["gpu"]["preflight"]["blocked_by"] == ["foreign_process"]
    assert value["gpu"]["device"] == ("Fake A100" if stage == "command" else None)
    assert value["state"] == "gpu_busy"
    assert "running" not in [event["state"] for event in value["history"]]


@pytest.mark.parametrize(("recheck", "samples"), [("60", 3), ("2", 4)])
def test_gpu_sampling_never_accepts_a_result_from_the_wait_cutoff(
    host: Host, recheck: str, samples: int,
) -> None:
    _, run = host.submit("--gpu-wait", "5s", command=("true",))
    # The user leaves after the initial three samples. In the 2s recheck case
    # the first idle sample is at t=4s, too late to take two more before t=5s.
    result = host.call(*host.job_args(), TEST_SCENARIO="gpu_deadline", TEST_GPU_RECHECK=recheck)
    assert result.returncode == 75, result.stderr
    value = host.status(run)
    assert value["state"] == "gpu_busy"
    assert value["gpu"]["device"] is None
    assert "running" not in [event["state"] for event in value["history"]]
    assert int((host.root.parent / "sample-count").read_text()) == samples


def test_gpu_retry_starts_when_use_clears(host: Host) -> None:
    _, run = host.submit("--gpu-wait", "120s", command=("true",))
    result = host.call(*host.job_args(), TEST_SCENARIO="clears")
    assert result.returncode == 0, result.stderr
    value = host.status(run)
    assert value["state"] == "completed"
    assert value["gpu"]["preflight"]["blocked_by"] == []
    assert value["gpu"]["peak_memory_mib"] == 2049


def test_gpu_wait_does_not_count_the_cuda_check(host: Host) -> None:
    _, run = host.submit("--gpu-wait", "120s", command=("true",))
    result = host.call(*host.job_args(), TEST_SCENARIO="long_cuda_preflight")
    assert result.returncode == 0, result.stderr
    assert host.status(run)["state"] == "completed"


@pytest.mark.parametrize("scenario", ["slow_load_environment", "slow_cuda_preflight"])
def test_busy_share_is_not_reported_as_a_broken_environment(host: Host, scenario: str) -> None:
    _, run = host.submit(command=("false",))
    result = host.call(*host.job_args(), TEST_SCENARIO=scenario)
    assert result.returncode == 1, result.stderr
    value = host.status(run)
    assert (value["state"], value["reason"]) == ("failed", "environment_timeout")
    assert "running" not in [event["state"] for event in value["history"]]


@pytest.mark.parametrize(
    ("scenario", "reason"), [("drive_preflight", "drive_unwritable"), ("inputs", "inputs_missing")],
)
def test_failed_preflight_skips_command(host: Host, scenario: str, reason: str) -> None:
    _, run = host.submit("--input", "data/test", command=("false",))
    result = host.call(*host.job_args(), TEST_SCENARIO=scenario)
    assert result.returncode == 1, result.stderr
    value = host.status(run)
    assert value["state"] == "failed"
    assert value["reason"] == reason
    assert value["inputs"] == [{"drive_path": "data/test", "total_bytes": 5}]
    assert "running" not in [event["state"] for event in value["history"]]
    assert not list((host.root.parent / "local").glob("*/*"))


def test_running_workload_is_stopped_after_continuous_drive_failure(host: Host) -> None:
    _, run = host.submit(command=("python", "-c", "import signal; signal.pause()"))
    result = host.call(*host.job_args(), TEST_SCENARIO="drive_running")
    assert result.returncode == 1, result.stderr
    value = host.status(run)
    assert value["state"] == "failed"
    assert value["reason"] == "drive_save_failed"
    assert "completed" not in (host.root.parent / "drive-statuses").read_text()
    assert len((host.root.parent / "drive-retries").read_text().splitlines()) >= 2
    assert "running" in [event["state"] for event in value["history"]]


@pytest.mark.parametrize(("scenario", "state"), [("", "completed"), ("outputs_refused", "failed")])
def test_completed_requires_the_result_files_on_drive(host: Host, scenario: str, state: str) -> None:
    _, run = host.submit(
        "--outputs", "outputs/test/eval/sample",
        command=("bash", "-c", 'echo "result" >"$TENNIS_MEIJI_IA_OUTPUT_DIR/result.txt"'),
    )
    result = host.call(*host.job_args(), TEST_SCENARIO=scenario)
    value = host.status(run)
    assert value["state"] == state, result.stderr
    assert json.loads(host.remote_record(run).read_text()) == value
    published = host.drive / value["outputs"]["drive_path"] / "result.txt"
    if state == "completed":
        assert result.returncode == 0
        assert published.read_text() == "result\n"
        assert value["outputs"]["last_saved_at"]
    else:
        assert result.returncode == 1
        assert value["reason"] == "drive_save_failed"
        assert value["outputs"]["last_saved_at"] is None
        assert not published.exists()
        assert "completed" not in (host.root.parent / "drive-statuses").read_text()


def test_final_copy_includes_profile_summary_created_after_per_variant_publication(host: Host) -> None:
    script = host.root.parent / "profile.sh"
    script.write_text(
        '''set -euo pipefail
top="$TENNIS_MEIJI_IA_OUTPUT_DIR"
destination="$TENNIS_MEIJI_IA_DRIVE_OUTPUTS"
for mode in nonthinking thinking; do
    path="$top/$mode/M2-tool_call"
    mkdir -p "$path"
    printf '%s\\n' "$mode" > "$path/raw.jsonl"
    (cd "$path" && sha256sum raw.jsonl > SHA256SUMS)
    rclone copy --checksum --no-traverse "$top/$mode" "$destination/$mode"
done
mkdir "$top/M2-tool_call"
cd "$top"
sha256sum nonthinking/M2-tool_call/SHA256SUMS thinking/M2-tool_call/SHA256SUMS \\
    > M2-tool_call/profile-artifacts.sha256
cd M2-tool_call
sha256sum profile-artifacts.sha256 > SHA256SUMS
''',
    )
    _, run = host.submit(
        "--outputs", "outputs/test/eval/profile",
        command=("bash", str(REMOTE / "run_with_outputs.sh"), "bash", str(script)),
    )
    result = host.call(*host.job_args())
    assert result.returncode == 0, result.stderr
    status = host.status(run)
    assert status["state"] == "completed"
    assert status["outputs"]["last_saved_at"]
    assert json.loads(host.remote_record(run).read_text()) == status
    published = host.drive / status["outputs"]["drive_path"]
    for mode in ("nonthinking", "thinking"):
        assert (published / mode / "M2-tool_call/raw.jsonl").read_text() == f"{mode}\n"
    summary = published / "M2-tool_call/profile-artifacts.sha256"
    assert [line.split()[1] for line in summary.read_text().splitlines()] == [
        "nonthinking/M2-tool_call/SHA256SUMS", "thinking/M2-tool_call/SHA256SUMS",
    ]
    digest = hashlib.sha256(summary.read_bytes()).hexdigest()
    assert summary.with_name("SHA256SUMS").read_text() == f"{digest}  profile-artifacts.sha256\n"


def test_terminal_status_must_reach_drive_before_local_completion(host: Host) -> None:
    _, run = host.submit(command=("printf", "finished\n"))
    result = host.call(*host.job_args(), TEST_SCENARIO="final_status")
    assert result.returncode == 1, result.stderr
    value = host.status(run)
    assert value["state"] == "failed"
    assert value["reason"] == "drive_save_failed"
    assert json.loads(host.remote_record(run).read_text()) == value
    assert (host.remote_record(run).parent / "stdout.log").read_text() == "finished\n"
    assert (host.root.parent / "drive-statuses").read_text().count("completed") >= 2


@contextmanager
def _running(host: Host, scenario: str = "") -> Iterator[tuple[subprocess.Popen[bytes], Path]]:
    """Start a job with an input that prints 250 kB and then runs until something stops it."""
    fifo = host.root.parent / "ready"
    os.mkfifo(fifo)
    _, run = host.submit("--input", "data/test", command=(
        "python", "-c", "import signal, sys; print('x' * 250000, flush=True); "
        "open(sys.argv[1], 'w').write('ready'); signal.pause()", str(fifo),
    ))
    fd = os.open(fifo, os.O_RDWR | os.O_NONBLOCK)
    with subprocess.Popen(
        host.job_args(), env={**host.env, "TEST_SCENARIO": scenario}, start_new_session=True,
    ) as job:
        try:
            assert select.select([fd], [], [], 120)[0]
            assert os.read(fd, 5) == b"ready"
            yield job, run
        finally:
            os.close(fd)
            if job.poll() is None:
                os.killpg(job.pid, signal.SIGTERM)
                job.wait(timeout=120)


def test_run_limit_ends_the_command_and_saves_the_whole_log(host: Host) -> None:
    with _running(host) as (job, run):
        os.kill(job.pid, signal.SIGUSR2)  # LSF's first signal at the limit; it kills the job 10 minutes later.
        assert job.wait(timeout=120) == 140
    value = host.status(run)
    assert (value["state"], value["reason"], value["exit_code"]) == ("failed", "time_limit", 140)
    assert json.loads(host.remote_record(run).read_text()) == value
    assert (host.remote_record(run).parent / "stdout.log").stat().st_size == 250001
    assert not list((host.root.parent / "local").glob("*/*"))


def test_run_limit_during_the_final_save_changes_nothing(host: Host) -> None:
    _, run = host.submit("--queue", "cpu", command=("true",))
    assert host.run_job(TEST_SCENARIO="limit_during_status").returncode == 0
    assert host.status(run)["state"] == "completed"
    assert json.loads(host.remote_record(run).read_text()) == host.status(run)


def test_end_of_a_run_waits_for_a_live_supervisor(host: Host) -> None:
    with _running(host) as (job, run):
        ending = subprocess.Popen(["sh", "-c", host.queued[0][host.queued[0].index("-Ep") + 1]], env=host.env)
        with pytest.raises(subprocess.TimeoutExpired):
            ending.wait(timeout=1)
        assert host.status(run)["state"] == "running"
        assert (run / "input-files/data/test/frame.txt").is_file()
        os.kill(job.pid, signal.SIGUSR2)
        assert job.wait(timeout=120) == 140
        assert ending.wait(timeout=120) == 0
    assert host.status(run)["reason"] == "time_limit"
    assert not (run / "checkout").exists() and not (run / "input-files").exists()


def test_bkill_finalizes_once_and_saves_a_bounded_log(host: Host) -> None:
    with _running(host, "cancel") as (job, run):
        host.set_lsf(**{run.name: job.pid})
        assert host.cli("cancel", run.name) == (0, {
            "schema_version": 1, "ok": True, "run_id": run.name,
            "state": "cancelled", "reason": "bkill", "changed": True,
        })
        assert job.wait(timeout=120) in {130, 143}
    value = host.status(run)
    assert value["state"] == "cancelled"
    assert [event["state"] for event in value["history"]].count("finalizing") == 1
    assert (host.root.parent / "drive-statuses").read_text().splitlines().count("cancelled") == 1
    assert json.loads(host.remote_record(run).read_text()) == value
    assert (host.remote_record(run).parent / "stdout.tail.log").stat().st_size == 128 * 1024
    assert not list((host.root.parent / "local").glob("*/*"))
    host.finish_job()
    assert not (run / "checkout").exists() and not (run / "input-files").exists()


@pytest.mark.parametrize(("scenario", "state", "code"), [
    ("cancel_before_status", "cancelled", 130),
    ("cancel_during_status", "completed", 0),
    ("cancel_during_failed_status", "cancelled", 130),
])
def test_terminal_status_and_bkill_have_a_single_commit_order(
    host: Host, scenario: str, state: str, code: int,
) -> None:
    os.mkfifo(host.root.parent / "signal-ack")
    _, run = host.submit(command=("true",))
    result = host.call(*host.job_args(), TEST_SCENARIO=scenario)
    assert result.returncode == code, result.stderr
    value = host.status(run)
    assert value["state"] == state
    assert value["exit_code"] == code
    assert (run / "record/status.json").read_bytes() == host.remote_record(run).read_bytes()
    assert [event["state"] for event in value["history"]].count("finalizing") == 1
    log = (run / "record/job.log").read_text()
    assert ("bkill recorded after terminal status upload began" in log) == (state == "completed")
    if scenario == "cancel_before_status":
        assert "completed" not in (host.root.parent / "drive-statuses").read_text()


def test_lsf_job_and_submit_switch_to_root_venv_when_host_python3_is_legacy(
    tmp_path: Path,
) -> None:
    root = tmp_path / "root"
    venv_python = root / "venv/bin/python"
    venv_python.parent.mkdir(parents=True)
    marker = tmp_path / "used.txt"
    write_script(
        venv_python,
        (
            "import sys\n"
            f"open({str(marker)!r}, 'w', encoding='utf-8').write('venv:' + sys.argv[2])\n"
        ),
    )
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    write_script(
        fake_bin / "python3",
        "import sys; sys.stderr.write('legacy host python3\\n'); sys.exit(1)\n",
    )
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "TENNIS_MEIJI_IA_ROOT": str(root),
    }
    env.pop("TENNIS_MEIJI_IA_SUPERVISOR_PYTHON", None)

    entry_points = {"lsf_job.py": ("launch.sh", "lsf_job.py"), "submission.py": ("submit.sh",)}
    for expected_target, (script_name, *arguments) in entry_points.items():
        marker.unlink(missing_ok=True)
        done = subprocess.run(
            ["bash", str(REPO / REMOTE / script_name), *arguments],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert done.returncode == 0, done.stderr
        assert marker.read_text(encoding="utf-8").endswith(expected_target)

    # Without venv/bin/python, legacy python3 must fail explicitly with exit code 2.
    venv_python.unlink()
    for script_name, *arguments in entry_points.values():
        done = subprocess.run(
            ["bash", str(REPO / REMOTE / script_name), *arguments],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert done.returncode == 2
        assert "Python 3.10+" in done.stderr
        assert json.loads(done.stdout)["reason"] == "environment_missing"
