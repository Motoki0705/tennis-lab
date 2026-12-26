"""How a job ended: its lasting record, ``wait``, and records that disagree."""

from __future__ import annotations

import fcntl
import json
import os
import signal
from pathlib import Path

import pytest

from src.utils.training_queue import boot_id, read_completion, state_values
from tests.support.d_capacity import fake_d_drive as fake_d_drive
from tests.support.training_queue import (
    DAY_NS,
    END_NS,
    add_job,
    completion_file,
    drain,
    outcome,
    run_queue,
    serve,
    shim,
    wait_for,
)

AT_END = {"TRAINING_QUEUE_TEST_NOW_NS": str(END_NS)}


@pytest.fixture(autouse=True)
def _isolate_capacity_probe(fake_d_drive: Path) -> None:
    pass


@pytest.fixture
def queue(tmp_path: Path) -> Path:
    return tmp_path / "queue"


@pytest.fixture
def lock(tmp_path: Path) -> Path:
    return tmp_path / "gpu.lock"


def test_result_can_be_read_after_the_log_has_expired(
    tmp_path: Path, queue: Path, lock: Path
) -> None:
    command = "echo loading; printf 'epoch 1\\repoch 2'; echo; printf 'out of memory'; exit 7"
    failed = add_job(queue, lock, command, cwd=tmp_path, name="failed", resource="all")
    done = add_job(queue, lock, "echo fine", cwd=tmp_path, name="done", resource="all")
    drain(queue, lock, **AT_END)
    # Kept at once: a caller that follows the job reads it from the record.
    assert outcome(queue, failed) == ("failed", 7, None)
    later = END_NS + 8 * DAY_NS
    listing = run_queue(
        queue, lock, "list", "--include-expired", cwd=tmp_path, now_ns=later
    ).stdout.splitlines()
    assert not list((queue / "logs").iterdir())
    assert [line.split("history=expired ")[1] for line in listing] == [
        "exit_code=7 reason=-" if failed in line else "exit_code=0 reason=-"
        for line in listing
    ]
    result = run_queue(queue, lock, "wait", failed, cwd=tmp_path, check=False)
    assert result.returncode == 3
    assert result.stdout.splitlines()[0] == f"{failed} state=failed exit_code=7 reason=-"
    assert [line.removeprefix("  | ") for line in result.stdout.splitlines()][-3:] == [
        "loading",
        "epoch 2",
        "out of memory",
    ]
    assert run_queue(queue, lock, "wait", done, cwd=tmp_path).returncode == 0


def test_records_of_the_previous_version_gain_their_result_before_the_log_goes(
    tmp_path: Path, queue: Path, lock: Path
) -> None:
    run_queue(queue, lock, "status", cwd=tmp_path, now_ns=END_NS)
    recent, gone = f"{END_NS}_1_recent.job", f"{END_NS}_2_gone.job"
    record = dict(
        version=1,
        state="failed",
        finished_at_ns=END_NS,
        retention_started_at_ns=END_NS,
        time_source="recorded",
    )
    completion_file(queue, recent).write_text(json.dumps(dict(record, job=recent)))
    completion_file(queue, gone).write_text(
        json.dumps(dict(record, job=gone, expired_at_ns=END_NS + 8 * DAY_NS))
    )
    (queue / "failed" / recent).write_text("exit 5\n")
    (queue / "logs" / f"{recent[:-4]}.log").write_text("Traceback\nexit_code=5\n")
    before = run_queue(queue, lock, "list", cwd=tmp_path, now_ns=END_NS).stdout
    assert before.endswith("state=failed wait=none exit_code=5 reason=-\n")
    listing = run_queue(
        queue,
        lock,
        *("list", "--include-expired"),
        cwd=tmp_path,
        now_ns=END_NS + 8 * DAY_NS,
    ).stdout
    assert outcome(queue, recent) == ("failed", 5, None)
    assert f"{gone} " in listing and "exit_code=- reason=-" in listing
    unknown = run_queue(queue, lock, "wait", gone, cwd=tmp_path, check=False)
    assert unknown.returncode == 3


def test_cancelled_and_interrupted_runs_say_why(
    tmp_path: Path, queue: Path, lock: Path
) -> None:
    running = tmp_path / "running"
    command = f"touch {running}; exec sleep 60"
    for action, expected in (
        ("cancel", ("cancelled", 143, "cancelled while running")),
        ("terminate", ("failed", 143, "stopped together with the queue worker")),
    ):
        running.unlink(missing_ok=True)
        job = add_job(queue, lock, command, cwd=tmp_path, name=action, resource="all")
        with serve(queue, lock, cwd=tmp_path) as worker:
            wait_for(running.exists)
            if action == "cancel":
                run_queue(queue, lock, "cancel", job, cwd=tmp_path)
            else:
                worker.terminate()
            worker.communicate(timeout=120)
        assert outcome(queue, job) == expected


def _has_process(*words: str) -> bool:
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            arguments = path.read_bytes().decode(errors="replace").split("\0")
        except (FileNotFoundError, ProcessLookupError):
            continue
        if set(words) <= set(arguments):
            return True
    return False


@pytest.mark.parametrize(
    ("ending", "expected"),
    [("exit 0", ("done", 0, None)), ("exit 7", ("failed", 7, None))],
)
def test_service_stop_does_not_change_a_result_that_is_being_recorded(
    tmp_path: Path,
    queue: Path,
    lock: Path,
    ending: str,
    expected: tuple[str, int, None],
) -> None:
    running, release = tmp_path / "running", tmp_path / "release"
    command = f"touch {running}; until [ -e {release} ]; do sleep 0.05; done; {ending}"
    job = add_job(queue, lock, command, cwd=tmp_path, name="ends", resource="all")
    with serve(queue, lock, cwd=tmp_path) as worker:
        wait_for(running.exists)
        with (queue / "control/history.lock").open() as history:
            fcntl.flock(history, fcntl.LOCK_EX)
            release.touch()
            wait_for(lambda: _has_process("complete", job))
            # systemd signals every process of a service, so also this helper.
            os.killpg(worker.pid, signal.SIGTERM)
        worker.communicate(timeout=120)
    assert outcome(queue, job) == expected
    assert state_values(queue, job)["state"] == expected[0]


def test_maintenance_records_a_result_that_the_job_could_not_record(
    tmp_path: Path, queue: Path, lock: Path
) -> None:
    job = add_job(queue, lock, "exit 0", cwd=tmp_path, name="ends", resource="all")
    tools = tmp_path / "bin"
    broken = '[[ "$*" == *"queue_history.py complete"* ]] && exit 1; exec python3 "$@"'
    shim(tools, "python3", broken)
    drain(queue, lock, PATH=f"{tools}:{os.environ['PATH']}")
    assert not completion_file(queue, job).exists()
    run_queue(queue, lock, "status", cwd=tmp_path)
    result = run_queue(queue, lock, "wait", job, cwd=tmp_path)
    assert result.stdout.startswith(f"{job} state=done exit_code=0 reason=-\n")


def test_wait_tells_results_apart_from_reasons_to_give_up(
    tmp_path: Path, queue: Path, lock: Path
) -> None:
    release = tmp_path / "release"
    os.mkfifo(release)
    jobs = {
        name: add_job(queue, lock, command, cwd=tmp_path, name=name, resource="all")
        for name, command in (
            ("slow", f"read -r _ < {release}"),
            ("bad", "exit 1"),
            ("cancelled", "true"),
        )
    }
    run_queue(queue, lock, "cancel", jobs["cancelled"], cwd=tmp_path)

    def wait(*arguments: str) -> tuple[int, str]:
        result = run_queue(queue, lock, "wait", *arguments, cwd=tmp_path, check=False)
        return result.returncode, result.stdout + result.stderr

    with serve(queue, lock, cwd=tmp_path) as worker:
        wait_for(lambda: bool(state_values(queue, jobs["slow"], "owner")))
        # Observers in other programs tell by it that the host has restarted.
        assert state_values(queue, jobs["slow"], "owner")["boot_id"] == boot_id()
        code, output = wait(jobs["slow"], "--timeout", "0")
        assert code == 5 and "not finished after 0 seconds" in output
        release.write_text("go\n")
        assert wait(jobs["slow"])[0] == 0
        # A failed job is no error of the command: exit code 1 means the latter.
        assert wait(jobs["bad"])[0] == 3
        worker.communicate(timeout=120)
    assert wait(jobs["cancelled"])[0] == 4
    for arguments, code in (
        (("1790000000000000000_1_unknown.job",), 1),
        (("../jobs/x.job",), 1),
        ((), 2),
        ((jobs["slow"], "--timeout", "soon"), 2),
    ):
        assert wait(*arguments)[0] == code, arguments


def test_waiting_for_a_job_without_a_worker_shows_how_to_start_one(
    tmp_path: Path, queue: Path, lock: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The observer itself, with its ten seconds of grace, has unit tests."""
    job = add_job(queue, lock, "true", cwd=tmp_path, name="left", resource="all")
    tools = tmp_path / "bin"
    shim(tools, "python3", '[[ "$*" == *"queue_view.py wait"* ]] && exit 6; exec python3 "$@"')
    monkeypatch.setenv("PATH", f"{tools}:{os.environ['PATH']}")
    result = run_queue(queue, lock, "wait", job, cwd=tmp_path, check=False)
    assert result.returncode == 6
    assert "start --idle-timeout" in result.stderr


def inconsistent_job(queue: Path, number: int, state: str = "failed") -> str:
    """What an early version left when a job was cancelled while it was refused."""
    job = f"{END_NS}_{number}_refused.job"
    (queue / "cancelled" / job).write_text("# resource: both\ntrue\n")
    (queue / "state" / f"{job[:-4]}.state").write_text(
        f"state={state}\nresource=invalid\nslot=-\npid=-\npgid=-\nwait=invalid-resource\n"
    )
    return job


def test_records_that_disagree_are_announced_once_until_they_are_settled(
    tmp_path: Path, queue: Path, lock: Path
) -> None:
    def announced(*arguments: str) -> str:
        result = run_queue(queue, lock, *arguments, cwd=tmp_path, now_ns=END_NS)
        return "".join(
            line for line in result.stderr.splitlines() if "inconsistent" in line
        )

    assert announced("status") == ""
    first = inconsistent_job(queue, 1)
    assert "retaining 1 inconsistent jobs" in announced("status")
    assert announced("status") == announced("list") == announced("add", "true") == ""
    second = inconsistent_job(queue, 2)
    assert "retaining 2 inconsistent jobs" in announced("status")
    state = queue / "state" / f"{first[:-4]}.state"
    contents = state.read_text()

    refused = run_queue(
        queue, lock, "resolve", first, "failed", cwd=tmp_path, check=False
    )
    assert refused.returncode == 1 and "is in cancelled, not in failed" in refused.stderr
    assert state.exists() and not completion_file(queue, first).exists()

    for job in (first, second):
        run_queue(queue, lock, "resolve", job, "cancelled", cwd=tmp_path, now_ns=END_NS)
    status = run_queue(queue, lock, "status", cwd=tmp_path, now_ns=END_NS)
    assert "inconsistent" not in status.stdout + status.stderr
    record = read_completion(queue, first)
    assert record is not None and record["state"] == "cancelled"
    # The contradiction stays readable: the end time was never known.
    assert record["finished_at_ns"] is None
    assert record["resolved"] == {
        "problem": "terminal state failed disagrees with history cancelled",
        "records": {state.name: contents},
    }
    assert not state.exists()
    again = run_queue(
        queue, lock, "resolve", first, "cancelled", cwd=tmp_path, check=False
    )
    assert again.returncode == 1 and "no inconsistent history" in again.stderr
    run_queue(queue, lock, "status", cwd=tmp_path, now_ns=END_NS + 8 * DAY_NS)
    assert not (queue / "cancelled" / first).exists()


def test_active_job_cannot_be_settled(tmp_path: Path, queue: Path, lock: Path) -> None:
    run_queue(queue, lock, "status", cwd=tmp_path)
    job = inconsistent_job(queue, 1)
    process = Path(f"/proc/{os.getpid()}/stat").read_text().rsplit(")", 1)[1].split()
    (queue / "state" / f"{job[:-4]}.owner").write_text(
        f"pid={os.getpid()}\nstart_time={process[19]}\njob={job}\n"
    )
    files = {path: path.read_bytes() for path in queue.rglob(f"{job[:-4]}.*")}
    refused = run_queue(
        queue, lock, "resolve", job, "cancelled", cwd=tmp_path, check=False
    )
    assert refused.returncode == 1 and "still active" in refused.stderr
    assert {path: path.read_bytes() for path in files} == files
