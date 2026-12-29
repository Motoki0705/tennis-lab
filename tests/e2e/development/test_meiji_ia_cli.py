"""Drive scripts/meiji_ia.py from a WSL clone against a stand-in host."""

from __future__ import annotations

import fcntl
import json
import os
import time
from pathlib import Path
from typing import Any

import pytest

from tests.support.development.meiji_ia_host import (
    REMOTE,
    REPO,
    Host,
    commit,
    git,
    make_host,
    write_script,
)

OTHER_RUN = "20261001T123456Z-123a"
SUBMIT = ("submit", "--root", "root", "--session", "test")
CPU = ("--queue", "cpu")  # Skips the GPU samples, which take most of a stand-in job's time.


@pytest.fixture
def host(tmp_path: Path) -> Host:
    return make_host(tmp_path)


def _finish(host: Host, *submit: str, command: tuple[str, ...] = ("true",)) -> Path:
    _, run = host.submit(*CPU, *submit, command=command)
    result = host.run_job()
    assert result.returncode == 0, result.stderr
    return run


def _wait_for_end(run: Path) -> dict:
    """Wait until the work that follows a run has ended, and return its result."""
    result = run / "control/cleanup.json"
    deadline = time.monotonic() + 30
    while not result.exists():
        assert time.monotonic() < deadline, (run / "control/finish.log").read_text()
        time.sleep(0.05)
    value = json.loads(result.read_text())
    assert isinstance(value, dict)
    return value


def _edit_record(run: Path, **values: object) -> dict:
    path = run / "record/status.json"
    record = {**json.loads(path.read_text()), **values}
    path.write_text(json.dumps(record))
    return record


@pytest.mark.parametrize("connection", [
    ("ok",), ("down", "ok"), ("dropped", "job", "ok"), ("dropped", "early", "ok"),
], ids=["steady", "request-lost", "answer-lost-until-the-job-ended", "resent-while-the-first-is-underway"])
def test_submit_queues_one_job_whatever_the_connection_does(host: Host, connection: tuple[str, ...]) -> None:
    host.plan_ssh(*connection)
    code, reply = host.cli(*SUBMIT, "--issue", "4899", "--", "echo", "it's")
    assert code == 0, reply
    assert len(host.queued) == 1
    run, = (host.root / "runs").iterdir()
    record = host.status(run)
    assert {key: reply[key] for key in ("ok", "root", "run_id", "lsf_job_id", "drive_record", "record_synced_at")} == {
        "ok": True, "root": "root", "run_id": run.name, "lsf_job_id": "123",
        "drive_record": f"operations/meiji-ia/test/{run.name}", "record_synced_at": record["record_synced_at"],
    }
    assert (record["git"]["commit"], record["git"]["branch"]) == (host.commit, "origin/main")
    assert record["command"] == ["echo", "it's"]
    assert host.queued[0][host.queued[0].index("-n") + 1] == "1"


def test_submit_runs_only_a_pushed_commit(host: Host) -> None:
    (host.clone / "src/__init__.py").write_text('VERSION = "local"\n')
    assert host.cli(*SUBMIT, "--", "true")[1]["reason"] == "uncommitted_changes"
    local = commit(host.clone)
    code, report = host.cli(*SUBMIT, "--", "true")
    assert (code, report["reason"], "run_id" in report) == (1, "commit_unavailable", False)
    assert report["next"]
    assert not host.queued
    assert not list((host.root / "runs").iterdir())

    # The history can name a submodule commit that its repository no longer has.
    checkout = host.root / "checkout"
    library = checkout / "third_party/library"
    git(checkout, "init", "-q", str(library))
    (library / "code.txt").touch()
    commit(library)
    git(library, "remote", "add", "origin", str(library))
    git(checkout, "config", "-f", ".gitmodules", "submodule.third_party/library.path", "third_party/library")
    git(checkout, "-c", "advice.addEmbeddedRepo=false", "add", "third_party/library")
    tree = git(host.clone, "rev-parse", "HEAD^{tree}")
    git(host.clone, "update-index", "--add", "--cacheinfo", f"160000,{'1' * 40},third_party/library")
    author = ("-c", "user.name=Test", "-c", "user.email=test@example.invalid")
    broken = git(host.clone, *author, "commit-tree", "-p", local, "-m", "gone", git(host.clone, "write-tree"))
    pushed = git(host.clone, *author, "commit-tree", "-p", broken, "-m", "back", tree)
    git(host.clone, "reset", "-q", "--hard", pushed)

    git(host.clone, "push", "-q", "origin", "main")
    code, report = host.cli(*SUBMIT, *CPU, "--", "python", "-c", "import src; print(src.VERSION)")
    assert code == 0, report
    assert host.status(host.root / "runs" / report["run_id"])["git"]["commit"] == pushed
    assert host.run_job().returncode == 0
    output = host.wsl("logs", report["run_id"], "--stream", "stdout")
    assert output.stdout.splitlines() == ["==> stdout.log <==", "local"]


def test_failed_submission_leaves_no_worktree(host: Host) -> None:
    marker = host.root.parent / "started"
    unanswered = host.cli(*SUBMIT, "--", "touch", str(marker), TEST_SCENARIO="bsub_unanswered")[1]
    write_script(host.root / "checkout/.git/hooks/post-checkout", "import sys\nsys.exit(1)\n")
    broken = host.cli(*SUBMIT, "--", "true")[1]
    for report, reason in ((unanswered, "submission_unconfirmed"), (broken, "worktree_setup_failed")):
        assert (report["ok"], report["reason"]) == (False, reason)
        run = host.root / "runs" / report["run_id"]
        assert host.status(run)["reason"] == reason
        assert not (run / "checkout").exists()
        assert run.name not in git(host.root / "checkout", "worktree", "list")
    assert len(host.queued) == 1
    assert host.run_job().returncode != 0  # The job that LSF did accept finds its record closed.
    assert not marker.exists()


def test_runs_leave_space_for_the_other_users_of_the_host(host: Host) -> None:
    code, report = host.cli(*SUBMIT, "--", "true", TEST_DISK_FREE="49999999999")
    assert (code, report["reason"], "run_id" in report) == (1, "disk_low", False)
    assert "mine_gb" in report["next"]
    assert host.cli(*SUBMIT, "--input", "data/missing", "--", "true")[1]["reason"] == "inputs_missing"
    assert not host.queued
    assert not list((host.root / "runs").iterdir())
    code, report = host.cli("doctor", TEST_DISK_FREE="49999999999")
    assert (code, report["issues"]) == (1, ["disk_low"])
    assert report["disks"]["system"] == {
        "free_gb": 50.0, "used_gb": 1000.0, "low": True, "mine_gb": {"/tmp": 3.0, "/var/tmp": 3.0},
    }

    # The disk can also fill up while a job is waiting. Inputs take none of its space.
    code, report = host.cli(*SUBMIT, *CPU, "--input", "data/test", "--", "true", TEST_DISK_FREE="50000000000")
    assert code == 0, report
    assert host.run_job(TEST_DISK_FREE="49999999999").returncode == 1
    run = host.root / "runs" / report["run_id"]
    record = host.status(run)
    assert (record["state"], record["reason"]) == ("failed", "disk_low")
    assert "running" not in [event["state"] for event in record["history"]]
    assert json.loads(host.remote_record(run).read_text()) == record


@pytest.mark.parametrize(("full", "room", "source", "warnings"), [
    # The stand-in input has 5 bytes. The user's quota counts even if the share itself has room.
    ({"TEST_SHARE_QUOTA": "1000"}, {"TEST_SHARE_QUOTA": "1001"}, "from quota)", []),
    ({"TEST_SHARE_QUOTA": "none", "TEST_SHARE_FREE": "4"}, {"TEST_SHARE_QUOTA": "none", "TEST_SHARE_FREE": "5"},
     "from df, which counts all users", ["share_quota_unavailable"]),
], ids=["quota", "df"])
def test_inputs_need_room_on_the_share(
    host: Host, full: dict[str, Any], room: dict[str, Any], source: str, warnings: list[str],
) -> None:
    submit = (*SUBMIT, *CPU, "--input", "data/test", "--", "cat", "../input-files/data/test/frame.txt")
    code, report = host.cli(*submit, **full)
    assert (code, report["reason"], "run_id" in report) == (1, "share_low", False)
    assert source in report["detail"]
    assert "--input" in report["next"]
    assert not host.queued
    assert not list((host.root / "runs").iterdir())
    assert host.cli(*SUBMIT, *CPU, "--", "true", **full)[0] == 0  # Without inputs there is nothing to compare.

    waited, ended = (host.root / "runs" / host.cli(*submit, **room)[1]["run_id"] for _ in range(2))
    assert host.status(waited)["warnings"] == warnings
    assert host.run_job(1, **full).returncode == 1  # The share filled up while the job was waiting.
    record = host.status(waited)
    assert (record["state"], record["reason"]) == ("failed", "share_low")
    assert source in (waited / "record/job.log").read_text()
    assert host.run_job(2, **room).returncode == 0
    assert (host.status(ended)["warnings"], (ended / "record/stdout.log").read_text()) == (warnings, "12345")


def test_cpu_queue_job_neither_waits_for_nor_sees_the_gpu(host: Host) -> None:
    code, reply = host.cli(*SUBMIT, "--queue", "cpu", "--cpus", "4", "--mem", "2G", "--",
                           "python", "-c", "import os; print(repr(os.environ['CUDA_VISIBLE_DEVICES']))")
    assert code == 0, reply
    assert host.queued[0][:6] == ["-q", "cpu", "-n", "4", "-R", "span[hosts=1] rusage[mem=2048]"]
    # Another user holds the GPU, which would stop a job of the gpu queue.
    result = host.run_job(TEST_SCENARIO="foreign")
    assert result.returncode == 0, result.stderr
    run = host.root / "runs" / reply["run_id"]
    assert host.status(run)["state"] == "completed"
    assert (run / "record/stdout.log").read_text() == "''\n"
    assert not (host.root.parent / "sample-count").exists()
    assert not (run / "checkout").exists()


def test_after_starts_only_behind_a_completed_run(host: Host) -> None:
    marker = host.root.parent / "started"
    _, first = host.submit(*CPU, command=("false",))
    code, reply = host.cli(*SUBMIT, *CPU, "--after", first.name, "--", "touch", str(marker))
    assert code == 0, reply
    assert host.queued[1][-3:-1] == ["-w", "ended(123)"]
    second = host.root / "runs" / reply["run_id"]

    # LSF starts the second job once the first has left the queue, whatever its result.
    assert host.run_job(0).returncode == 1
    assert host.run_job(1).returncode == 1
    record = host.status(second)
    assert (record["state"], record["reason"], record["after"]) == ("cancelled", "dependency_failed", first.name)
    assert not marker.exists()
    assert not (first / "checkout").exists() and not (second / "checkout").exists()
    code, report = host.cli(*SUBMIT, "--after", first.name, "--", "true")
    assert (code, report["reason"]) == (1, "dependency_failed")
    assert len(host.queued) == 2

    _edit_record(first, state="completed")
    code, reply = host.cli(*SUBMIT, *CPU, "--after", first.name, "--", "touch", str(marker))
    assert code == 0, reply
    assert "-w" not in host.queued[2]
    assert host.run_job(2).returncode == 0
    assert marker.exists()


@pytest.mark.parametrize(("command", "code", "state"), [("true", 0, "completed"), ("false", 1, "failed")])
def test_wait_returns_the_result_even_if_ssh_never_comes_back(
    host: Host, command: str, code: int, state: str,
) -> None:
    _, run = host.submit(*CPU, command=(command,))
    host.plan_ssh("ok", "down", "job")
    response = host.wsl("wait", run.name)
    report = json.loads(response.stdout)
    assert (response.returncode, report["state"], report["source"]) == (code, state, "drive")
    assert [line.split()[2].split("（")[0] for line in response.stderr.splitlines() if run.name in line] == [
        "pending", "submitted", state,
    ]
    host.plan_ssh("ok")
    assert host.cli("wait", run.name)[0] == code


def test_pending_lost_and_cancelled_runs_are_told_apart(host: Host) -> None:
    _, run = host.submit(command=("true",))
    # A record that has been silent for hours is normal while its job is queued.
    record = _edit_record(run, heartbeat_at="2026-10-01T00:00:00Z")
    code, report = host.cli("wait", run.name, "--timeout", "0.0001")
    assert (code, report["reason"], report["state"]) == (124, "timeout", "pending")

    host.set_lsf(**{run.name: "EXIT"})
    code, report = host.cli("wait", run.name)
    assert (code, report["reason"], report["state"]) == (1, "lost", "lost")
    assert run.name in host.cli("cancel", run.name)[1]["run_id"]
    closed = host.status(run)
    assert (closed["state"], closed["reason"]) == ("failed", "job_lost")
    assert json.loads(host.remote_record(run).read_text()) == closed
    assert [event["state"] for event in closed["history"]] == [
        *(event["state"] for event in record["history"]), "failed",
    ]

    _, waiting = host.submit(command=("true",))
    host.set_lsf(**{run.name: "EXIT", waiting.name: "PEND"})
    code, report = host.cli("cancel", waiting.name)
    assert (code, report["state"], report["reason"]) == (0, "cancelled", "bkill")
    assert host.status(waiting)["ended_at"]
    assert host.cli("cancel", waiting.name)[1]["changed"] is False
    for ended in (run, waiting):  # LSF runs nothing after a job that it did not start.
        assert _wait_for_end(ended)["action"] == "removed"
        assert not (ended / "checkout").exists()


@pytest.mark.parametrize(("signalled", "state", "reason"), [
    ("", "failed", "job_lost"), ("SIGNAL -14 SIG_TERM_USER", "cancelled", "bkill"),
], ids=["crash", "bkill"])
def test_end_of_a_run_replaces_a_supervisor_that_was_killed(
    host: Host, signalled: str, state: str, reason: str,
) -> None:
    _, run = host.submit(*CPU, "--input", "data/test", command=("bash", "-c", (
        'ls "$TENNIS_MEIJI_IA_INPUT_DIR"; touch "$TMPDIR/small" "$TENNIS_MEIJI_IA_INPUT_DIR/large"; kill -9 $PPID')))
    host.run_job(LSB_JOBEXIT_INFO=signalled)
    record = host.status(run)
    assert (record["state"], record["reason"]) == (state, reason)
    assert "running" in [event["state"] for event in record["history"]]
    assert json.loads(host.remote_record(run).read_text()) == record
    assert (run / "record/stdout.log").read_text() == "data\n"
    assert not list((host.root.parent / "local").glob("*/*"))
    assert not (run / "checkout").exists() and not (run / "input-files").exists()


def test_unsaved_files_keep_the_worktree_until_someone_decides(host: Host, tmp_path: Path) -> None:
    (tmp_path / "older").mkdir()  # Its files keep their times when a job moves the directory.
    (tmp_path / "older/only-copy.txt").touch()
    script = 'echo found >notes.txt; ln -s notes.txt link; mv "$0" moved; mkdir __pycache__; touch __pycache__/x.pyc; exit 3'
    _, run = host.submit(*CPU, "--input", "data/test", command=("bash", "-c", script, str(tmp_path / "older")))
    assert host.run_job().returncode == 3
    assert not (run / "input-files").exists()  # Drive has them, whatever the worktree still holds.
    report = host.cli("status", run.name)[1]
    kept = {"reason": "unsaved_files", "files": 3, "examples": ["link", "moved/only-copy.txt", "notes.txt"]}
    assert "--discard-files" in report["worktree_kept"].pop("next")
    assert report["worktree_kept"] == kept
    assert "logs" in report["next"]  # The failure of the command has its own next step.
    assert host.cli("status")[1]["recent"][0]["worktree_kept"] == kept
    assert host.cli("fetch", run.name, "checkout/notes.txt", "--to", str(tmp_path / "copy"))[0] == 0
    assert (tmp_path / "copy" / run.name / "checkout/notes.txt").read_text() == "found\n"

    remove = ("cleanup", run.name, "--apply", "--discard-files")
    with (run / ".lock").open() as lock:  # The end of a run holds this lock while it removes the worktree.
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert host.cli(*remove)[1]["kept"] == [{"run_id": run.name, "action": "keep", "reason": "run_busy"}]
    assert host.cli(*remove)[1]["removed"] == [run.name]
    assert not (run / "checkout").exists()
    assert host.cli("status", run.name)[1]["worktree_kept"] is None


@pytest.mark.parametrize(("obstacle", "reason", "detail"), [
    ("drive-full", "record_not_on_drive", None), ("drive-disconnected", "check_failed", "drive_unavailable"),
])
def test_worktree_stays_until_drive_has_the_final_record(
    host: Host, obstacle: str, reason: str, detail: str | None,
) -> None:
    # Drive fails once the job has its input.
    _, run = host.submit(*CPU, "--input", "data/test", command=("touch", str(host.root.parent / obstacle)))
    assert host.run_job().returncode == 1
    assert "running" in [event["state"] for event in host.status(run)["history"]]
    assert not (run / "input-files").exists()
    kept = host.cli("status", run.name)[1]["worktree_kept"]
    assert (kept["reason"], kept.get("detail")) == (reason, detail)
    assert "cleanup" in kept["next"]
    assert (run / "checkout").is_dir()

    (host.root.parent / obstacle).unlink()
    assert host.cli("cleanup", run.name, "--apply")[1]["removed"] == [run.name]
    assert json.loads(host.remote_record(run).read_text()) == host.status(run)


@pytest.mark.parametrize("stuck", ["checkout/src", "input-files/data/test"])
def test_interrupted_removal_can_be_repeated(host: Host, stuck: str) -> None:
    run = _finish(host, "--input", "data/test", command=("chmod", "a-w", f"../{stuck}"))
    kept = host.cli("status", run.name)[1]["worktree_kept"]
    assert (kept["reason"], kept["detail"].split(":")[0]) == ("check_failed", "PermissionError")
    (run / stuck).chmod(0o755)
    assert host.cli("cleanup", run.name)[1]["removable"] == [run.name]
    assert (run / stuck).is_dir()
    assert host.cli("cleanup", run.name, "--apply")[1]["removed"] == [run.name]
    assert not (run / "checkout").exists() and not (run / "input-files").exists()
    assert run.name not in git(host.root / "checkout", "worktree", "list")


@pytest.mark.parametrize("link", [False, True], ids=["directory", "dangling-link"])
def test_inputs_without_a_worktree_can_still_be_removed(host: Host, link: bool) -> None:
    run = _finish(host, "--input", "data/test")
    assert host.cli("cleanup", "--all")[1]["counts"] == {}
    # A cleanup by a version that does not know this directory removes only the worktree.
    if link:
        (run / "input-files").symlink_to("missing")
    else:
        (run / "input-files/data").mkdir(parents=True)
    kept = host.cli("status", run.name)[1]["worktree_kept"]
    assert kept["reason"] == "inputs_left"
    assert "cleanup" in kept["next"]
    assert host.cli("cleanup", "--all")[1]["removable"] == [run.name]
    assert os.path.lexists(run / "input-files")
    assert host.cli("cleanup", "--all", "--apply")[1]["removed"] == [run.name]
    assert not os.path.lexists(run / "input-files")
    assert host.cli("status", run.name)[1]["worktree_kept"] is None
    assert host.cli("cleanup", "--all")[1]["counts"] == {}


@pytest.mark.parametrize("obstacle", ["none", "drive-disconnected"])
def test_link_in_place_of_the_inputs_goes_without_its_target(host: Host, tmp_path: Path, obstacle: str) -> None:
    (tmp_path / "kept").mkdir()
    (tmp_path / "kept/result.txt").write_text("result\n")
    script = 'rm -r "$TENNIS_MEIJI_IA_INPUT_DIR"; ln -s "$0" "$TENNIS_MEIJI_IA_INPUT_DIR"; touch "$1"'
    _, run = host.submit(*CPU, "--input", "data/test", command=(
        "bash", "-c", script, str(tmp_path / "kept"), str(host.root.parent / obstacle)))
    host.run_job()
    assert not os.path.lexists(run / "input-files")
    assert (tmp_path / "kept/result.txt").read_text() == "result\n"


def test_runs_from_before_the_inputs_moved_still_end_and_clean_up(host: Host) -> None:
    """Their own copies of the control scripts keep the inputs in the temporary directory."""
    old = {"lsf_job.py": ('inputs = self.run / INPUT_DIRECTORY\n', 'inputs = scratch / "inputs"\n'),
           "control.py": ('with suppress(OSError):\n            remove_inputs(inputs)\n', 'pass\n')}

    def submit(*command: str) -> Path:
        _, run = host.submit(*CPU, "--input", "data/test", command=command)
        for name, (new, former) in old.items():
            script = run / "control" / name
            text = script.read_text()
            assert text.count(new) == 1
            script.write_text(text.replace(new, former))
        return run

    script = 'echo "$TENNIS_MEIJI_IA_INPUT_DIR"; cat "$TENNIS_MEIJI_IA_INPUT_DIR/data/test/frame.txt"; '
    ended = submit("bash", "-c", script)
    assert host.run_job().returncode == 0
    place, content = (ended / "record/stdout.log").read_text().splitlines()
    assert (Path(place).parents[2], Path(place).parent.name) == (host.root.parent / "local", ended.name)
    assert content == "12345"
    assert not Path(place).exists() and not (ended / "checkout").exists()
    assert host.cli("status", ended.name)[1]["worktree_kept"] is None

    unsaved = submit("bash", "-c", script + "echo found >notes.txt")
    assert host.run_job().returncode == 0
    waiting = submit("true")
    host.set_lsf(**{unsaved.name: "DONE", waiting.name: "PEND"})
    assert host.cli("cancel", waiting.name)[1]["state"] == "cancelled"
    assert _wait_for_end(waiting)["action"] == "removed"
    report = host.cli("status")[1]
    assert report["counts"] == {"completed": 2, "cancelled": 1}
    assert host.cli("doctor", "--root", "root")[1]["worktrees"] == {"root": 1}
    assert host.cli("cleanup", "--all")[1]["kept"][0]["reason"] == "unsaved_files"
    assert host.cli("cleanup", unsaved.name, "--apply", "--discard-files")[1]["removed"] == [unsaved.name]
    assert not list((host.root.parent / "local").glob("*/*"))


def test_status_covers_every_root_and_never_hides_an_unreadable_record(host: Host) -> None:
    _, run = host.submit("--issue", "4899", command=("true",))
    other = host.root.parent / "other/runs" / OTHER_RUN / "record"
    other.mkdir(parents=True)
    record = {**host.status(run), "run_id": OTHER_RUN, "issue": 7, "state": "completed",
              "ended_at": "2026-10-01T13:00:00Z"}
    (other / "status.json").write_text(json.dumps(record))
    code, report = host.cli("status")
    assert code == 0
    assert report["counts"] == {"pending": 1, "completed": 1}
    assert [(item["run_id"], item["root"]) for item in report["active"]] == [(run.name, "root")]
    assert [(item["run_id"], item["root"]) for item in report["recent"]] == [(OTHER_RUN, "other")]
    assert host.cli("status", "--issue", "7")[1]["counts"] == {"completed": 1}

    (other / "status.json").write_text("{")
    code, report = host.cli("status")
    assert (code, report["ok"], report["reason"], report["unreadable"]) == (1, False, "record_unreadable", [OTHER_RUN])
    assert [item["run_id"] for item in report["active"]] == [run.name]

    host.plan_ssh("down")
    code, report = host.cli("status")
    assert (code, report["source"]) == (0, "drive")
    assert [(item["run_id"], item["state"]) for item in report["active"]] == [(run.name, "submitted")]
    code, report = host.cli("status", OTHER_RUN)
    assert (code, report["reason"], report["source"]) == (1, "run_not_found", "drive")


def test_results_are_read_and_fetched_by_run_id(host: Host, tmp_path: Path) -> None:
    script = 'mkdir "$TENNIS_MEIJI_IA_OUTPUT_DIR/a b"; echo 1 >"$TENNIS_MEIJI_IA_OUTPUT_DIR/a b/x.json"; seq 3; echo oops >&2'
    run = _finish(host, "--outputs", "outputs/test/eval/sample", command=("bash", "-c", script))
    assert host.wsl("logs", run.name, "--lines", "2", "--stream", "stdout", "--stream", "stderr").stdout.splitlines() == [
        "==> stdout.log <==", "2", "3", "==> stderr.log <==", "oops",
    ]
    code, report = host.cli("fetch", run.name, "--to", str(tmp_path / "copy"))
    assert code == 0, report
    copy = tmp_path / "copy" / run.name
    assert (copy / "result-files/a b/x.json").read_text() == "1\n"
    assert json.loads((copy / "record/status.json").read_text())["state"] == "completed"
    assert report["files"] == len([path for path in copy.rglob("*") if path.is_file()])
    code, report = host.cli("fetch", run.name, "result-files/none", "--to", str(tmp_path / "copy"))
    assert (code, report["reason"]) == (1, "fetch_failed")

    host.plan_ssh("down")
    code, report = host.cli("fetch", run.name, "--to", str(tmp_path / "drive"))
    assert (code, report["source"]) == (0, "drive"), report
    from_drive = tmp_path / "drive" / run.name
    for name in ("result-files/a b/x.json", "record/stdout.log", "record/status.json"):
        assert (from_drive / name).read_bytes() == (copy / name).read_bytes()
    code, report = host.cli("fetch", run.name, "checkout/notes.txt", "--to", str(tmp_path / "drive"))
    assert (code, report["reason"]) == (1, "not_on_drive")


def test_cleanup_keeps_whatever_cannot_be_restored(host: Host) -> None:
    unsaved, unsynced, legacy, waiting = runs = [host.submit(command=("true",))[1] for _ in range(4)]
    for run in runs[:3]:
        host.remote_record(run).write_text(json.dumps(_edit_record(run, state="completed")))
    (unsaved / "checkout/forgotten.txt").write_text("result\n")
    git(host.root / "checkout", "worktree", "move", str(legacy / "checkout"), str(legacy / "src"))
    (legacy / "src/src/__pycache__").mkdir()
    (legacy / "src/src/__pycache__/x.pyc").touch()
    _edit_record(unsynced, warnings=["changed after the last upload"])

    code, report = host.cli("cleanup", "--all")
    assert (code, report["removable"]) == (0, [legacy.name])
    assert {item["run_id"]: item["reason"] for item in report["kept"]} == {
        unsaved.name: "unsaved_files", unsynced.name: "record_not_on_drive",
    }
    assert next(item["examples"] for item in report["kept"] if "examples" in item) == ["forgotten.txt"]
    assert (legacy / "src").is_dir()  # Nothing is removed without --apply.

    code, report = host.cli("cleanup", unsaved.name, waiting.name, legacy.name, "--apply")
    assert (code, report["removed"]) == (1, [legacy.name])
    assert {item["run_id"]: item["reason"] for item in report["kept"]} == {
        unsaved.name: "unsaved_files", waiting.name: "not_finished",
    }
    assert (legacy / "record/status.json").is_file()

    # Discarding files needs explicit run IDs. An unsaved record is saved first.
    assert host.cli("cleanup", "--all", "--apply", "--discard-files")[0] == 2
    assert (unsaved / "checkout/forgotten.txt").is_file()
    discard = ("cleanup", unsaved.name, unsynced.name, "--apply", "--discard-files")
    (host.root.parent / "drive-disconnected").touch()
    assert host.cli(*discard)[1]["reason"] == "drive_unavailable"
    assert (unsaved / "checkout").is_dir() and (unsynced / "checkout").is_dir()
    (host.root.parent / "drive-disconnected").unlink()
    assert host.cli(*discard)[1]["removed"] == [unsaved.name, unsynced.name]
    assert json.loads(host.remote_record(unsynced).read_text()) == host.status(unsynced)
    listed = git(host.root / "checkout", "worktree", "list", "--porcelain")
    assert [run for run in runs if run.name in listed] == [waiting]
    assert not (unsaved / "checkout").exists() and not (legacy / "src").exists()


def test_doctor_separates_connection_root_and_environment_problems(host: Host) -> None:
    code, report = host.cli("doctor", vpn=False)
    assert (code, report["reason"]) == (1, "vpn_unavailable")
    assert report["network"] == {"dns_resolved": True, "tcp_reachable": False, "ssh_connected": False}
    assert not (host.root.parent / "ssh-calls").exists()

    code, report = host.cli("doctor", "--root", "root")
    assert (code, report["issues"], report["usable_roots"]) == (0, [], ["root"])
    assert report["disks"]["home"] == {"free_gb": 4.1, "used_gb": 1.0}
    assert report["disks"]["/hpc_share"] == {"free_gb": 9.2, "used_gb": 0.0}
    assert "somebody" not in json.dumps(report)
    assert not list(host.drive.rglob(".doctor-*"))

    environment = host.root / "checkout" / REMOTE / "env.sh"
    environment.write_text("return 1\n")
    assert host.cli("doctor", "--root", "root")[1]["issues"] == ["environment_damaged"]
    assert host.cli("doctor", "--root", "missing")[1]["issues"] == ["root_missing"]
    (host.clone / "uv.lock").write_text("newer\n")
    commit(host.clone)
    code, report = host.cli("doctor")
    assert (code, report["issues"], report["other_roots"]) == (1, ["no_usable_root"], ["root"])
    assert host.cli("doctor", "--commit", host.commit)[0] == 0


def test_bootstrap_queues_the_build_of_that_commit_once(host: Host) -> None:
    new = host.root.parent / "new"
    # The stand-in LSF never starts the build, so the second look finds no job.
    code, report = host.cli("bootstrap", "--root", "new")
    assert (code, report["reason"]) == (1, "bootstrap_failed")
    build, = host.queued
    assert build[:6] == ["-q", "cpu", "-n", "4", "-J", "tl-env-new"]
    assert host.commit in build[-1]
    assert (new / "cache/bootstrap/bootstrap.sh").read_bytes() == (REPO / REMOTE / "bootstrap.sh").read_bytes()

    (new / "cache/environment-commit").write_text(host.commit + "\n")
    (new / "cache/job-artifacts.sha256").touch()
    assert host.cli("bootstrap", "--root", "new")[0] == 0
    (host.clone / "uv.lock").write_text("newer\n")
    commit(host.clone)
    code, report = host.cli("bootstrap", "--root", "new")
    assert (code, report["reason"]) == (1, "root_in_use")
    assert len(host.queued) == 1
