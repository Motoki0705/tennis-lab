"""What the training queue accepts, and when it starts or refuses a job."""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
from pathlib import Path

import pytest

from tests.support.d_capacity import fake_d_drive as fake_d_drive
from tests.support.training_queue import (
    DAY_NS,
    END_NS,
    QUEUE_SCRIPT,
    ROOT,
    add_job,
    commit_queue_runtime,
    drain,
    git,
    make_repository,
    outcome,
    pending,
    queue_env,
    run_queue,
    serve,
    shim,
    wait_for,
)

HEADER = "#!/usr/bin/env bash\n# name: {name}\n# resource: all\n"


@pytest.fixture(autouse=True)
def _isolate_capacity_probe(fake_d_drive: Path) -> None:
    pass


@pytest.fixture
def queue(tmp_path: Path) -> Path:
    return tmp_path / "queue"


@pytest.fixture
def lock(tmp_path: Path) -> Path:
    return tmp_path / "gpu.lock"


# --- the job's directory -----------------------------------------------------


def test_job_of_a_removed_worktree_never_runs_the_code_of_another_checkout(
    tmp_path: Path, queue: Path, lock: Path
) -> None:
    """The worker runs in the main checkout, where the same command also works."""
    main = make_repository(tmp_path / "main")
    git(main, "worktree", "add", "-q", "-b", "topic", str(tmp_path / "topic"))
    worktree = tmp_path / "topic"
    (worktree / "code.txt").write_text("topic\n")
    command = "cat code.txt > ran.txt"
    job = add_job(queue, lock, command, cwd=worktree, name="topic", resource="all")
    # Job files of the previous version run on after a failed cd.
    legacy = f"{END_NS}_1_legacy.job"
    (queue / "jobs" / legacy).write_text(
        HEADER.format(name="legacy") + f"cd {worktree}\n{command}\n"
    )
    git(main, "worktree", "remove", "--force", str(worktree))
    with serve(queue, lock, cwd=main) as worker:
        out, err = worker.communicate(timeout=120)
    assert worker.returncode == 0, (out, err)
    for name in (job, legacy):
        assert outcome(queue, name) == (
            "failed",
            97,
            f"not started: its directory is missing: {worktree}",
        )
    assert not (main / "ran.txt").exists()
    assert not (queue / "repro" / job[:-4]).exists()


def test_directory_removed_after_the_check_still_prevents_the_run(
    tmp_path: Path, queue: Path, lock: Path
) -> None:
    worktree, ready = tmp_path / "topic", tmp_path / "ready"
    worktree.mkdir()
    release = tmp_path / "release"
    os.mkfifo(release)
    job = f"{END_NS}_1_legacy.job"
    run_queue(queue, lock, "status", cwd=tmp_path)
    (queue / "jobs" / job).write_text(
        HEADER.format(name="legacy") + f"cd {worktree}\ntouch ran.txt\n"
    )
    worker = serve(
        queue,
        lock,
        cwd=tmp_path,
        extra_env={
            "TRAINING_QUEUE_TEST_POST_MOVE_READY_FILE": str(ready),
            "TRAINING_QUEUE_TEST_POST_MOVE_BARRIER_FIFO": str(release),
        },
    )
    with worker:
        wait_for(ready.exists)
        worktree.rmdir()
        release.write_text("go\n")
        worker.communicate(timeout=120)
    assert outcome(queue, job)[:2] == ("failed", 97)
    assert not (tmp_path / "ran.txt").exists()


def test_directories_with_shell_characters_are_recognized(
    tmp_path: Path, queue: Path, lock: Path
) -> None:
    # printf %q writes the second one, with control characters, as $'...'.
    names = ("a space, quote'\"s, $HOME `x` $(y) \\ [z]*?;&|<> 日本", "tab\tnew\nline ' \\")
    kept, removed = {}, {}
    for index, name in enumerate(names):
        directory = tmp_path / name
        directory.mkdir()
        kept[name] = add_job(
            queue, lock, "touch ran", cwd=directory, name="path", resource="all"
        )
        # A job file of the previous version relies on the worker's check alone.
        text = (queue / "jobs" / kept[name]).read_text()
        cd = next(line for line in text.splitlines() if line.startswith("cd "))
        legacy = re.sub(r" \|\| \{.*", "", cd)
        removed[name] = f"{END_NS + index}_1_legacy.job"
        (queue / "jobs" / removed[name]).write_text(
            HEADER.format(name="legacy")
            + legacy.replace(str(tmp_path), str(tmp_path / "removed"))
            + "\ntouch ran\n"
        )
    drain(queue, lock)
    for name in names:
        assert outcome(queue, kept[name]) == ("done", 0, None)
        assert (tmp_path / name / "ran").exists()
        state, code, reason = outcome(queue, removed[name])
        assert (state, code) == ("failed", 97)
        assert reason is not None and reason.startswith("not started: its directory")


def test_first_command_of_a_handwritten_job_is_run_only_by_the_job(
    tmp_path: Path, queue: Path, lock: Path
) -> None:
    run_queue(queue, lock, "status", cwd=tmp_path)
    count = tmp_path / "count"
    jobs = {
        f"{END_NS}_1_substitution.job": f"cd $(echo x >> {count}; echo /)\npwd\n",
        f"{END_NS}_2_no-directory.job": f"echo x >> {count}\n",
    }
    for job, body in jobs.items():
        (queue / "jobs" / job).write_text(HEADER.format(name="manual") + body)
    drain(queue, lock)
    assert [outcome(queue, job) for job in jobs] == [("done", 0, None)] * 2
    assert count.read_text() == "x\n" * 2


# --- the record of the run ---------------------------------------------------


@pytest.mark.parametrize("damage", ["no-commit", "broken-link", "occupied"])
def test_job_that_cannot_be_recorded_does_not_start(
    tmp_path: Path, queue: Path, lock: Path, damage: str
) -> None:
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    job = add_job(queue, lock, "touch ran", cwd=checkout, name="record", resource="all")
    if damage == "no-commit":
        git(checkout, "init", "-q")
    elif damage == "broken-link":
        # A pruned worktree: this is not the same as a directory without Git.
        (checkout / ".git").write_text(f"gitdir: {tmp_path}/gone\n")
    else:
        (queue / "repro" / job[:-4]).write_text("")
    drain(queue, lock)
    state, code, reason = outcome(queue, job)
    assert (state, code) == ("failed", 97)
    assert reason is not None
    assert reason.startswith("not started: cannot record the run: ")
    assert not (checkout / "ran").exists()


def test_job_outside_git_runs_and_says_so_in_its_record(
    tmp_path: Path, queue: Path, lock: Path
) -> None:
    job = add_job(queue, lock, "touch ran", cwd=tmp_path, name="plain", resource="all")
    drain(queue, lock)
    assert outcome(queue, job) == ("done", 0, None)
    assert (tmp_path / "ran").exists()
    run = json.loads((queue / "repro" / job[:-4] / "run.json").read_bytes())
    assert (run["commit"], run["cwd"]) == ("", str(tmp_path))


# --- registration ------------------------------------------------------------


@pytest.mark.parametrize(
    "command", ["if true; then echo", "echo 'open", "for x in a b do echo $x; done"]
)
def test_syntax_error_is_refused_and_leaves_the_key_free(
    tmp_path: Path, queue: Path, lock: Path, command: str
) -> None:
    key = ("--idempotency-key", "attempt")
    refused = run_queue(queue, lock, "add", command, *key, cwd=tmp_path, check=False)
    assert refused.returncode == 2
    assert "the command has a syntax error; nothing was queued" in refused.stderr
    assert refused.stdout == "" and not pending(queue)
    run_queue(queue, lock, "add", "echo fixed", *key, cwd=tmp_path)
    assert len(pending(queue)) == 1


def test_valid_unusual_syntax_is_accepted(
    tmp_path: Path, queue: Path, lock: Path
) -> None:
    command = (
        "shopt -s extglob\n"
        "cat <<'EOF' > out\nif (unbalanced\nEOF\n"
        "[[ abc == @(abc|def) ]] && diff <(echo a) <(echo a) && echo ok >> out"
    )
    job = add_job(queue, lock, command, cwd=tmp_path, name="syntax", resource="all")
    drain(queue, lock)
    assert outcome(queue, job) == ("done", 0, None)
    assert (tmp_path / "out").read_text() == "if (unbalanced\nok\n"


def test_preflight_runs_here_without_a_gpu_and_only_for_new_jobs(
    tmp_path: Path, queue: Path, lock: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("CALLER", "environment")
    checks = tmp_path / "checks"
    check = f'echo "$PWD|$CALLER|[$CUDA_VISIBLE_DEVICES]" >> {checks}; echo noise'
    arguments = ("add", "true", "--preflight", check, "--idempotency-key", "once")
    results = [run_queue(queue, lock, *arguments, cwd=tmp_path) for _ in range(2)]
    assert checks.read_text() == f"{tmp_path}|environment|[]\n"
    assert results[0].stdout == results[1].stdout
    assert re.fullmatch(r"queued: \S+\.job\n", results[0].stdout)
    assert "noise" not in results[0].stderr
    # The check is no part of the job, so it may change between attempts.
    changed = run_queue(queue, lock, *arguments[:2], *arguments[4:], cwd=tmp_path)
    assert changed.stdout == results[0].stdout


def test_failed_or_slow_preflight_queues_nothing(
    tmp_path: Path, queue: Path, lock: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TRAINING_QUEUE_PREFLIGHT_SECONDS", "1")
    for check, detail in (
        ("echo missing override >&2; exit 4", "exit code 4"),
        # timeout(1) reports its own limit as 124.
        ("read -r _ < " + str(tmp_path / "never"), "exit code 124, limit 1s"),
    ):
        if "never" in check:
            os.mkfifo(tmp_path / "never")
        failed = run_queue(
            queue,
            lock,
            *("add", "true", "--idempotency-key", "attempt", "--preflight", check),
            cwd=tmp_path,
            check=False,
        )
        assert failed.returncode == 1 and failed.stdout == ""
        assert detail in failed.stderr and "nothing was queued" in failed.stderr
        assert ("missing override" in failed.stderr) == ("missing" in check)
        assert not pending(queue)
    run_queue(
        queue, lock, "add", "true", "--idempotency-key", "attempt", cwd=tmp_path
    )
    assert len(pending(queue)) == 1


# --- unattended queues and the default queue ---------------------------------


@pytest.mark.parametrize("worker", ["stopped", "reused-pid", "stopping", "running"])
def test_add_tells_when_no_worker_will_start_the_job(
    tmp_path: Path, queue: Path, lock: Path, worker: str
) -> None:
    run_queue(queue, lock, "status", cwd=tmp_path)
    if worker != "stopped":
        # This process stands in for a worker. A restarted host can also give
        # the PID of an old worker to an unrelated process.
        start = Path(f"/proc/{os.getpid()}/stat").read_text().rsplit(")", 1)[1].split()[19]
        pid = str(os.getpid())
        (queue / "worker.pid").write_text(pid)
        (queue / "control/worker.protocol").write_text(f"{pid} reverse-name-v1\n")
        (queue / "control/worker.admission").write_text(
            json.dumps(
                dict(
                    pid=pid,
                    start_time="1" if worker == "reused-pid" else start,
                    timing_version=1,
                    phase="ready",
                    gpu_lock_file=str(lock),
                )
            )
        )
    if worker == "stopping":
        (queue / "stop").touch()
    added = run_queue(queue, lock, "add", "true", cwd=tmp_path)
    assert re.fullmatch(r"queued: \S+\.job\n", added.stdout)
    status = run_queue(queue, lock, "status", cwd=tmp_path)
    for text in (added.stderr, status.stderr):
        assert ("the queue worker is stopped" in text) == (
            worker in ("stopped", "reused-pid")
        )
        assert ("the queue worker is stopping" in text) == (worker == "stopping")
        assert ("start --idle-timeout" in text) == (worker in ("stopped", "reused-pid"))


def test_worktrees_share_the_queue_of_the_main_checkout(tmp_path: Path) -> None:
    """Without TRAINING_QUEUE_DIR, and with the start command that add prints."""
    main = make_repository(tmp_path / "main repo")
    script = commit_queue_runtime(main).relative_to(main)
    worktree = main / ".claude/worktrees/topic"
    git(main, "worktree", "add", "-q", "-b", "topic", str(worktree))
    outside = tmp_path / "outside"
    outside.mkdir()
    environment = queue_env(main / ".training_queue", tmp_path / "gpu.lock")
    del environment["TRAINING_QUEUE_DIR"]

    def run(
        directory: Path, checkout: Path, *arguments: str
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(checkout / script), *arguments],
            cwd=directory,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )

    for directory, checkout in ((outside, main), (outside, worktree), (main, ROOT)):
        refused = run(directory, checkout, "add", "true")
        assert refused.returncode == 2, refused.stderr
        assert "set TRAINING_QUEUE_DIR" in refused.stderr
    assert not (main / ".training_queue").exists()
    assert list(outside.iterdir()) == []

    (worktree / "deep").mkdir()
    added = [
        run(directory, checkout, "add", "cat code.txt", "--name", f"job{index}")
        for index, (directory, checkout) in enumerate(
            ((main, main), (worktree, worktree), (worktree, main))
        )
    ]
    assert [result.returncode for result in added] == [0, 0, 0]
    assert len(pending(main / ".training_queue")) == 3
    assert not (worktree / ".training_queue").exists()

    # The worker must survive the removal of the worktree that asked for it.
    command = re.search(r"Start one with: (.+)$", added[1].stderr, re.M)
    assert command is not None
    words = shlex.split(command[1])
    assert words[:2] == ["bash", str(main / script)]
    started = subprocess.run(
        [*words[:-1], "0"],
        cwd=worktree / "deep",
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert started.returncode == 0, started.stderr
    wait_for(lambda: not pending(main / ".training_queue"))
    wait_for(lambda: not (main / ".training_queue/worker.pid").exists())
    assert len(list((main / ".training_queue/done").glob("*.job"))) == 3


def test_relative_queue_directory_is_the_callers(tmp_path: Path, lock: Path) -> None:
    caller, other = tmp_path / "caller", tmp_path / "other"
    caller.mkdir()
    other.mkdir()
    environment = queue_env(tmp_path / "unused", lock)
    environment["TRAINING_QUEUE_DIR"] = "state/queue"
    command = "cd " + shlex.quote(str(other)) + ' && echo "$TRAINING_QUEUE_DIR" > seen'
    for arguments in (("add", command), ("serve", "--idle-timeout", "0")):
        subprocess.run(
            ["bash", str(QUEUE_SCRIPT), *arguments],
            cwd=caller,
            env=environment,
            check=True,
            capture_output=True,
        )
    # Queue commands inside a job reach the same queue from any directory.
    assert (other / "seen").read_text() == f"{caller}/state/queue\n"
    assert not (other / "state").exists()


# --- prerequisites -----------------------------------------------------------


def after(*jobs: str) -> list[str]:
    return [word for job in jobs for word in ("--after", job)]


def add_after(
    queue: Path, lock: Path, name: str, *jobs: str, now_ns: int | None = None
) -> str:
    result = run_queue(
        queue,
        lock,
        *("add", f"echo {name} >> order", "--name", name, *after(*jobs)),
        cwd=queue.parent,
        now_ns=now_ns,
    )
    return result.stdout.strip().removeprefix("queued: ")


def test_dependent_jobs_run_only_after_success(
    tmp_path: Path, queue: Path, lock: Path
) -> None:
    good = add_after(queue, lock, "good")
    bad = add_job(queue, lock, "exit 3", cwd=tmp_path, name="bad", resource="all")
    # A clock that was set back must not reorder a job before its prerequisite.
    both = add_after(queue, lock, "both", good, bad, now_ns=END_NS - DAY_NS)
    chained = add_after(queue, lock, "chained", both)
    follows = add_after(queue, lock, "follows", good)
    independent = add_after(queue, lock, "independent")
    log = drain(queue, lock)
    assert (tmp_path / "order").read_text().split() == ["good", "follows", "independent"]
    assert [outcome(queue, job)[0] for job in (good, follows, independent)] == ["done"] * 3
    assert outcome(queue, both) == (
        "cancelled",
        None,
        f"not started: prerequisite {bad}: failed",
    )
    assert outcome(queue, chained) == (
        "cancelled",
        None,
        f"not started: prerequisite {both}: cancelled",
    )
    assert f"cancelled, not started: {both}" in log
    run = json.loads((queue / "repro" / follows[:-4] / "run.json").read_bytes())
    assert run["after"] == [good]


def test_dependent_job_waits_for_a_running_job_without_blocking_its_gpu(
    tmp_path: Path, queue: Path, lock: Path
) -> None:
    release = tmp_path / "release"
    os.mkfifo(release)
    first = add_job(
        queue, lock, f"read -r _ < {release}", cwd=tmp_path, name="first", resource="half"
    )
    second = add_after(queue, lock, "second", first)
    state = queue / "state" / f"{second[:-4]}.state"
    with serve(queue, lock, cwd=tmp_path) as worker:
        wait_for(lambda: state.exists() and "wait=dependency" in state.read_text())
        assert (queue / "running" / first).exists() and second in pending(queue)
        listing = run_queue(queue, lock, "list", cwd=tmp_path).stdout
        assert f"{second} resource=all slot=- " in listing
        release.write_text("go\n")
        worker.communicate(timeout=120)
    assert outcome(queue, second)[0] == "done"


def test_prerequisite_that_lost_its_worker_releases_the_queue(
    tmp_path: Path, queue: Path, lock: Path
) -> None:
    """After a host restart nobody will ever end the job that was running."""
    lost = add_after(queue, lock, "lost")
    dependent = add_after(queue, lock, "dependent", lost)
    independent = add_after(queue, lock, "independent")
    (queue / "jobs" / lost).rename(queue / "running" / lost)
    (queue / "state" / f"{lost[:-4]}.state").write_text(
        "state=running\nresource=all\nslot=all\npid=999999999\npgid=999999999\nwait=none\n"
    )
    drain(queue, lock)
    assert outcome(queue, dependent) == (
        "cancelled",
        None,
        f"not started: prerequisite {lost}: the job lost its owner and workload",
    )
    assert outcome(queue, independent)[0] == "done"
    assert (tmp_path / "order").read_text() == "independent\n"


def test_waiting_dependent_job_can_be_cancelled(
    tmp_path: Path, queue: Path, lock: Path
) -> None:
    release = tmp_path / "release"
    os.mkfifo(release)
    first = add_job(
        queue, lock, f"read -r _ < {release}", cwd=tmp_path, name="first", resource="all"
    )
    second = add_after(queue, lock, "second", first)
    state = queue / "state" / f"{second[:-4]}.state"
    with serve(queue, lock, cwd=tmp_path) as worker:
        wait_for(lambda: state.exists() and "wait=dependency" in state.read_text())
        run_queue(queue, lock, "cancel", second, cwd=tmp_path)
        release.write_text("go\n")
        worker.communicate(timeout=120)
    assert outcome(queue, first)[0] == "done"
    assert outcome(queue, second)[0] == "cancelled"
    assert not (tmp_path / "order").exists()


def test_after_accepts_only_jobs_that_can_still_succeed(
    tmp_path: Path, queue: Path, lock: Path
) -> None:
    failed = add_job(queue, lock, "exit 3", cwd=tmp_path, name="bad", resource="all")
    done = add_after(queue, lock, "good")
    drain(queue, lock)
    cancelled = add_after(queue, lock, "cancelled")
    run_queue(queue, lock, "cancel", cancelled, cwd=tmp_path)
    for job, reason in (
        (failed, "failed"),
        (cancelled, "cancelled"),
        ("1790000000000000000_1_unknown.job", "neither an active job"),
        ("../jobs/x.job", "requires a published job filename"),
        (done[:-4], "requires a published job filename"),
    ):
        refused = run_queue(
            queue, lock, "add", "true", *after(job), cwd=tmp_path, check=False
        )
        assert refused.returncode == 2 and reason in refused.stderr
        assert not pending(queue)
    key = ("--idempotency-key", "keyed")
    first = run_queue(queue, lock, "add", "true", *key, *after(done), cwd=tmp_path)
    again = run_queue(queue, lock, "add", "true", *key, *after(done), cwd=tmp_path)
    assert again.stdout == first.stdout
    changed = run_queue(queue, lock, "add", "true", *key, cwd=tmp_path, check=False)
    assert "different request" in changed.stderr
    assert len(pending(queue)) == 1


def test_worker_without_after_support_still_refuses_an_unmet_prerequisite(
    tmp_path: Path, queue: Path, lock: Path
) -> None:
    """An old worker ignores the header; the job itself then checks again."""
    first = add_job(queue, lock, "exit 3", cwd=tmp_path, name="first", resource="all")
    second = add_after(queue, lock, "second", first)
    job = queue / "jobs" / second
    job.write_text(re.sub(r"^# after: .*\n", "", job.read_text(), flags=re.M))
    drain(queue, lock)
    assert outcome(queue, second) == (
        "failed",
        97,
        f"not started: cannot record the run: prerequisite has not succeeded: {first}",
    )
    assert not (tmp_path / "order").exists()


# --- waiting costs next to nothing -------------------------------------------


def test_wrapper_called_by_an_older_worker_finds_the_queue(
    tmp_path: Path, lock: Path
) -> None:
    """Such a worker keeps its queue below its own directory and does not say so."""
    queue = tmp_path / ".training_queue"
    job = add_job(queue, lock, "true", cwd=tmp_path, name="old", resource="all")
    environment = queue_env(queue, lock)
    del environment["TRAINING_QUEUE_DIR"]
    subprocess.run(
        ["bash", str(QUEUE_SCRIPT), "__run-job", job, str(lock), "explicit"],
        cwd=tmp_path,
        env=environment,
        check=True,
        capture_output=True,
        timeout=120,
    )
    assert outcome(queue, job) == ("done", 0, None)


def test_waiting_worker_only_sleeps_ever_longer(
    tmp_path: Path, queue: Path, lock: Path
) -> None:
    """Python and lock probes at every poll once cost most of a CPU core."""
    calls, release = tmp_path / "calls", tmp_path / "release"
    os.mkfifo(release)
    tools = tmp_path / "bin"
    for tool in ("python3", "sleep", "flock", "ps"):
        # Record the requested pauses, but do not spend them.
        arguments = "0.01" if tool == "sleep" else '"$@"'
        shim(tools, tool, f'echo "{tool} $*" >> {calls}\nexec {tool} {arguments}')
    job = add_job(
        queue, lock, f"read -r _ < {release}", cwd=tmp_path, name="long", resource="all"
    )
    path = f"{tools}:{os.environ['PATH']}"
    with serve(queue, lock, cwd=tmp_path, extra_env={"PATH": path}) as worker:

        def quiet_calls() -> list[str]:
            """The calls since the job began, once the worker has settled."""
            lines = calls.read_text().splitlines() if calls.exists() else []
            return lines[-30:]

        wait_for(lambda: quiet_calls() == ["sleep 1.000"] * 30)
        # A new job is still noticed at the next look.
        add_job(queue, lock, "true", cwd=tmp_path, name="next", resource="all")
        wait_for(lambda: any("order" in call for call in quiet_calls()))
        release.write_text("go\n")
        worker.communicate(timeout=120)
    assert outcome(queue, job)[0] == "done"
    pauses = [
        float(line.split()[1])
        for line in calls.read_text().splitlines()
        if line.startswith("sleep ")
    ]
    assert max(pauses) <= 1.0


def test_job_added_while_the_worker_leaves_is_not_forgotten(
    tmp_path: Path, queue: Path, lock: Path
) -> None:
    ready, release = tmp_path / "ready", tmp_path / "release"
    os.mkfifo(release)
    worker = serve(
        queue,
        lock,
        cwd=tmp_path,
        extra_env={
            "TRAINING_QUEUE_TEST_IDLE_EXIT_READY_FILE": str(ready),
            "TRAINING_QUEUE_TEST_IDLE_EXIT_BARRIER_FIFO": str(release),
        },
    )
    with worker:
        wait_for(ready.exists)
        # The worker has decided to leave, but still counts as running.
        added = run_queue(queue, lock, "add", "true", cwd=tmp_path)
        assert "warning" not in added.stderr
        release.write_text("go\n")
        out, err = worker.communicate(timeout=120)
    assert worker.returncode == 0, (out, err)
    assert outcome(queue, added.stdout.split()[1])[0] == "done"
    assert not (queue / "worker.pid").exists()


def test_unusable_lock_namespace_is_the_recorded_reason(
    tmp_path: Path, queue: Path, lock: Path
) -> None:
    job = add_job(queue, lock, "true", cwd=tmp_path, name="lock", resource="all")
    lock.mkdir()
    drain(queue, lock)
    assert outcome(queue, job) == (
        "failed",
        97,
        "not started: the GPU lock namespace is unavailable",
    )


def test_job_whose_wrapper_fails_is_retried_and_reported_once(
    tmp_path: Path, queue: Path, lock: Path
) -> None:
    """The job is still queued then, and must not be lost or flood the log."""
    job = add_job(queue, lock, "true", cwd=tmp_path, name="retry", resource="all")
    attempts, tools = tmp_path / "attempts", tmp_path / "bin"
    shim(tools, "sleep", "exec sleep 0.01")
    # The first three attempts meet a file system without working locks.
    shim(
        tools,
        "flock",
        f'if [[ "$*" == "-w 0.5 -x "* ]]; then echo >> {attempts}; exit 71; fi\n'
        f'[ "$(wc -l < {attempts})" -ge 3 ] || [[ "$*" != "-n -x "* ]] || exit 1\n'
        'exec flock "$@"',
    )
    attempts.touch()
    log = drain(queue, lock, PATH=f"{tools}:{os.environ['PATH']}")
    assert outcome(queue, job) == ("done", 0, None)
    assert attempts.read_text() == "\n" * 3
    assert log.count("could not start") == 1


def test_resident_service_starts_a_worker_and_knows_how_it_stops(
    tmp_path: Path, queue: Path, lock: Path
) -> None:
    unit = ROOT / ".agents/ops/training_queue/systemd/tennis-lab-gpu-queue.service"
    text = unit.read_text().replace("%h/projects/tennis-lab", str(ROOT))
    settings = dict(
        line.split("=", 1)
        for line in text.replace("%h", str(Path.home())).splitlines()
        if "=" in line and not line.startswith("#")
    )
    with subprocess.Popen(
        shlex.split(settings["ExecStart"]),
        cwd=settings["WorkingDirectory"],
        env={**queue_env(queue, lock), "PATH": settings["Environment"][len("PATH=") :]},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ) as service:
        job = add_job(queue, lock, "true", cwd=tmp_path, name="first", resource="all")
        wait_for(lambda: (queue / "done" / job).exists())
        # The queue is empty now; the service stays for the next job.
        status = run_queue(queue, lock, "status", cwd=tmp_path).stdout
        assert f"worker: RUNNING (PID {service.pid})" in status
        service.terminate()
        service.communicate(timeout=120)
    # Otherwise systemd would report an ordinary stop as a failure.
    assert str(service.returncode) == settings["SuccessExitStatus"]
