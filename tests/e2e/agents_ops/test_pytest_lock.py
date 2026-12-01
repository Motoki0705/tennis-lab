"""Local pytest entrypoints share estimates across worktrees and detached jobs."""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path
from typing import Any

import pytest

from tests.support.agents_ops.runtime_dev import dev_command

WRAPPER = Path(__file__).resolve().parents[3] / ".agents/ops/pytest_locked.sh"
FAKE_PYTHON = r"""
import json, os, sys, time
from pathlib import Path
root = Path(os.environ["FAKE_ROOT"])
label = os.environ["FAKE_LABEL"]
with (root / "trace.jsonl").open("a") as out:
    out.write(json.dumps({"label": label, "args": sys.argv[1:], "cwd": os.getcwd()}) + "\n")
(root / (label + ".entered")).touch()
if label == "first" or os.environ.get("FAKE_HOLD") == "1":
    deadline = time.monotonic() + 10
    while not (root / "release").exists():
        if time.monotonic() > deadline:
            sys.exit(98)
        time.sleep(0.01)
sys.exit(int(os.environ.get("FAKE_EXIT", "0")))
"""


@pytest.fixture(autouse=True)
def local_capacity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    state = tmp_path / "state"
    monkeypatch.setenv("XDG_STATE_HOME", str(state))
    for name in (
        "TL_LOCAL_RESOURCE_LEASE_FD",
        "TL_REVIEW_ISOLATED_PYTEST",
        "PYTEST_ADDOPTS",
    ):
        monkeypatch.delenv(name, raising=False)
    limits = state / "tennis-lab-agents/local-resources/limits.json"
    limits.parent.mkdir(parents=True)
    limits.write_text(json.dumps({"cpu_slots": 10, "memory_mib": 24576}))
    return limits


def fake_worktree(root: Path, name: str) -> Path:
    repo = root / name
    destination = repo / ".agents/ops/pytest_locked.sh"
    destination.parent.mkdir(parents=True)
    shutil.copyfile(WRAPPER, destination)
    (destination.parent / "lib").symlink_to(
        WRAPPER.parent / "lib", target_is_directory=True
    )
    python = repo / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\n"
        f"if sys.argv[1] == '-IB': os.execv({sys.executable!r}, "
        f"[{sys.executable!r}, *sys.argv[1:]])\n" + FAKE_PYTHON
    )
    python.chmod(0o755)
    return destination


@pytest.mark.parametrize("explicit_lock", [False, True])
def test_pytest_runs_concurrently_even_when_old_lock_is_held(
    tmp_path: Path, explicit_lock: bool
) -> None:
    first_wrapper = fake_worktree(tmp_path, "worktree-a")
    second_wrapper = fake_worktree(tmp_path, "worktree-b")
    env = {k: v for k, v in os.environ.items() if k != "PYTEST_LOCK"}
    env.update(XDG_STATE_HOME=str(tmp_path / "state"), FAKE_ROOT=str(tmp_path))
    lock = tmp_path / "state/tennis-lab-agents/pytest.lock"
    if explicit_lock:
        lock = tmp_path / "campaign/pytest.lock"
        env["PYTEST_LOCK"] = str(lock)
    lock.parent.mkdir(parents=True, exist_ok=True)
    processes: list[subprocess.Popen[str]] = []
    with lock.open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            for label, wrapper in (
                ("first", first_wrapper),
                ("second", second_wrapper),
            ):
                process = subprocess.Popen(
                    ["bash", str(wrapper), f"tests/{label}.py", "-q"],
                    env={**env, "FAKE_LABEL": label},
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                processes.append(process)
                deadline = time.monotonic() + 10
                while not (tmp_path / f"{label}.entered").exists():
                    assert process.poll() is None
                    assert time.monotonic() < deadline
                    time.sleep(0.01)
            # Both entered before releasing the first test or the old host lock.
            assert processes[0].poll() is None
            (tmp_path / "release").touch()
            for process in processes:
                output, errors = process.communicate(timeout=15)
                assert process.returncode == 0, output + errors
        finally:
            (tmp_path / "release").touch()
            for pending in processes:
                if pending.poll() is None:
                    pending.kill()
                    pending.communicate(timeout=5)
    events = [
        json.loads(line) for line in (tmp_path / "trace.jsonl").read_text().splitlines()
    ]
    assert [e["label"] for e in events] == ["first", "second"]
    assert events[0]["args"] == ["-m", "pytest", "-n", "4", "tests/first.py", "-q"]
    assert events[1]["cwd"] == str(second_wrapper.parents[2])


@pytest.mark.parametrize(
    "arguments",
    [["-n", "0"], ["-n8"], ["--numprocesses=8"], ["--numprocesses", "2"]],
)
def test_worker_count_override_and_exit_status_are_preserved(
    tmp_path: Path, arguments: list[str]
) -> None:
    wrapper = fake_worktree(tmp_path, "worker")
    result = subprocess.run(
        ["bash", str(wrapper), *arguments],
        env={
            **os.environ,
            "PYTEST_LOCK": "obsolete-relative.lock",
            "FAKE_ROOT": str(tmp_path),
            "FAKE_LABEL": "ended",
            "FAKE_EXIT": "7",
        },
        capture_output=True,
        check=False,
        timeout=10,
    )
    assert result.returncode == 7, result.stderr
    event = json.loads((tmp_path / "trace.jsonl").read_text())
    assert event["args"] == ["-m", "pytest", *arguments]
    assert not (wrapper.parents[2] / "obsolete-relative.lock").exists()


def test_missing_worktree_python_is_reported(tmp_path: Path) -> None:
    wrapper = fake_worktree(tmp_path, "worker")
    (wrapper.parents[2] / ".venv/bin/python").unlink()
    result = subprocess.run(
        ["bash", str(wrapper)], capture_output=True, check=False, timeout=10
    )
    assert result.returncode == 2
    assert b"repository .venv/bin/python is missing" in result.stderr


def test_auto_workers_are_bounded_by_the_memory_budget(
    tmp_path: Path, local_capacity: Path
) -> None:
    local_capacity.write_text('{"cpu_slots": 10, "memory_mib": 7168}')
    wrapper = fake_worktree(tmp_path, "worker")
    result = subprocess.run(
        ["bash", str(wrapper), "--numprocesses=auto", "--maxprocesses", "6"],
        env={**os.environ, "FAKE_ROOT": str(tmp_path), "FAKE_LABEL": "ended"},
        capture_output=True,
        check=False,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    event = json.loads((tmp_path / "trace.jsonl").read_text())
    assert event["args"][-1] == "--maxprocesses=3"


def test_isolated_review_shim_retains_the_pinned_argv(
    tmp_path: Path, local_capacity: Path
) -> None:
    local_capacity.write_text("this shim has its own cgroup")
    wrapper = fake_worktree(tmp_path, "isolated-review")
    (wrapper.parent / "lib").unlink()
    result = subprocess.run(
        ["bash", str(wrapper), "tests/safe.py::test_sample", "-q"],
        env={
            **os.environ,
            "TL_REVIEW_ISOLATED_PYTEST": "1",
            "FAKE_ROOT": str(tmp_path),
            "FAKE_LABEL": "ended",
        },
        capture_output=True,
        check=False,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    event = json.loads((tmp_path / "trace.jsonl").read_text())
    assert event["args"] == [
        "-m",
        "pytest",
        "-n",
        "4",
        "tests/safe.py::test_sample",
        "-q",
    ]


def _wait_for(path: Path) -> None:
    deadline = time.monotonic() + 10
    while not path.exists():
        assert time.monotonic() < deadline, path
        time.sleep(0.01)


def _local_job(env: dict[str, str], *arguments: str) -> dict[str, Any]:
    result = subprocess.run(
        dev_command("parent-local-jobs", *arguments),
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    payload: dict[str, Any] = json.loads(result.stdout)
    return payload


@pytest.mark.parametrize(
    ("budget", "dimension", "limit"),
    [
        ({"cpu_slots": 10, "memory_mib": 32768}, "cpu_slots", "10"),
        ({"cpu_slots": 16, "memory_mib": 24576}, "memory_mib", "24576"),
    ],
)
def test_foreground_and_detached_pytest_share_capacity_and_report_waits(
    tmp_path: Path,
    local_capacity: Path,
    budget: dict[str, int],
    dimension: str,
    limit: str,
) -> None:
    local_capacity.write_text(json.dumps(budget))
    wrappers = [fake_worktree(tmp_path, f"worktree-{i}") for i in range(3)]
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    systemd = bin_dir / "systemd-run"
    systemd.write_text(
        f"#!{sys.executable}\n"
        "import os, socket, subprocess, sys, tempfile\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "with tempfile.TemporaryDirectory(prefix='resource-notify-') as short:\n"
        "    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as ready:\n"
        "        address = str(Path(short) / 'ready.sock')\n"
        "        ready.bind(address)\n"
        "        ready.settimeout(5)\n"
        "        for flag in args[:args.index('--')]:\n"
        "            if flag.startswith('--setenv='):\n"
        "                key, _, value = flag.removeprefix('--setenv=').partition('=')\n"
        "                if value: os.environ[key] = value\n"
        "        os.environ['NOTIFY_SOCKET'] = address\n"
        "        subprocess.Popen(args[args.index('--') + 1:], start_new_session=True,\n"
        "                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
        "        assert ready.recv(1024) == b'READY=1'\n"
    )
    systemd.chmod(0o755)
    jobs_root = tmp_path / "detached-jobs"
    env = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "PARENT_LOCAL_JOBS_DIR": str(jobs_root),
        "FAKE_ROOT": str(tmp_path),
        "FAKE_HOLD": "1",
    }
    foreground = subprocess.Popen(
        ["bash", str(wrappers[0]), "-n8"],
        env={**env, "FAKE_LABEL": "first"},
        start_new_session=True,
    )
    started: list[dict[str, Any]] = []
    try:
        _wait_for(tmp_path / "first.entered")
        direct = [
            str(wrappers[1].parents[2] / ".venv/bin/python"),
            "-m",
            "pytest",
            "-n",
            "4",
        ]
        nested = ["bash", str(wrappers[2]), "--numprocesses=4"]
        for label, command in (("second", direct), ("third", nested)):
            result = _local_job(
                {**env, "FAKE_LABEL": label}, "start", "--name", label, "--", *command
            )
            started.append(result)
            job_dir = jobs_root / result["job_id"]
            # The runner writes the reason to the job record before its log.
            deadline = time.monotonic() + 5
            log = job_dir / "output.log"
            while "waiting for local resources" not in log.read_text():
                assert time.monotonic() < deadline
                time.sleep(0.01)
            observed = _local_job(env, "status", result["job_id"])
            assert observed["runner_alive"] is True
            assert observed["state"] == "waiting_resources"
            resources = observed["resources"]
            assert resources["request"] == {"cpu_slots": 4, "memory_mib": 9216}
            expected = (
                "8 reserved + 4 requested"
                if dimension == "cpu_slots"
                else "17408 reserved + 9216 requested"
            )
            assert resources["wait_reasons"] == {
                dimension: f"{expected} > {limit} limit"
            }
            assert (
                json.loads((job_dir / "running.json").read_text())["resources"]
                == resources
            )
            assert not (tmp_path / f"{label}.entered").exists()

        # The original foreground command owns the lease after exec. Even a
        # hard kill reclaims it, and the remaining jobs can use the pool together.
        foreground.kill()
        assert foreground.wait(timeout=5) == -signal.SIGKILL
        for label in ("second", "third"):
            _wait_for(tmp_path / f"{label}.entered")
        for result in started:
            status = _local_job(env, "status", result["job_id"])
            assert status["state"] == "running"
            assert status["resources"]["wait_seconds"] > 0
        (tmp_path / "release").touch()
        for result in started:
            _wait_for(jobs_root / result["job_id"] / "completion.json")
            status = _local_job(env, "status", result["job_id"])
            assert status["state"] == "done"
            assert dimension in status["resources"]["wait_reasons"]
    finally:
        (tmp_path / "release").touch()
        if foreground.poll() is None:
            foreground.kill()
            foreground.wait(timeout=5)
        for result in started:
            job_dir = jobs_root / result["job_id"]
            if not (job_dir / "completion.json").exists():
                pid = json.loads((job_dir / "running.json").read_text())["runner_pid"]
                with suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGTERM)
                _wait_for(job_dir / "completion.json")
