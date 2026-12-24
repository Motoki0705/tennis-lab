"""Local pytest entrypoints share estimates across worktrees and detached jobs."""

from __future__ import annotations

import fcntl
import importlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, suppress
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
if lease_fd := os.environ.get("TL_LOCAL_RESOURCE_LEASE_FD"):
    os.fstat(int(lease_fd))
with (root / "trace.jsonl").open("a") as out:
    out.write(json.dumps({"label": label, "args": sys.argv[1:], "cwd": os.getcwd(), "pid": os.getpid()}) + "\n")
if label == "orphan":
    import subprocess
    pid = int(subprocess.check_output([
        sys.executable, "-c",
        "import os; pid = os.fork(); os._exit(19) if pid == 0 else print(pid)",
    ]))
    deadline = time.monotonic() + 3
    while Path(f"/proc/{pid}").exists():
        if time.monotonic() >= deadline:
            sys.exit(97)
        time.sleep(0.01)
(root / (label + ".entered")).touch()
if label == "first" or os.environ.get("FAKE_HOLD") == "1":
    deadline = time.monotonic() + 120
    while not (root / "release").exists():
        if time.monotonic() > deadline:
            sys.exit(98)
        time.sleep(0.01)
sys.exit(int(os.environ.get("FAKE_EXIT", "0")))
"""


@pytest.fixture(autouse=True)
def local_capacity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    pool = tmp_path / "resource-pool"
    monkeypatch.setenv("TL_LOCAL_RESOURCE_TEST_DIR", str(pool))
    for name in (
        "TL_LOCAL_RESOURCE_LEASE_FD",
        "PYTEST_ADDOPTS",
        "PYTEST_XDIST_AUTO_NUM_WORKERS",
    ):
        monkeypatch.delenv(name, raising=False)
    limits = pool / "limits.json"
    limits.parent.mkdir(parents=True)
    limits.write_text(json.dumps({"cpu_slots": 10, "memory_mib": 24576}))
    return limits


def copy_wrapper(root: Path, name: str) -> Path:
    repo = root / name
    destination = repo / ".agents/ops/pytest_locked.sh"
    destination.parent.mkdir(parents=True)
    shutil.copyfile(WRAPPER, destination)
    (destination.parent / "lib").symlink_to(
        WRAPPER.parent / "lib", target_is_directory=True
    )
    return destination


def fake_worktree(root: Path, name: str) -> Path:
    destination = copy_wrapper(root, name)
    python = destination.parents[2] / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\n"
        f"if sys.argv[1] == '-IB': os.execv({sys.executable!r}, "
        f"[{sys.executable!r}, *sys.argv[1:]])\n" + FAKE_PYTHON
    )
    python.chmod(0o755)
    return destination


def test_foreground_reaps_orphans_before_pytest_exits(tmp_path: Path) -> None:
    wrapper = fake_worktree(tmp_path, "orphan")
    result = subprocess.run(
        ["bash", str(wrapper), "-n", "0"],
        env={
            **os.environ,
            "FAKE_ROOT": str(tmp_path),
            "FAKE_LABEL": "orphan",
            "FAKE_EXIT": "7",
        },
        timeout=120,
    )
    # The adopted child's exit 19 must not replace the controller's exit 7.
    assert result.returncode == 7
    assert (tmp_path / "orphan.entered").exists()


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
                deadline = time.monotonic() + 120
                while not (tmp_path / f"{label}.entered").exists():
                    assert process.poll() is None
                    assert time.monotonic() < deadline
                    time.sleep(0.01)
            # Both entered before releasing the first test or the old host lock.
            assert processes[0].poll() is None
            (tmp_path / "release").touch()
            for process in processes:
                output, errors = process.communicate(timeout=120)
                assert process.returncode == 0, output + errors
        finally:
            (tmp_path / "release").touch()
            for pending in processes:
                if pending.poll() is None:
                    pending.kill()
                    pending.communicate(timeout=120)
    events = [
        json.loads(line) for line in (tmp_path / "trace.jsonl").read_text().splitlines()
    ]
    assert [e["label"] for e in events] == ["first", "second"]
    assert events[0]["args"] == ["-m", "pytest", "tests/first.py", "-q", "-n", "4"]
    assert events[1]["cwd"] == str(second_wrapper.parents[2])


@pytest.mark.parametrize(
    ("arguments", "count"),
    [
        (["-n", "0"], "0"),
        (["-n8"], "8"),
        (["--numprocesses=8"], "8"),
        (["--numprocesses", "2"], "2"),
    ],
)
def test_worker_count_override_and_exit_status_are_preserved(
    tmp_path: Path, arguments: list[str], count: str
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
        timeout=120,
    )
    assert result.returncode == 7, result.stderr
    event = json.loads((tmp_path / "trace.jsonl").read_text())
    assert event["args"][: len(arguments) + 2] == ["-m", "pytest", *arguments]
    assert event["args"][-2:] == ["-n", count]
    assert not (wrapper.parents[2] / "obsolete-relative.lock").exists()


@pytest.mark.parametrize("inherited", [False, True], ids=["foreground", "local-job"])
def test_pytest_failure_cannot_be_reported_as_resource_contention(
    tmp_path: Path,
    local_capacity: Path,
    monkeypatch: pytest.MonkeyPatch,
    inherited: bool,
) -> None:
    wrapper = fake_worktree(tmp_path, "worker")
    local_capacity.write_text('{"cpu_slots": 1, "memory_mib": 3072}')
    env = {
        **os.environ,
        "FAKE_ROOT": str(tmp_path),
        "FAKE_LABEL": "ended",
        "FAKE_EXIT": "75",
    }
    with ExitStack() as held:
        fds: tuple[int, ...] = ()
        if inherited:
            monkeypatch.syspath_prepend(str(WRAPPER.parent))
            resources = importlib.import_module("lib.local_resources")
            fd = held.enter_context(
                resources.reserve(resources.Resources(1, 3072), pytest.fail)
            )
            env["TL_LOCAL_RESOURCE_LEASE_FD"] = str(fd)
            fds = (fd,)
        result = subprocess.run(
            ["bash", str(wrapper), "--no-resource-wait", "-n", "0"],
            env=env,
            pass_fds=fds,
            capture_output=True,
            check=False,
            text=True,
            timeout=120,
        )
    assert result.returncode == 1
    assert "pytest failed with exit code 75" in result.stderr
    assert (tmp_path / "ended.entered").exists()


def test_missing_worktree_python_is_reported(tmp_path: Path) -> None:
    wrapper = fake_worktree(tmp_path, "worker")
    (wrapper.parents[2] / ".venv/bin/python").unlink()
    result = subprocess.run(
        ["bash", str(wrapper)], capture_output=True, check=False, timeout=120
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
        env={
            **os.environ,
            "FAKE_ROOT": str(tmp_path),
            "FAKE_LABEL": "ended",
            "PYTEST_XDIST_AUTO_NUM_WORKERS": "6",
        },
        capture_output=True,
        check=False,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    event = json.loads((tmp_path / "trace.jsonl").read_text())
    assert event["args"][-2:] == ["-n", "3"]


def _wait_for(path: Path, timeout: float = 120) -> None:
    deadline = time.monotonic() + timeout
    while not path.exists():
        assert time.monotonic() < deadline, path
        time.sleep(0.01)


def _wait_for_resource_reason(job_dir: Path) -> None:
    log = job_dir / "output.log"
    deadline = time.monotonic() + 120
    while "waiting for local resources" not in log.read_text():
        assert not (job_dir / "completion.json").exists(), log.read_text()
        assert time.monotonic() < deadline
        time.sleep(0.01)


def _local_job(env: dict[str, str], *arguments: str) -> dict[str, Any]:
    result = subprocess.run(
        dev_command("local-jobs", *arguments),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    payload: dict[str, Any] = json.loads(result.stdout)
    return payload


@pytest.fixture
def detached_jobs(tmp_path: Path, local_capacity: Path) -> tuple[Path, dict[str, str]]:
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
        "TL_LOCAL_JOBS_DIR": str(jobs_root),
        "XDG_STATE_HOME": str(tmp_path / "detached-state"),
        "FAKE_ROOT": str(tmp_path),
    }
    return jobs_root, env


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
    detached_jobs: tuple[Path, dict[str, str]],
    budget: dict[str, int],
    dimension: str,
    limit: str,
) -> None:
    local_capacity.write_text(json.dumps(budget))
    wrappers = [fake_worktree(tmp_path, f"worktree-{i}") for i in range(3)]
    jobs_root, detached_env = detached_jobs
    env = {**detached_env, "FAKE_HOLD": "1"}
    foreground = subprocess.Popen(
        ["bash", str(wrappers[0]), "-n8"],
        env={
            **env,
            "FAKE_LABEL": "first",
            "XDG_STATE_HOME": str(tmp_path / "foreground-state"),
        },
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
            _wait_for_resource_reason(job_dir)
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

        first = json.loads((tmp_path / "trace.jsonl").read_text())
        os.kill(first["pid"], signal.SIGKILL)
        assert foreground.wait(timeout=120) == 128 + signal.SIGKILL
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
            foreground.terminate()
            foreground.wait(timeout=120)
        for result in started:
            job_dir = jobs_root / result["job_id"]
            if not (job_dir / "completion.json").exists():
                pid = json.loads((job_dir / "running.json").read_text())["runner_pid"]
                with suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGTERM)
                _wait_for(job_dir / "completion.json")


def test_detached_applies_the_frozen_count_in_an_old_worktree(
    tmp_path: Path, local_capacity: Path, detached_jobs: tuple[Path, dict[str, str]]
) -> None:
    local_capacity.write_text('{"cpu_slots": 2, "memory_mib": 5120}')
    old_wrapper = fake_worktree(tmp_path, "old")
    # The previous wrapper defaulted to four unless it saw an explicit count.
    old_wrapper.write_text(
        "#!/bin/bash\n"
        "workers=(-n 4)\n"
        'for arg in "$@"; do\n'
        '    case "$arg" in -n*|--numprocesses|--numprocesses=*) workers=();; esac\n'
        "done\n"
        'exec .venv/bin/python -m pytest "${workers[@]}" "$@"\n'
    )
    jobs_root, env = detached_jobs
    result = _local_job(
        {**env, "FAKE_LABEL": "old"},
        "start",
        "--name",
        "old",
        "--cwd",
        str(old_wrapper.parents[2]),
        "--",
        "bash",
        ".agents/ops/pytest_locked.sh",
    )
    _wait_for(jobs_root / result["job_id"] / "completion.json")
    status = _local_job(env, "status", result["job_id"])
    assert status["state"] == "done", status["log_excerpt"]
    assert status["resources"]["request"] == {"cpu_slots": 2, "memory_mib": 5120}
    trace = json.loads((tmp_path / "trace.jsonl").read_text())
    assert trace["args"] == ["-m", "pytest", "-n", "2"]


def test_prepush_admission_and_handoff_with_seven_reserved_slots(
    local_capacity: Path,
    detached_jobs: tuple[Path, dict[str, str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(WRAPPER.parent))
    resources = importlib.import_module("lib.local_resources")
    local_capacity.write_text('{"cpu_slots": 8, "memory_mib": 32768}')
    jobs_root, env = detached_jobs
    checkout = WRAPPER.parents[2]
    command = [
        sys.executable,
        "-m",
        "scripts.ci_metrics.prepush",
        ".pre-commit-config.yaml",
    ]
    start = ["start", "--cwd", str(checkout), "--name"]
    expected_request = {"cpu_slots": 1, "memory_mib": 3072}

    with resources.reserve(resources.Resources(7, 7168), pytest.fail):
        fast = _local_job(env, *start, "free-slot", "--", *command)["job_id"]
        _wait_for(jobs_root / fast / "completion.json", timeout=60)
        completed = _local_job(env, "status", fast)
        assert completed["state"] == "done", completed["log_excerpt"]
        assert "Pre-push pytest exited 0" in completed["log_excerpt"]
        assert completed["resources"]["request"] == expected_request
        assert completed["resources"]["wait_seconds"] == 0

        with resources.reserve(resources.Resources(1, 1024), pytest.fail):
            foreground = subprocess.run(
                [*command, "--no-resource-wait"],
                cwd=checkout,
                env=env,
                capture_output=True,
                check=False,
                text=True,
                timeout=120,
            )
            assert foreground.returncode == 75, foreground.stderr
            assert "Pre-push pytest did not start" in foreground.stdout
            busy = _local_job(env, *start, "full-pool", "--", *command)["job_id"]
            _wait_for_resource_reason(jobs_root / busy)
            waiting = _local_job(env, "status", busy)
            assert waiting["state"] == "waiting_resources"
            assert waiting["resources"]["request"] == expected_request
            assert waiting["resources"]["wait_reasons"] == {
                "cpu_slots": "8 reserved + 1 requested > 8 limit"
            }
        _wait_for(jobs_root / busy / "completion.json", timeout=60)
        completed = _local_job(env, "status", busy)
        assert completed["state"] == "done", completed["log_excerpt"]
        assert "Pre-push pytest exited 0" in completed["log_excerpt"]
        assert completed["resources"]["wait_seconds"] > 0


def test_xdist_worker_keeps_capacity_after_controller_sigkill(
    tmp_path: Path, local_capacity: Path, detached_jobs: tuple[Path, dict[str, str]]
) -> None:
    local_capacity.write_text('{"cpu_slots": 1, "memory_mib": 3072}')
    wrapper = copy_wrapper(tmp_path, "xdist")
    repo = wrapper.parents[2]
    (repo / ".venv").symlink_to(
        Path(sys.executable).parent.parent, target_is_directory=True
    )
    (repo / "conftest.py").write_text(
        "import os\nfrom pathlib import Path\n"
        "def pytest_sessionstart(session):\n"
        "    if not hasattr(session.config, 'workerinput'):\n"
        "        Path('controller').write_text(str(os.getpid()))\n"
    )
    workload = repo / "test_hold.py"
    workload.write_text(
        "import os, socket\n"
        "def test_hold():\n"
        "    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as channel:\n"
        "        channel.connect(os.environ['TEST_XDIST_GATE'])\n"
        "        channel.sendall(str(os.getpid()).encode())\n"
        "        assert channel.recv(1) == b'R'\n"
    )
    contender = fake_worktree(tmp_path, "contender")
    jobs_root, env = detached_jobs
    with (
        tempfile.TemporaryDirectory(prefix="xdist-gate-") as short,
        socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as gate,
    ):
        address = str(Path(short) / "gate.sock")
        gate.bind(address)
        gate.listen(1)
        gate.settimeout(120)
        first = subprocess.Popen(
            ["bash", str(wrapper), "-p", "xdist.plugin", "-qn1", str(workload)],
            env={
                **env,
                "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
                "TEST_XDIST_GATE": address,
            },
        )
        try:
            channel, _ = gate.accept()
            with channel:
                channel.settimeout(120)
                worker = int(channel.recv(32))
                # Stop the real execnet worker so controller EOF or TERM cannot
                # race with the check that the slot is still held.
                os.kill(worker, signal.SIGSTOP)
                try:
                    os.kill(int((repo / "controller").read_text()), signal.SIGKILL)
                    started = _local_job(
                        {**env, "FAKE_LABEL": "contender"},
                        "start",
                        "--name",
                        "contender",
                        "--",
                        "bash",
                        str(contender),
                        "-n1",
                    )
                    _wait_for_resource_reason(jobs_root / started["job_id"])
                    status = _local_job(env, "status", started["job_id"])
                    assert status["state"] == "waiting_resources"
                    assert not (tmp_path / "contender.entered").exists()
                    stat = Path(f"/proc/{worker}/stat").read_text()
                    assert stat.rsplit(")", 1)[1].split()[0] == "T"
                finally:
                    os.kill(worker, signal.SIGCONT)
                with suppress(BrokenPipeError, ConnectionResetError):
                    channel.sendall(b"R")
            assert first.wait(timeout=120) == 128 + signal.SIGKILL
            assert not Path(f"/proc/{worker}").exists()
            _wait_for(jobs_root / started["job_id"] / "completion.json")
            assert _local_job(env, "status", started["job_id"])["state"] == "done"
        finally:
            if first.poll() is None:
                first.terminate()
                first.wait(timeout=120)
