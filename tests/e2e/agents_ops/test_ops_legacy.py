"""``tl ops legacy`` finds ops code still running outside ``tl``, from /proc.

Real processes stand in for an old entry, a path launch, an old Claude session
and the launches that are not legacy. Other processes of the host may also be
listed, so the checks look only at the ones each test started.
"""

from __future__ import annotations

import importlib
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

import pytest

from tests.support.agents_ops.runtime_dev import UNMANAGED, dev_command

OPS = Path(__file__).resolve().parents[3] / ".agents/ops"
if str(OPS) not in sys.path:
    sys.path.insert(0, str(OPS))
legacy = importlib.import_module("ops_control.legacy")

SLEEP = "import time; time.sleep(60)\n"


@pytest.mark.parametrize(
    ("argv", "main"),
    [
        (["python", "-m", "cleanup", "status"], ("module", "cleanup")),
        (
            ["python", "-P", "-B", "-m", "lib.research_run"],
            ("module", "lib.research_run"),
        ),
        (["python", "-Bm", "cleanup"], ("module", "cleanup")),
        (["python", "-mcleanup"], ("module", "cleanup")),
        (
            ["python", "-X", "dev", "-W", "error", "-m", "git_sync"],
            ("module", "git_sync"),
        ),
        (["python", "-u", "job.py", "-m", "x"], ("script", "job.py")),
        (["python", "--", "-job.py"], ("script", "-job.py")),
        (["python", "-c", "import cleanup"], None),
        (["python", "-Ic", "import cleanup"], None),
        (["python"], None),
        (["python", "-"], None),
    ],
)
def test_python_command_lines_name_what_they_run(
    argv: list[str], main: tuple[str, str] | None
) -> None:
    assert legacy.python_main(argv) == main


def test_entry_packages_are_detected_only_outside_tl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = tmp_path / "runtime"
    old = tmp_path / "old/.agents/ops"
    frozen = runtime / "generations/000001-0123456789ab/.agents/ops"
    argv = ["python", "-m", "lib.local_jobs"]
    found = [
        legacy.Process(1, argv, tmp_path, {"PYTHONPATH": str(old)}, "python"),
        legacy.Process(2, ["python", "-m", "git_sync.sync"], old, {}, "python"),
        legacy.Process(3, argv, old, {"TL_RUNTIME_ROOT": str(tmp_path)}, "python"),
        legacy.Process(4, argv, frozen, {}, "python"),
        legacy.Process(5, argv, tmp_path, {}, "python"),
        legacy.Process(6, ["python", "-m", "git_syncing"], old, {}, "python"),
        # Packages without a tl entry are no longer reported.
        legacy.Process(7, ["python", "-m", "parent.local_jobs"], old, {}, "python"),
    ]
    monkeypatch.setattr(legacy, "processes", lambda: (found, []))
    monkeypatch.setattr(legacy.os, "getpid", lambda: 99)
    report = legacy.report(runtime, ["lib.local_jobs", "git_sync.sync"])
    assert report["outcome"] == "legacy_found"
    assert [row["pid"] for row in report["processes"]] == [1, 2]


def _execed(pid: int, command: list[str], name: str | None) -> bool:
    if name is not None:
        return Path(f"/proc/{pid}/comm").read_text().strip() == name
    argv = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    return argv[0] == os.fsencode(command[0])


def _ended(command: list[str], process: subprocess.Popen[bytes], when: str) -> str:
    assert process.stderr is not None
    # Not blocking: a child of the process may still hold the pipe open.
    os.set_blocking(process.stderr.fileno(), False)
    output = process.stderr.read() or b""
    return (
        f"{command[0]} ended with {process.returncode} {when}: "
        f"{output.decode(errors='replace')}"
    )


@contextmanager
def started(
    command: list[str], *, cwd: Path, env: dict[str, str], name: str | None = None
) -> Iterator[subprocess.Popen[bytes]]:
    """Run ``command`` until the block ends, once /proc shows it.

    A process that names itself (``name``, its ``comm``) is ready once it has
    that name; any other once its ``argv[0]`` is the command's.
    """
    # A session of its own, so its children end with it.
    process = subprocess.Popen(
        command,
        cwd=cwd,
        env={**env, UNMANAGED: "1"},
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        # Wait for the exec, so /proc shows the command and its environment.
        deadline = time.monotonic() + 120
        while True:
            if process.poll() is not None:
                pytest.fail(_ended(command, process, "before it ran"))
            if _execed(process.pid, command, name):
                break
            assert time.monotonic() < deadline, f"{command[0]} did not start in 120 s"
            time.sleep(0.01)
        try:
            yield process
        except BaseException as exc:
            if process.poll() is not None:
                exc.add_note(_ended(command, process, "while the test used it"))
            raise
        # The checks saw a process that was running all along.
        if process.poll() is not None:
            pytest.fail(_ended(command, process, "while the test used it"))
    finally:
        # An ended process may have left no member in its group.
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        assert process.stdin is not None and process.stderr is not None
        process.stdin.close()
        process.stderr.close()


def test_started_fails_at_once_when_the_command_ends_before_it_runs(
    tmp_path: Path,
) -> None:
    # As a multi-call binary that refuses the name it was started under.
    refusing = [
        sys.executable,
        "-c",
        "import sys; sys.stderr.write('refused'); sys.exit(3)",
    ]
    began = time.monotonic()
    with (
        pytest.raises(
            pytest.fail.Exception, match="ended with 3 before it ran: refused"
        ),
        started(refusing, cwd=tmp_path, env=dict(os.environ), name="claude"),
    ):
        pass
    assert time.monotonic() - began < 5


def _clean_env() -> dict[str, str]:
    return {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("TL_RUNTIME_")
        and name not in {"TL_REPO_ROOT", "PYTHONPATH"}
    }


def test_old_entries_are_listed_and_tl_launches_are_not(tmp_path: Path) -> None:
    old = tmp_path / "old-worktree/.agents/ops"
    generation = tmp_path / "runtime/generations/000001-0123456789ab/.agents/ops"
    for tree in (old, generation):
        (tree / "cleanup").mkdir(parents=True)
        (tree / "cleanup/__init__.py").write_text("")
        (tree / "cleanup/sleeper.py").write_text(SLEEP)
        (tree / "lib").mkdir()
        (tree / "lib/old_job.py").write_text(SLEEP)
        (tree / "lib/d_capacity.py").write_text(SLEEP)
    (old / "helper_only.py").write_text(SLEEP)
    env = _clean_env()
    python = sys.executable
    with (
        # The old Python entry: a module of an ops package on PYTHONPATH.
        started(
            [python, "-m", "cleanup.sleeper"],
            cwd=tmp_path,
            env={**env, "PYTHONPATH": str(old)},
        ) as module,
        # An old relative launch from the checkout (PYTHONPATH=.agents/ops).
        started(
            [python, "-m", "cleanup.sleeper"],
            cwd=old.parents[1],
            env={**env, "PYTHONPATH": ".agents/ops"},
        ) as relative,
        # A file of the old tree started by path (an old hook or service).
        started([python, str(old / "lib/old_job.py")], cwd=tmp_path, env=env) as script,
        # Not legacy: tl set TL_RUNTIME_ROOT, ...
        started(
            [python, "-m", "cleanup.sleeper"],
            cwd=tmp_path,
            env={**env, "PYTHONPATH": str(old), "TL_RUNTIME_ROOT": str(old.parents[1])},
        ) as launched,
        # ... frozen generation code, ...
        started(
            [python, "-m", "cleanup.sleeper"],
            cwd=tmp_path,
            env={**env, "PYTHONPATH": str(generation)},
        ) as frozen,
        started(
            [python, str(generation / "lib/old_job.py")], cwd=tmp_path, env=env
        ) as frozen_hook,
        # ... the training queue's helper, and a module outside the ops packages.
        started(
            [python, str(old / "lib/d_capacity.py")], cwd=tmp_path, env=env
        ) as helper,
        started(
            [python, "-m", "helper_only"],
            cwd=tmp_path,
            env={**env, "PYTHONPATH": str(old)},
        ) as other,
    ):
        found, _ = legacy.processes()
        rows = {
            row["pid"]: row
            for row in legacy.legacy_processes(
                found, tmp_path / "runtime/generations", {"cleanup", "lib"}
            )
        }
        assert rows[module.pid]["ops_trees"] == [str(old)]
        assert rows[relative.pid]["ops_trees"] == [str(old)]
        assert rows[script.pid]["ops_trees"] == [str(old / "lib/old_job.py")]
        for process in (launched, frozen, frozen_hook, helper, other):
            assert process.pid not in rows


def _git(*args: str | Path) -> None:
    subprocess.run(
        ["git", *map(str, args)], check=True, capture_output=True, timeout=120
    )


def test_cli_reports_legacy_and_exits_nonzero(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git("-C", repo, "init", "-q")
    old = tmp_path / "old/.agents/ops"
    (old / "cleanup").mkdir(parents=True)
    (old / "cleanup/__init__.py").write_text("")
    (old / "cleanup/sleeper.py").write_text(SLEEP)
    env = _clean_env()
    with started(
        [sys.executable, "-m", "cleanup.sleeper"],
        cwd=tmp_path,
        env={**env, "PYTHONPATH": str(old)},
    ) as process:
        result = subprocess.run(
            dev_command("ops", "legacy"),
            cwd=repo,
            capture_output=True,
            text=True,
            timeout=120,
        )
    assert result.returncode == 1, result.stderr
    report = json.loads(result.stdout)
    assert report["outcome"] == "legacy_found"
    assert process.pid in {row["pid"] for row in report["processes"]}
    assert isinstance(report["unreadable_processes"], list)
    refused = subprocess.run(
        dev_command("ops", "legacy", "cleanup"),
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert refused.returncode == 2 and "legacy takes no target" in refused.stderr
