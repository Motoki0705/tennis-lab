"""Worker processes end with their owner, with the first error and with an interruption."""

from __future__ import annotations

import multiprocessing
import os
import pickle
import signal
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from threading import Thread, get_ident
from typing import Any

import pytest

from src.utils import processes
from src.utils.processes import (
    ProcessDied,
    call_in_processes,
    exit_with_parent,
    spawn_pool,
)
from tests.support.process_end import running, wait_until
from tests.support.time_limit import time_limit


def _publish_pid(path: Path, pid: int) -> None:
    partial = path.with_suffix(".partial")
    partial.write_text(str(pid))
    partial.rename(path)


def _work_for_long(path: Path) -> None:
    _publish_pid(path, os.getpid())
    time.sleep(120)


def _own_busy_worker(path: Path) -> None:
    with spawn_pool(1) as pool:
        pool.submit(_work_for_long, path).result()


def _own_idle_worker(path: Path) -> None:
    with spawn_pool(1) as pool:
        _publish_pid(path, pool.submit(os.getpid).result())
        time.sleep(120)


@pytest.mark.parametrize("own_worker", [_own_busy_worker, _own_idle_worker])
def test_worker_ends_when_its_owner_is_killed(tmp_path: Path, own_worker: Callable[[Path], None]) -> None:
    path = tmp_path / "worker"
    owner = multiprocessing.get_context("spawn").Process(target=own_worker, args=(path,))
    owner.start()
    worker = None
    try:
        wait_until(path.exists, seconds=60)
        worker = int(path.read_text())
        assert running(worker)
        owner.kill()
        wait_until(lambda: not running(worker), seconds=15)
    finally:
        owner.kill()
        owner.join(10)
        if worker is not None and running(worker):
            os.kill(worker, signal.SIGKILL)


def test_main_process_has_no_parent_to_follow() -> None:
    with pytest.raises(RuntimeError, match="started by multiprocessing"):
        exit_with_parent()


def _meet(path: Path, others: list[Path]) -> tuple[str, int]:
    _publish_pid(path, os.getpid())
    wait_until(lambda: all(other.exists() for other in others), seconds=60)
    return path.name, os.getpid()


def test_all_inputs_are_computed_at_the_same_time(tmp_path: Path) -> None:
    paths = [tmp_path / name for name in ("c", "a", "b")]
    results = call_in_processes(_meet, [(path, paths) for path in paths])
    assert [name for name, _ in results] == ["c", "a", "b"]
    assert len({os.getpid(), *(pid for _, pid in results)}) == 4


def _die_beside(path: Path, others: list[Path]) -> None:
    _meet(path, others)
    if path.name == "killed":
        os.kill(os.getpid(), signal.SIGKILL)
    if path.name == "gone":
        os._exit(3)
    time.sleep(120)


@pytest.mark.parametrize(
    ("end", "exit_code", "reason"), [("killed", -9, "Killed"), ("gone", 3, "exit code 3")]
)
def test_a_process_that_dies_is_noticed_while_the_others_work(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    end: str,
    exit_code: int,
    reason: str,
) -> None:
    start = ProcessPoolExecutor._spawn_process  # type: ignore[attr-defined]

    def start_late(pool: ProcessPoolExecutor) -> None:
        time.sleep(0.5)  # The pool waits again before it knows this process.
        start(pool)

    def look_late(*sentinels: Any, **options: Any) -> list[Any]:
        time.sleep(0.5)  # The pool has ended the working process by then.
        return look(*sentinels, **options)

    look = processes.wait
    monkeypatch.setattr(processes, "wait", look_late)
    monkeypatch.setattr(ProcessPoolExecutor, "_spawn_process", start_late)
    paths = [tmp_path / name for name in ("working", end)]
    with time_limit(60), pytest.raises(ProcessDied, match=reason) as died:
        call_in_processes(_die_beside, [(path, paths) for path in paths])
    assert died.value.exit_code == exit_code
    # The caller can be a process itself, whose errors travel to another one.
    assert str(pickle.loads(pickle.dumps(died.value))) == str(died.value)
    assert not running(int((tmp_path / "working").read_text()))


def _fail_beside(path: Path, reason: str) -> None:
    if not reason:
        _work_for_long(path)
    wait_until(path.exists, seconds=60)
    raise ValueError(reason)


def _interrupt_beside(path: Path, thread: int) -> None:
    while not path.exists():
        time.sleep(0.05)
    signal.pthread_kill(thread, signal.SIGINT)


@pytest.mark.parametrize("reasons", [("", "broken input"), ("",)], ids=["error", "interruption"])
def test_the_other_processes_end_at_once(tmp_path: Path, reasons: tuple[str, ...]) -> None:
    path = tmp_path / "worker"
    interrupted = len(reasons) == 1
    if interrupted:
        Thread(target=_interrupt_beside, args=(path, get_ident()), daemon=True).start()
    try:
        with (
            time_limit(60),
            pytest.raises(KeyboardInterrupt if interrupted else ValueError),
        ):
            call_in_processes(_fail_beside, [(path, reason) for reason in reasons])
        assert not running(int(path.read_text()))
    finally:
        if path.exists() and running(worker := int(path.read_text())):
            os.kill(worker, signal.SIGKILL)
