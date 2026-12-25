"""Worker processes end with their owner and with the first error."""

from __future__ import annotations

import multiprocessing
import os
import signal
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from src.utils.processes import exit_with_parent, run_side_by_side, spawn_pool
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
    results = run_side_by_side(_meet, [(path, paths) for path in paths])
    assert [name for name, _ in results] == ["c", "a", "b"]
    assert len({os.getpid(), *(pid for _, pid in results)}) == 4


def _fail_beside(path: Path, reason: str | None) -> None:
    if reason is None:
        _work_for_long(path)
    wait_until(path.exists, seconds=60)
    raise ValueError(reason)


def test_the_first_error_ends_the_other_processes(tmp_path: Path) -> None:
    path = tmp_path / "worker"
    with time_limit(60), pytest.raises(ValueError, match="broken input"):
        run_side_by_side(_fail_beside, [(path, None), (path, "broken input")])
    assert not running(int(path.read_text()))
