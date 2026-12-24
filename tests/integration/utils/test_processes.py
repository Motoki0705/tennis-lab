"""A killed owner must not leave its pool workers behind."""

from __future__ import annotations

import multiprocessing
import os
import signal
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from src.utils.processes import exit_with_parent, spawn_pool
from tests.support.process_end import running, wait_until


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
