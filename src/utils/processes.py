"""Worker processes that end together with the process that started them."""

from __future__ import annotations

import multiprocessing
import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from threading import Thread
from typing import Any


def exit_with_parent() -> None:
    """End this worker process as soon as the process that started it is gone.

    A parent that is killed cannot close its pool, and the workers would wait
    for their next task forever. Call this from the initializer of a pool.
    """
    parent = multiprocessing.parent_process()
    if parent is None:
        raise RuntimeError("exit_with_parent() needs a process started by multiprocessing")

    def watch(sentinel: Any) -> None:
        sentinel.join()
        os._exit(1)

    Thread(target=watch, args=(parent,), name="exit-with-parent", daemon=True).start()


def _initialize_worker(initializer: Callable[..., object] | None, initargs: tuple[Any, ...]) -> None:
    exit_with_parent()
    if initializer is not None:
        initializer(*initargs)


def spawn_pool(
    workers: int,
    *,
    initializer: Callable[..., object] | None = None,
    initargs: tuple[Any, ...] = (),
) -> ProcessPoolExecutor:
    """Create a pool of clean interpreters that end when this process does.

    Spawning is safe after this process has initialized CUDA or started native
    threads. A fork could inherit their locks without the owners and deadlock.
    """
    return ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_initialize_worker,
        initargs=(initializer, initargs),
    )
