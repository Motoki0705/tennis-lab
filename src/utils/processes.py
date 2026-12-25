"""Worker processes that end together with the process that started them."""

from __future__ import annotations

import multiprocessing
import os
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from threading import Thread
from typing import Any, TypeVar

ResultT = TypeVar("ResultT")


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


class WatchedPool(ProcessPoolExecutor):
    """A process pool that notices at once when any of its workers is killed.

    The thread behind a pool watches the workers that it knew when it last began to
    wait. A submission wakes it before the new worker is registered. The death of this
    worker would then show only after another one has returned a result.
    """

    def submit(self, function: Callable[..., ResultT], /, *args: Any, **kwargs: Any) -> Future[ResultT]:
        future = super().submit(function, *args, **kwargs)
        with self._shutdown_lock:
            if self._executor_manager_thread_wakeup is not None:
                self._executor_manager_thread_wakeup.wakeup()
        return future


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
    return WatchedPool(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_initialize_worker,
        initargs=(initializer, initargs),
    )


def end_workers(pool: ProcessPoolExecutor) -> None:
    """Kill the workers of ``pool``. Leaving it would wait for the work they have begun."""
    for worker in tuple((pool._processes or {}).values()):
        if worker.is_alive():
            worker.kill()


def call_in_processes(
    function: Callable[..., ResultT], inputs: Iterable[tuple[Any, ...]]
) -> list[ResultT]:
    """Call ``function`` with every input at the same time, in as many clean interpreters.

    An interpreter whose call ends before another one has started can take its call too.
    Returns the results in the order of ``inputs``. The first error is raised at once and
    ends the other processes, whatever they are doing. So does an interruption, and the
    death of a process, which raises ``BrokenProcessPool``.
    """
    calls = list(inputs)
    with spawn_pool(len(calls)) as pool:
        futures = [pool.submit(function, *arguments) for arguments in calls]
        try:
            for future in as_completed(futures):
                future.result()
        except BaseException:
            end_workers(pool)
            raise
    return [future.result() for future in futures]
