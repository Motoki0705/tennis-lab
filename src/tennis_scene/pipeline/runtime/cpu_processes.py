"""Startup and cancellation shared by the two levels of CPU worker processes."""

from __future__ import annotations

import os
import signal
from collections.abc import Iterator
from contextlib import contextmanager
from threading import Lock, current_thread, main_thread

CPU_WORKER_THREADS = 2
STARTUP_SIGNALS = (signal.SIGINT, signal.SIGTERM)
_SPAWN_LOCK = Lock()


@contextmanager
def cpu_spawn_environment(threads: int) -> Iterator[None]:
    """Limit child imports and defer interruption until the process is tracked."""
    env = dict.fromkeys(("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"), str(threads))
    env["CUDA_VISIBLE_DEVICES"] = ""
    previous_mask = signal.pthread_sigmask(signal.SIG_BLOCK, STARTUP_SIGNALS)
    try:
        with _SPAWN_LOCK:
            original = {name: os.environ.get(name) for name in env}
            os.environ.update(env)
            try:
                yield
            finally:
                for name, value in original.items():
                    if value is None:
                        os.environ.pop(name, None)
                    else:
                        os.environ[name] = value
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)


@contextmanager
def finish_interrupt_cleanup(*, terminate: bool = False) -> Iterator[None]:
    """Suppress repeated shutdown signals while stopping and reaping workers."""
    if current_thread() is not main_thread():
        yield
        return
    signals = STARTUP_SIGNALS if terminate else (signal.SIGINT,)
    previous = {signum: signal.signal(signum, signal.SIG_IGN) for signum in signals}
    try:
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
