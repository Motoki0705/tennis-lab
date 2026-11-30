"""Refuse an entry launch that neither tl nor an explicit dev launch prepared."""

from __future__ import annotations

import importlib
import json
import os
import sys
import time
from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Any, NoReturn

from .context import RuntimeContext, RuntimeContextError, current, require_own_launch

REFUSED = 78  # EX_CONFIG, shared with the launcher's own refusals.


def require() -> RuntimeContext:
    """Validate the launch environment before any operational import."""
    try:
        context = current()
        require_own_launch(context)
        return context
    except RuntimeContextError as exc:
        print(
            json.dumps(
                {
                    "error": "runtime_launch_refused",
                    "code": exc.code,
                    "detail": str(exc),
                }
            ),
            file=sys.stderr,
        )
        raise SystemExit(REFUSED) from exc


def run(
    module: str,
    *,
    metrics: str | None = None,
    metrics_env: str | None = None,
    started: tuple[int, float] | None = None,
) -> NoReturn:
    """Thin entries import their implementation only after the guard.

    An entry that can measure itself passes the ``metrics`` module, the
    ``metrics_env`` variable that enables it and ``started``, its first
    statement's (CLOCK_MONOTONIC ns, thread CPU seconds). Only when that
    variable is set does this read a clock: the module is then imported once
    the launch is validated, ``begin(started, marks)`` gets the end of each
    phase so far, and the implementation is imported and run through its
    ``run_on_own_stack``. Otherwise the implementation runs from this frame.
    """
    if len({metrics is None, metrics_env is None, started is None}) != 1:
        raise ValueError("run takes metrics, metrics_env and started together")
    measured = metrics_env is not None and bool(os.environ.get(metrics_env))
    if measured:
        entered = time.monotonic_ns(), time.thread_time()
    require()
    if measured:
        assert metrics is not None
        validated = time.monotonic_ns(), time.thread_time()
        recorder = importlib.import_module(metrics)
        recorder.begin(
            started, (("entry_import", *entered), ("runtime_validate", *validated))
        )
        # The recorder's frames must not move CPython's frame-stack chunk
        # boundaries under the command (see the recorder's run_on_own_stack).
        raise SystemExit(
            recorder.run_on_own_stack(_load_and_run, module, recorder.phase)
        )
    raise SystemExit(importlib.import_module(module).main())


def _load_and_run(
    module: str, phase: Callable[[str], AbstractContextManager[None]]
) -> Any:
    with phase("implementation_import"):
        implementation = importlib.import_module(module)
    return implementation.main()
