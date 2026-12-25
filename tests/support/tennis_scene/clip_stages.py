"""Clip stages without worker processes."""

from __future__ import annotations

import pickle
from collections.abc import Callable
from typing import Any


class CallingThreadPool:
    """Take the place of ``CpuPool`` where a test replaces a stage.

    Another process would import the real stage instead of the replacement.
    Arguments and results still travel as they do between processes.
    """

    def __init__(self, workers: int, *, threads: int) -> None:
        assert (workers, threads) >= (1, 1)
        self._running: set[tuple[str, str]] = set()

    def start_server(self) -> None:
        pass

    def call(
        self, key: tuple[str, str], function: Callable[..., Any], *arguments: Any
    ) -> Any:
        self._running.add(key)
        try:
            return _sent(function(*_sent(arguments)))
        finally:
            self._running.remove(key)

    def close(self, *, abort: bool) -> None:
        assert not self._running, f"Closing the pool (abort={abort}) kills running clips"


def _sent(value: Any) -> Any:
    return pickle.loads(pickle.dumps(value))
