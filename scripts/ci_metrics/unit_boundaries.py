"""Runtime boundaries for the CPU Unit command only."""

from __future__ import annotations

import os
import socket
import subprocess
from collections.abc import Iterator
from multiprocessing.process import BaseProcess

import pytest


@pytest.fixture(scope="session", autouse=True)  # type: ignore[untyped-decorator]
def cpu_unit_boundaries() -> Iterator[None]:
    # Install after collection, inside each executing worker. In particular,
    # xdist itself needs to start processes before the suite begins.
    from pytorch_lightning import Trainer

    def forbid(target: object, name: str, operation: str) -> None:
        def rejected(*args: object, **kwargs: object) -> None:
            pytest.fail(
                f"CPU Unit cannot execute {operation}. "
                "Isolate the local decision or use Integration/E2E.",
                pytrace=False,
            )

        patch.setattr(target, name, rejected)

    with pytest.MonkeyPatch.context() as patch:
        forbid(subprocess.Popen, "__init__", "subprocess.Popen")
        forbid(BaseProcess, "start", "multiprocessing.Process.start")
        forbid(os, "fork", "os.fork")
        for method in ("bind", "connect", "connect_ex", "listen"):
            forbid(socket.socket, method, f"socket.{method}")
        for method in ("fit", "validate", "test"):
            forbid(Trainer, method, f"Trainer.{method}")
        yield
