from __future__ import annotations

import importlib
import os
import select
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / ".agents/ops"))
opsproc: Any = importlib.import_module("lib.opsproc")


def test_pidfd_libc_fallback_signals_and_waits_for_child(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delattr(os, "pidfd_open", raising=False)
    monkeypatch.delattr(signal, "pidfd_send_signal", raising=False)
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    descriptor: int | None = None
    try:
        descriptor = opsproc.pidfd_open(child.pid)
        opsproc.pidfd_send_signal(descriptor, signal.SIGTERM)
        assert select.select([descriptor], [], [], 5)[0] == [descriptor]
        assert child.wait(timeout=120) == -signal.SIGTERM
    finally:
        if descriptor is not None:
            os.close(descriptor)
        if child.poll() is None:
            child.kill()
            child.wait(timeout=120)


def test_pidfd_open_raises_process_lookup_for_missing_pid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delattr(os, "pidfd_open", raising=False)
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    pid = child.pid
    child.wait(timeout=120)
    with pytest.raises(ProcessLookupError):
        opsproc.pidfd_open(pid)
