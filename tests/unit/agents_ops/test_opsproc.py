"""Unit tests for pidfd helpers in .agents/ops/lib/opsproc.py."""

from __future__ import annotations

import importlib
import os
import signal
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / ".agents/ops"))
opsproc: Any = importlib.import_module("lib.opsproc")


def test_pidfd_uses_native_os_and_signal_apis_when_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, int, int | None]] = []

    def fake_open(pid: int) -> int:
        calls.append(("open", pid, None))
        return 42

    def fake_send(descriptor: int, sig: int) -> None:
        calls.append(("signal", descriptor, sig))

    monkeypatch.setattr(os, "pidfd_open", fake_open, raising=False)
    monkeypatch.setattr(signal, "pidfd_send_signal", fake_send, raising=False)
    descriptor = opsproc.pidfd_open(1234)
    opsproc.pidfd_send_signal(descriptor, signal.SIGTERM)
    assert descriptor == 42
    assert calls == [("open", 1234, None), ("signal", 42, signal.SIGTERM)]
