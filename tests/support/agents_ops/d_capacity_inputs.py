from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import pytest

OPS = Path(__file__).resolve().parents[3] / ".agents/ops"


GIB = 1 << 30


NOW_NS = 1_795_329_000_000_000_000


NOW_BOOTTIME_NS = 300 * 10**9


BOOT_ID = "f016a5a3-0a01-4104-a377-f7f933e7c885"


@pytest.fixture
def capacity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    # Other agents-ops tests also expose the standalone lib directory.
    monkeypatch.syspath_prepend(str(OPS / "lib"))
    monkeypatch.syspath_prepend(str(OPS))
    mod = importlib.import_module("lib.d_capacity")
    monkeypatch.setattr(mod, "MOUNTINFO", tmp_path / "mountinfo")
    boot_id_file = tmp_path / "boot_id"
    boot_id_file.write_text(BOOT_ID + "\n")
    monkeypatch.setattr(mod, "BOOT_ID_FILE", boot_id_file)
    monkeypatch.setattr(mod, "CONFIG_PATH", tmp_path / "default.toml")
    monkeypatch.delenv(mod.CONFIG_ENV, raising=False)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setattr(mod.time, "time_ns", lambda: NOW_NS)
    monkeypatch.setattr(mod.time, "clock_gettime_ns", lambda clock: NOW_BOOTTIME_NS)
    return mod
