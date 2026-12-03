"""Check captured output across host-side process timeouts."""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path
from time import monotonic

import pytest

REMOTE = Path(__file__).resolve().parents[3] / ".agents/skills/tennis-meiji-ia/scripts/remote"


def test_captured_output_survives_child_closing_stdout_before_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(REMOTE))
    runtime = importlib.import_module("lsf_job")
    monkeypatch.setattr(runtime, "POLL_SECONDS", 0.05)
    original_communicate = subprocess.Popen.communicate

    def communicate(
        process: subprocess.Popen[bytes],
        input: bytes | None = None,
        timeout: float | None = None,
    ) -> tuple[bytes, bytes]:
        # Python 3.6 registers an already closed stdout pipe on the next call.
        if process.stdout is not None and process.stdout.closed:
            raise ValueError("invalid file object")
        return original_communicate(process, input=input, timeout=timeout)

    monkeypatch.setattr(subprocess.Popen, "communicate", communicate)
    job = runtime.Job(tmp_path, "20261201T100000Z-123a")
    job.record.mkdir(parents=True)
    job.source.mkdir()
    stderr_path = job.record / "job.log"
    payload = (
        "import os, time; "
        "os.write(1, b'ready\\n'); os.close(1); "
        "os.write(2, b'diagnostic\\n'); time.sleep(0.5)"
    )
    with stderr_path.open("wb") as stderr:
        code, stdout = job._command(
            [sys.executable, "-Es", "-c", payload],
            deadline=monotonic() + 5,
            errors=stderr,
        )

    assert code == 0
    assert stdout == b"ready\n"
    assert stderr_path.read_bytes() == b"diagnostic\n"
