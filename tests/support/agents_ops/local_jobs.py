from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import pytest

OPS = Path(__file__).resolve().parents[3] / ".agents/ops"
JOB = "20261124T010203Z_0123456789ab_sample"


@pytest.fixture
def local_jobs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    monkeypatch.syspath_prepend(str(OPS))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    limit = tmp_path / "resource-pool/limits.json"
    monkeypatch.setenv("TL_LOCAL_RESOURCE_TEST_DIR", str(limit.parent))
    limit.parent.mkdir(parents=True)
    limit.write_text('{"cpu_slots": 10, "memory_mib": 24576}')
    return importlib.import_module("lib.local_jobs")


def _write_meta(
    local_jobs: Any,
    root: Path,
    job_id: str,
    *,
    cwd: Path,
    command: list[str],
    name: str = "sample",
) -> Path:
    job_dir = root / job_id
    job_dir.mkdir(parents=True, mode=0o700)
    local_jobs.write_json_atomic(
        job_dir / "meta.json",
        {
            "schema_version": 1,
            "job_id": job_id,
            "name": name,
            "cwd": str(cwd),
            "command": command,
            "started_at": "2026-11-24T01:02:03+00:00",
            "unit": f"tennis-lab-local-job-{job_id}",
            "log_path": str(job_dir / "output.log"),
            "runner_pid": None,
            "process": None,
        },
    )
    return job_dir
