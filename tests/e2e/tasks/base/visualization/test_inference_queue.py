from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from src.tasks.base.scripts import inference_worker
from src.tasks.base.visualization import inference_queue


def test_worker_entry_publishes_result_in_validated_request_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = tmp_path / ".training_queue" / "ui_requests" / "job"
    directory.mkdir(parents=True)
    request = directory / "request.json"
    request.write_text(json.dumps({"task": "test"}))
    monkeypatch.setattr(inference_worker, "shared_repository_root", lambda: tmp_path)
    monkeypatch.setattr(sys, "argv", ["worker", str(request)])
    monkeypatch.setattr(inference_queue, "execute_request", lambda document: b"result")
    inference_worker.main()
    assert (directory / "result.bin").read_bytes() == b"result"
    assert not (directory / "result.tmp").exists()
