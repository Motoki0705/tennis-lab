from __future__ import annotations

import sys
from pathlib import Path

import pytest

from src.tasks.base.scripts import inference_worker
from src.utils.configuration import PathContractError


def test_worker_entry_rejects_paths_outside_shared_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = tmp_path / "outside.json"
    request.write_text("{}")
    monkeypatch.setattr(inference_worker, "shared_repository_root", lambda: tmp_path)
    monkeypatch.setattr(sys, "argv", ["worker", str(request)])
    with pytest.raises(PathContractError):
        inference_worker.main()
    assert not (tmp_path / "result.bin").exists()
    assert not (tmp_path / "error.json").exists()
