from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from src.synthetic_data_generation.dataset.court.scale import durable_storage

DRIVE_PATH = "data/synthetic_data_generation/court-scale/fixture"


@pytest.mark.system_deps
def test_adapter_keeps_and_confirms_immutable_drive_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    if shutil.which("rclone") is None:
        raise pytest.skip.Exception("rclone executable required")
    remote = tmp_path / "remote"
    (remote / "tennis_lab").mkdir(parents=True)
    config = tmp_path / "rclone.conf"
    config.write_text(f"[test]\ntype = alias\nremote = {remote}\n")
    monkeypatch.setenv("RCLONE_CONFIG", str(config))
    monkeypatch.setenv("TENNIS_LAB_DRIVE_REMOTE", "test:tennis_lab")
    adapter = durable_storage.SkillDriveFiles(DRIVE_PATH)
    source, recovered = tmp_path / "bundle.tar", tmp_path / "recovered.tar"
    source.write_bytes(b"fixture")
    assert adapter.exists("objects/fixture.tar") is False
    # A local remote has no Drive IDs, without which a receipt is not issued.
    with pytest.raises(ValueError, match="did not return an output file ID"):
        adapter.put(source, "objects/fixture.tar")
    assert adapter.exists("objects/fixture.tar") is True
    adapter.get("objects/fixture.tar", recovered)
    assert recovered.read_bytes() == b"fixture"

    source.write_bytes(b"another")
    with pytest.raises(ValueError, match="upload failed: .*already exists and differs"):
        adapter.put(source, "objects/fixture.tar")
    assert (
        remote / "tennis_lab" / DRIVE_PATH / "objects/fixture.tar"
    ).read_bytes() == (b"fixture")


@pytest.mark.parametrize(
    "result",
    [
        {"status": "planned", "verified": False},
        {"status": "completed", "verified": False},
        {"status": "completed", "verified": True, "id": None},
    ],
)
def test_unverified_or_unidentified_upload_cannot_acknowledge_a_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, result: dict[str, Any]
) -> None:
    def run(command: list[str], **options: Any) -> Any:
        payload = json.dumps({"schema_version": 1, **result})
        return durable_storage.subprocess.CompletedProcess(command, 0, payload)

    adapter = object.__new__(durable_storage.SkillDriveFiles)
    adapter.drive_path, adapter.remote_root = DRIVE_PATH, "test:tennis_lab"
    adapter.script = tmp_path / "drive.py"
    monkeypatch.setattr(durable_storage.subprocess, "run", run)
    with pytest.raises(ValueError, match="not verified|output file ID"):
        adapter.put(tmp_path / "source", "objects/fixture.tar")
