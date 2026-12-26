from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.synthetic_data_generation.dataset.court.scale import durable_storage
from tests.support.google_drive import FakeDrive

DRIVE_PATH = "data/synthetic_data_generation/court-scale/fixture"


def test_adapter_keeps_and_confirms_immutable_drive_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    drive = FakeDrive()
    source, recovered = tmp_path / "bundle.tar", tmp_path / "recovered.tar"
    source.write_bytes(b"fixture")
    with drive.serve() as origin:
        monkeypatch.setenv("RCLONE_CONFIG", str(drive.login(tmp_path, origin)))
        monkeypatch.setenv("TENNIS_LAB_DRIVE_REMOTE", "gdrive:tennis_lab")
        adapter = durable_storage.SkillDriveFiles(DRIVE_PATH)
        assert adapter.exists("objects/fixture.tar") is False
        receipt = adapter.put(source, "objects/fixture.tar")
        stored = drive.at(f"{DRIVE_PATH}/objects/fixture.tar")
        assert stored is not None
        assert receipt == {
            "path": f"{DRIVE_PATH}/objects/fixture.tar",
            "id": stored.id,
            "verified": True,
        }
        assert adapter.exists("objects/fixture.tar") is True
        adapter.get("objects/fixture.tar", recovered)
        assert recovered.read_bytes() == b"fixture"

        source.write_bytes(b"another")
        with pytest.raises(ValueError, match="upload failed: .*exists and differs"):
            adapter.put(source, "objects/fixture.tar")
    assert drive.files(DRIVE_PATH) == {"objects/fixture.tar": b"fixture"}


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
