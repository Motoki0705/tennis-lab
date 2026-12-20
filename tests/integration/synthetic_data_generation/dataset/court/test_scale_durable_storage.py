from __future__ import annotations

import pytest

from src.synthetic_data_generation.dataset.court.scale import durable_storage


def test_adapter_verifies_existing_file_without_overwriting(monkeypatch, tmp_path):
    adapter = object.__new__(durable_storage.SkillDriveFiles)
    adapter.drive_path = "data/synthetic_data_generation/court-scale/fixture"
    monkeypatch.setattr(adapter, "exists", lambda relative: True)
    calls = []

    def call(*args):
        calls.append(args)
        return {"matches": True} if args[0] == "verify" else {"id": "drive-file-id"}

    monkeypatch.setattr(adapter, "_call", call)
    source = tmp_path / "bundle.tar"
    source.write_bytes(b"fixture")
    receipt = adapter.put(source, "objects/fixture.tar")
    assert receipt["id"] == "drive-file-id" and receipt["verified"]
    assert [args[0] for args in calls] == ["verify", "inspect"]
    assert "--download" in calls[0]
    monkeypatch.setattr(adapter, "_call", lambda *args: {"matches": False})
    with pytest.raises(ValueError, match="conflict"):
        adapter.put(source, "objects/fixture.tar")


@pytest.mark.parametrize(
    "result",
    [
        {"status": "planned", "verified": False},
        {"status": "completed", "verified": False},
    ],
)
def test_unverified_transfer_cannot_acknowledge_a_cache(monkeypatch, tmp_path, result):
    adapter = object.__new__(durable_storage.SkillDriveFiles)
    adapter.drive_path = "data/synthetic_data_generation/court-scale/fixture"
    monkeypatch.setattr(adapter, "exists", lambda relative: False)
    monkeypatch.setattr(adapter, "_call", lambda *args: result)
    with pytest.raises(ValueError, match="not verified"):
        adapter.put(tmp_path / "source", "objects/fixture.tar")
    with pytest.raises(ValueError, match="not verified"):
        adapter.get("objects/fixture.tar", tmp_path / "destination")
