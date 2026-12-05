"""Check the fog inventory and the hashes used to resume completed shards."""

import json
from pathlib import Path

import pytest
from fog_training import fog_shards, verify_shard
from frozen_views import FrozenViews
from prepare_inputs import VIEW_SHA
from shard_adapter import file_sha256
from weather_strength import STRENGTH_SCHEMA


def test_fog_shards_preserve_all_assigned_ids_and_time_ticks(tmp_path: Path) -> None:
    samples = []
    for index in reversed(range(513)):
        key = f"{index:064x}"
        level = "weak" if index < 256 else "medium"
        tick = (level == "medium") * 32 + 64 + index % 256 // 8
        samples.append(
            {
                "base_sample_id": key,
                "sample_id": f"B00:{key}",
                "camera": {"camera_id": key, "width": 959, "height": 539},
                "a0_jpeg": {"sha256": "1" * 64},
                "edit": {
                    "weather": {
                        "kind": "rain" if index == 512 else "fog",
                        "strength": level,
                        "clip_id": f"train-fog-{level}",
                        "time_tick": tick,
                    }
                },
            }
        )
    frozen = FrozenViews(tmp_path, VIEW_SHA, {"samples": {"train": samples}})
    weak = fog_shards(frozen, "weak")
    medium = fog_shards(frozen, "medium")
    assert [len(shard) for shard in weak + medium] == [64] * 8
    assert [
        int(row["base_sample_id"], 16) for shard in weak + medium for row in shard
    ] == list(range(512))
    samples.pop()
    with pytest.raises(ValueError, match="frozen fog inventory"):
        fog_shards(frozen, "weak")


def test_verified_shard_rejects_changed_filename_contents(tmp_path: Path) -> None:
    settings = tmp_path / "settings.json"
    checkpoints = tmp_path / "checkpoints.json"
    settings.write_text("settings")
    checkpoints.write_text("checkpoint")
    images = tmp_path / "images"
    images.mkdir()
    image = images / "view.jpg"
    image.write_bytes(b"measured image")
    weather = {"kind": "fog", "strength": "weak"}
    rows = [{"base_sample_id": "view", "edit": {"weather": weather}}]
    strength = tmp_path / "images.strength.json"
    strength.write_text(
        json.dumps(
            {
                "schema": STRENGTH_SCHEMA,
                "view_manifest_sha256": VIEW_SHA,
                "settings_sha256": file_sha256(settings),
                "checkpoint_sha256": file_sha256(checkpoints),
                "views": [
                    {
                        "base_sample_id": "view",
                        "weather": weather,
                        "jpeg_sha256": file_sha256(image),
                    }
                ],
            }
        )
    )
    (tmp_path / "receipt.json").write_text(
        json.dumps({"strength_sha256": file_sha256(strength)})
    )
    verify_shard(tmp_path, rows, settings, checkpoints)
    image.write_bytes(b"changed image")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_shard(tmp_path, rows, settings, checkpoints)
