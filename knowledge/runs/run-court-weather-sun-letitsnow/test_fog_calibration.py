"""Verify the partial calibration inventory and completed checkpoint boundary."""

import json
from types import SimpleNamespace

import pytest
import torch
from fog_calibration import pin_final_checkpoint
from shard_adapter import calibration_samples, file_sha256


def test_fog_calibration_uses_only_frozen_fog_rows():
    rows = [
        {
            "base_sample_id": str(index),
            "edit": {"weather": {"kind": effect, "strength": level}},
        }
        for index, (effect, level) in enumerate(
            [("rain", "weak"), ("fog", "weak"), ("rain", "medium"), ("fog", "medium")]
            * 8
        )
    ]
    views = SimpleNamespace(calibration=lambda: rows)
    assert calibration_samples(views, None) == rows
    assert calibration_samples(views, "fog") == rows[1::2]
    rows[1]["edit"]["weather"]["strength"] = "medium"
    with pytest.raises(ValueError, match="eight"):
        calibration_samples(views, "fog")


def test_fog_calibration_requires_verified_final_production_step(tmp_path):
    config = tmp_path / "fog.json"
    tracks = tmp_path / "mpm-fog" / "manifest.json"
    views = tmp_path / "sds-inputs" / "views.json"
    for path in (config, tracks, views):
        path.parent.mkdir(exist_ok=True)
        path.write_text(path.name)
    plan = {
        "effect": "fog",
        "seed": 42,
        "frames": 9,
        "width": 720,
        "height": 480,
        "updates": 1000,
        "clip_start": None,
        "cfg_execution": "batch",
        "config_sha256": file_sha256(config),
        "tracks_sha256": file_sha256(tracks),
        "views_sha256": file_sha256(views),
    }
    checkpoint = tmp_path / "fog.pth"
    output = tmp_path / "checkpoint-pins.json"
    saved = {"schema": "fixed_weather_sds_v1", "step": 666, "plan": plan}
    torch.save(saved, checkpoint)
    with pytest.raises(ValueError, match="final SDS"):
        pin_final_checkpoint(
            checkpoint, file_sha256(checkpoint), config, tmp_path, output
        )
    saved["step"] = 1000
    torch.save(saved, checkpoint)
    pin_final_checkpoint(checkpoint, file_sha256(checkpoint), config, tmp_path, output)
    assert json.loads(output.read_text())["effects"]["fog"]["checkpoint"] == {
        "path": str(checkpoint),
        "sha256": file_sha256(checkpoint),
    }
