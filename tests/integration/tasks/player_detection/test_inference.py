from __future__ import annotations

from pathlib import Path

import pytest

from src.submodules.models.dino.person_detector import DinoPersonDetector
from src.tasks.player_detection.inference import (
    DinoPlayerDetector,
    inspect_player_checkpoint,
)
from tests.support.tasks.player_detection.inference_fixtures import _write_checkpoint


def test_player_checkpoint_inspection_reports_training_identity(tmp_path: Path) -> None:
    checkpoint = _write_checkpoint(tmp_path / "player.pth")

    info = inspect_player_checkpoint(checkpoint)

    assert info.path == checkpoint
    assert info.source_checkpoint_sha256 == "a" * 64
    assert (info.epoch, info.global_step) == (3, 8000)


def test_player_detector_loads_valid_export_and_tracks_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = _write_checkpoint(tmp_path / "player.pth")
    detector = DinoPlayerDetector(
        checkpoint, tmp_path, device="cpu", confidence=0.3,
        short_side=800, max_long_side=1333,
    )
    calls: list[str] = []

    def fake_load(self: DinoPersonDetector) -> None:
        calls.append("load")

    def fake_unload(self: DinoPersonDetector) -> None:
        calls.append("unload")

    monkeypatch.setattr(DinoPersonDetector, "_load_impl", fake_load)
    monkeypatch.setattr(DinoPersonDetector, "_unload_impl", fake_unload)
    detector.load()
    detector.load()
    assert calls == ["load"]
    assert detector.is_loaded
    assert detector.checkpoint_info is not None
    assert detector.checkpoint_info.epoch == 3
    detector.unload()
    assert calls == ["load", "unload"]
    assert not detector.is_loaded
    assert detector.checkpoint_info is None
