from pathlib import Path

import pytest

from src.synthetic_data_generation.dataset.court import storage
from src.synthetic_data_generation.dataset.runtime import directory_size_bytes
from src.utils.io import load_json
from tests.support.synthetic_data_generation.dataset.court.storage_fixtures import (
    source_owner,
)


def test_failed_validation_never_publishes_and_resume_rechecks_arrays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = source_owner(tmp_path)
    original = (source / "dataset.json").read_bytes()
    destination = tmp_path / "result"

    def fail(path: Path) -> None:
        raise RuntimeError("semantic gate")

    monkeypatch.setattr(storage, "validate_court_dataset", fail)
    with pytest.raises(RuntimeError, match="semantic gate"):
        storage.compact(source, destination, workers=1)
    assert not destination.exists()
    assert (source / "dataset.json").read_bytes() == original
    staging = destination.with_name(".result.compressing")
    # Simulate one interrupted archive; only the explicit attempt is repaired.
    (staging / "rgb.f32.npz").write_bytes(b"interrupted")
    monkeypatch.setattr(storage, "validate_court_dataset", lambda path: None)
    report = storage.compact(source, destination, workers=1, resume=True)
    assert report["reused_verified_arrays"] == 2
    assert not staging.exists()
    assert load_json(destination / "diagnostics/performance.json")["metrics"][
        "published_bytes"
    ] == directory_size_bytes(destination)
    assert (source / "dataset.json").read_bytes() == original


def test_resume_rejects_changed_source_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = source_owner(tmp_path)
    destination = tmp_path / "result"

    def fail(path: Path) -> None:
        raise RuntimeError("semantic gate")

    monkeypatch.setattr(storage, "validate_court_dataset", fail)
    with pytest.raises(RuntimeError):
        storage.compact(source, destination)
    (source / "dataset.json").write_text('{"samples": []}')
    with pytest.raises(ValueError, match="identity"):
        storage.compact(source, destination, resume=True)
    assert not destination.exists()
