"""Synchronized clip inventory from the canonical match export layout."""

from pathlib import Path

import pytest

from src.tennis_scene.generate_dataset.manifest import (
    ClipManifest,
    DatasetManifestError,
    UnsupportedDatasetVersionError,
    load_match_clips,
)
from src.utils.io import load_json, save_json_atomic
from tests.support.tennis_scene.video_dataset import add_clip


def test_inventory_is_derived_from_each_clip(structured_dataset: Path) -> None:
    added = add_clip(structured_dataset, "match_001/clip_007", frames=5, cameras=1)
    (structured_dataset / "clips" / ".partial").mkdir()
    records = load_match_clips(structured_dataset)
    assert tuple(records) == ("match_001/clip_000", "match_001/clip_007")
    assert records["match_001/clip_000"].path == "clips/clip_000"
    assert records["match_001/clip_007"].num_frames == 5
    assert ClipManifest.load(added).media_path("cam0") == added / "media/cam0.mp4"
    assert not (structured_dataset / "dataset.json").exists()


@pytest.mark.parametrize("bad_path", ["/capture/cam0.mp4", "../clip_000/media/cam0.mp4", "raw/cam0.mp4"])
def test_clip_media_must_be_match_relative(structured_dataset: Path, bad_path: str) -> None:
    path = structured_dataset / "clips/clip_000/clip.json"
    payload = load_json(path)
    payload["video_paths"][0] = payload["cameras"][0]["video"] = bad_path
    save_json_atomic(payload, path)
    with pytest.raises(DatasetManifestError, match="invalid paths"):
        load_match_clips(structured_dataset)


def test_directory_and_clip_id_agree(structured_dataset: Path) -> None:
    path = structured_dataset / "clips/clip_000/clip.json"
    payload = load_json(path)
    payload["clip_id"] = "match_002/clip_000"
    save_json_atomic(payload, path)
    with pytest.raises(DatasetManifestError, match="disagrees with directory"):
        load_match_clips(structured_dataset)


def test_unsupported_clip_schema_stops_discovery(structured_dataset: Path) -> None:
    path = structured_dataset / "clips/clip_000/clip.json"
    payload = load_json(path)
    payload["schema_version"] = 99
    save_json_atomic(payload, path)
    with pytest.raises(UnsupportedDatasetVersionError):
        load_match_clips(structured_dataset)
