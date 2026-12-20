from __future__ import annotations

import base64
import io
from typing import cast

import pytest
from PIL import Image

from src.tasks.court_detection.visualization.review.datasets import (
    CourtDatasetCatalog,
)
from tests.support.tasks.court_detection.visualization.review.dataset_review_fixtures import (
    _service,
)
from tests.unit.tasks.court_detection.visualization.conftest import catalog as catalog
from tests.unit.tasks.court_detection.visualization.conftest import (
    materialized_catalog as materialized_catalog,
)
from tests.unit.tasks.court_detection.visualization.conftest import (
    review_project as review_project,
)


def test_catalog_lists_tennis_and_synthetic_datasets(
    catalog: CourtDatasetCatalog,
) -> None:
    entries = {entry.id: entry for entry in catalog.entries()}

    assert entries["tennis_court_detector/train"].available is True
    assert entries["tennis_court_detector/train"].count == 1
    assert entries["tennis_court_detector/val"].count == 1
    for split in ("train", "val", "test"):
        entry = entries[f"synthetic_court/B00/{split}"]
        assert entry.available is True
        assert entry.count == 1
        assert entry.published_schema == "canonical_court_dataset_v3"


def test_catalog_count_matches_canonical_records(catalog: CourtDatasetCatalog) -> None:
    """The cheap catalog count must equal the authoritative record count."""
    assert catalog.entries()
    for entry in catalog.entries():
        assert entry.count == len(catalog.records(entry.id))


def test_all_split_file_stamps_survive_catalog_reload(
    catalog: CourtDatasetCatalog,
) -> None:
    for _ in range(2):
        entries = catalog.entries()
        for entry in entries:
            catalog.records(entry.id)
        for entry in entries:
            for record in catalog.records(entry.id):
                catalog.verify_sample_files(entry, record.sample_id)


def test_dense_layers_are_generated_without_stored_masks(
    catalog: CourtDatasetCatalog,
) -> None:
    service = _service(catalog.project_root)
    scene = service.scenes("tennis_court_detector/train", limit=1)["items"][0]["id"]

    preview = service.preview(scene)
    ground_truth = preview["items"][0]["gt"]

    assert [entry["label"] for entry in ground_truth["points"]][:2] == [
        "far_doubles_left",
        "far_doubles_right",
    ]
    assert [raster["name"] for raster in ground_truth["rasters"]] == ["seg", "line", "semantic_line"]
    assert preview["warnings"] == []


def test_corrupt_image_shard_is_reported(materialized_catalog: CourtDatasetCatalog) -> None:
    service = _service(materialized_catalog.project_root)
    scene = service.scenes("tennis_court_detector/val", limit=1)["items"][0]["id"]
    record = materialized_catalog.records("tennis_court_detector/val")[0]
    data = bytearray(record.image_path.read_bytes())
    data[-20] ^= 1
    record.image_path.write_bytes(data)
    with pytest.raises(ValueError, match="checksum|disk 上で変化"):
        service.preview(scene)


def test_preview_uses_original_pixels_and_source_sized_rasters(
    materialized_catalog: CourtDatasetCatalog,
) -> None:
    service = _service(materialized_catalog.project_root)
    scene = service.scenes("tennis_court_detector/val", limit=1)["items"][0]["id"]
    record = materialized_catalog.records("tennis_court_detector/val")[0]

    preview = service.preview(scene)

    assert (preview["width"], preview["height"]) == (32, 24)
    assert preview["frames"] == 1
    expected = cast(tuple[tuple[float, float], ...], record.payload["keypoints"])[0]
    point = preview["items"][0]["gt"]["points"][0]
    assert (point["x"], point["y"]) == (expected[0], expected[1])
    assert [raster["name"] for raster in preview["items"][0]["gt"]["rasters"]] == [
        "seg",
        "line",
        "semantic_line",
    ]
    for raster in preview["items"][0]["gt"]["rasters"]:
        image = Image.open(io.BytesIO(base64.b64decode(raster["data"].split(",")[1])))
        assert image.size == (preview["width"], preview["height"])
        assert image.mode == "RGBA"


def test_preview_and_scenes_reject_path_traversal(
    materialized_catalog: CourtDatasetCatalog,
) -> None:
    service = _service(materialized_catalog.project_root)

    with pytest.raises(ValueError):
        service.scenes("../../etc")
    with pytest.raises(ValueError):
        service.preview("../../etc/passwd")
    # Scene IDs are matched against catalog record IDs, so a traversal-shaped
    # sample can only ever fail to resolve; no path is ever built from it.
    with pytest.raises((ValueError, FileNotFoundError)):
        service.preview("tennis_court_detector/train::../images/sample")
    with pytest.raises(FileNotFoundError):
        service.preview("tennis_court_detector/train::does-not-exist")


def test_image_is_a_real_jpeg_of_the_source_frame(
    materialized_catalog: CourtDatasetCatalog,
) -> None:
    service = _service(materialized_catalog.project_root)
    scene = service.scenes("tennis_court_detector/train", limit=1)["items"][0]["id"]

    payload = service.image(scene, 0)
    image = Image.open(io.BytesIO(payload))

    assert payload[:2] == b"\xff\xd8"
    assert image.format == "JPEG"
    assert image.size == (32, 24)
