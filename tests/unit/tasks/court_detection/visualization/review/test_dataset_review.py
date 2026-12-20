"""Canonical dataset catalog and ground-truth contract for the Court review UI."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from src.tasks.court_detection.visualization.inference.service import (
    DetectionService,
)
from src.tasks.court_detection.visualization.review.datasets import (
    CourtDatasetCatalog,
)
from tests.support.tasks.court_detection.visualization.review.dataset_review_fixtures import (
    _service,
)

pytestmark = pytest.mark.unit

REAL_DATA_ROOT = Path("/home/kamimura/projects/tennis-lab/data")


def _build_real_source(service: DetectionService, dataset_id: str) -> int:
    """Read one real split without hiding source-integrity failures."""
    return int(service.datasets.count(dataset_id))


def _entry(catalog: CourtDatasetCatalog, dataset_id: str):
    return catalog.entry(dataset_id)


@pytest.mark.parametrize("version", ["v1", "v2", "v9"])
def test_unsupported_published_schema_disables_only_that_scene(
    review_project: Path, version: str,
) -> None:
    manifest = (
        review_project
        / "data"
        / "synthetic_data_generation"
        / "scenes"
        / "B00"
        / "datasets"
        / "court"
        / "dataset.json"
    )
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["schema"] = f"canonical_court_dataset_{version}"
    manifest.write_text(json.dumps(payload), encoding="utf-8")

    catalog = _service(review_project).datasets
    entry = _entry(catalog, "synthetic_court/B00/val")

    assert entry.available is False
    assert entry.reason is not None
    assert version in entry.reason or "Only Synthetic Court V3" in entry.reason
    # The Tennis dataset is unaffected by the synthetic schema failure.
    assert _entry(catalog, "tennis_court_detector/val").available is True


def test_missing_schema_field_disables_scene_with_reason(review_project: Path) -> None:
    manifest = (
        review_project
        / "data"
        / "synthetic_data_generation"
        / "scenes"
        / "B00"
        / "datasets"
        / "court"
        / "dataset.json"
    )
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload.pop("schema")
    manifest.write_text(json.dumps(payload), encoding="utf-8")

    entry = _entry(_service(review_project).datasets, "synthetic_court/B00/train")

    assert entry.available is False
    assert entry.reason is not None


def test_tennis_quarantine_is_applied_and_stale_exclusions_fail_loudly(
    review_project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.tasks.court_detection.visualization.review import datasets

    preset = datasets.tennis_source_preset_path()
    preset.write_text(
        preset.read_text(encoding="utf-8").replace(
            "excluded_sample_ids: []", "excluded_sample_ids: [sample]"
        ),
        encoding="utf-8",
    )
    catalog = _service(review_project).datasets
    assert _entry(catalog, "tennis_court_detector/train").count == 0

    # A stale exclusion that matches no annotation must stop the source instead
    # of being silently inherited.
    preset.write_text(
        preset.read_text(encoding="utf-8").replace(
            "excluded_sample_ids: [sample]", "excluded_sample_ids: [missing-sample]"
        ),
        encoding="utf-8",
    )
    stale = _service(review_project).datasets
    with pytest.raises(ValueError, match="exactly one annotation record"):
        stale.records("tennis_court_detector/train")


def test_preview_rejects_multi_frame_requests(
    materialized_catalog: CourtDatasetCatalog,
) -> None:
    service = _service(materialized_catalog.project_root)
    scene = service.scenes("tennis_court_detector/train", limit=1)["items"][0]["id"]

    with pytest.raises(ValueError, match="count は 1"):
        service.preview(scene, count=4)
    with pytest.raises(ValueError, match="start は 0"):
        service.preview(scene, start=1)


def test_source_file_changing_after_catalog_is_refused(
    materialized_catalog: CourtDatasetCatalog,
) -> None:
    service = _service(materialized_catalog.project_root)
    scene = service.scenes("tennis_court_detector/train", limit=1)["items"][0]["id"]
    record = materialized_catalog.records("tennis_court_detector/train")[0]
    service.preview(scene)

    # Rewrite the frame with the same dimensions so only the stat identifies the
    # change; the review must refuse to serve a file it did not stat.
    original = record.image_path.read_bytes()
    record.image_path.write_bytes(original + b"corrupt")

    with pytest.raises(ValueError, match="disk 上で変化"):
        service.preview(scene)

    record.image_path.write_bytes(original)
    service.catalog()
    assert service.preview(scene)["items"]
    assert service.image(scene, 0).startswith(b"\xff\xd8")


def test_explicit_refresh_recovers_after_image_mtime_change(
    catalog: CourtDatasetCatalog,
) -> None:
    service = _service(catalog.project_root)
    scene = service.scenes("tennis_court_detector/train", limit=1)["items"][0]["id"]
    entry, record = service.datasets.sample(scene)
    before = record.image_path.stat()
    os.utime(record.image_path, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000))

    with pytest.raises(ValueError, match="disk 上で変化"):
        service.preview(scene)
    service.catalog()
    assert service.scenes(entry.id)["items"][0]["id"] == scene
    assert service.preview(scene)["items"]


@pytest.mark.local_data
@pytest.mark.skipif(
    not (REAL_DATA_ROOT / "court_detection/tennis_court_detector-v1/dataset.json").is_file()
    or not (
        REAL_DATA_ROOT
        / "synthetic_data_generation"
        / "scenes"
        / "B00"
        / "datasets"
        / "court"
        / "dataset.json"
    ).is_file(),
    reason="Court datasets are unavailable",
)
def test_real_dataset_smoke_for_both_sources() -> None:
    """Load the real sources once and review one ground-truth sample each."""
    service = _service(Path("/home/kamimura/projects/tennis-lab"))
    catalog = service.datasets

    for dataset_id in ("tennis_court_detector/train", "tennis_court_detector/val"):
        entry = catalog.entry(dataset_id)
        assert entry.available is True
        assert entry.count == _build_real_source(service, dataset_id)
    scenes = service.scenes("tennis_court_detector/val", limit=1)
    assert scenes["total"] > 0
    for dataset_id in ("tennis_court_detector/val", "synthetic_court/B00/val"):
        entry = catalog.entry(dataset_id)
        assert entry.published_schema is not None
        assert entry.count == _build_real_source(service, dataset_id)
        scene = service.scenes(dataset_id, limit=1)["items"][0]["id"]
        preview = service.preview(scene)
        assert preview["warnings"] == []
        assert preview["items"][0]["gt"]["rasters"]
        assert preview["width"] > 0 and preview["height"] > 0
        assert len(service.image(scene, 0)) > 0
