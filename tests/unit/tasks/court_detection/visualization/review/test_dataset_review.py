"""Canonical dataset catalog and ground-truth contract for the Court review UI."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.tasks.court_detection.visualization.inference.service import (
    DetectionService,
)
from tests.support.tasks.court_detection.visualization.review.dataset_review_fixtures import (
    _service,
)

pytestmark = pytest.mark.unit

REAL_DATA_ROOT = Path("/home/kamimura/projects/tennis-lab/data")


def _build_real_source(service: DetectionService, dataset_id: str) -> int:
    """Read one real split without hiding source-integrity failures."""
    return int(service.datasets.count(dataset_id))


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
