from __future__ import annotations

from pathlib import Path
from typing import Any, cast

from src.tasks.court_detection.visualization.inference.service import DetectionService
from tests.unit.tasks.court_detection.visualization.conftest import (
    review_project as review_project,
)


def test_raw_annotation_is_original_sparse_record(review_project: Path) -> None:
    service = DetectionService(project_root=review_project)
    for dataset in ("tennis_court_detector/train", "synthetic_court/B00/val"):
        scene = service.scenes(dataset, limit=1)["items"][0]["id"]
        saved = service.annotation(scene)
        annotation = cast(dict[str, Any], saved["annotation"])
        if dataset.startswith("tennis"):
            assert len(annotation["kps"]) == 14
            assert "visibility" not in annotation
            assert annotation["split"] == "train"
        else:
            assert annotation["schema"] == "canonical_court_sample_v3"
            assert annotation["split"] == "validation"
            assert (
                annotation["target_court"]["binding"]["court_instance_id"] == "court-b"
            )
            # Raw retains both courts; review/derived targets select one.
            assert len(annotation["projection"]["courts"]) == 2
