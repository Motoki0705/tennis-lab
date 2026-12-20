from __future__ import annotations

from pathlib import Path
from typing import Any

from src.tasks.blcs.visualization.review import (
    BLCSDatasetReviewService,
)
from tests.support.tasks.blcs_inspection import review_root as review_root


def _evidence(root: Path) -> dict[str, Any]:
    service = BLCSDatasetReviewService(root)
    scene = service.scene("single_object", "scene_000000")
    result: dict[str, Any] = service.inspection(
        "single_object", "scene_000000", scene["revision"]
    )
    return result
