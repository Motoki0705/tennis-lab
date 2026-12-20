from __future__ import annotations

from pathlib import Path

from src.tasks.court_detection.visualization.inference.service import (
    DetectionService,
)


def _service(project: Path) -> DetectionService:
    return DetectionService(project_root=project)
