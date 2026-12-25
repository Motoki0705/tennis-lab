"""The first court estimates, fitted in worker processes beside the network."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from src.tasks.court_detection.geometry.homography import (
    COURT_HOMOGRAPHY_EDGES,
    court_template_xy,
)
from src.tasks.court_detection.geometry.hybrid_homography import HybridHomographyConfig
from src.tasks.court_detection.inference import regions
from src.tasks.court_detection.inference.contracts import CourtPrediction
from src.tasks.court_detection.inference.predictor import HybridFit
from src.tasks.court_detection.inference.regions import CourtRegionSearchConfig
from src.tennis_scene.match_pipeline import geometry
from src.tennis_scene.pipeline.runtime.inference_runtime import ModelSpec
from src.utils.geometry.image_size import ResizeMapping
from tests.support.tasks.court_detection.inference.unified_predictor_fixtures import (
    geometry_prediction,
)

CONFIG = HybridHomographyConfig(refine_candidates=1, max_candidates=60)
REGIONS = ((0, 0, 320, 320), (0, 0, 320, 300), (0, 0, 300, 320))
CLIPS = {"clip_a": 40, "clip_b": 80}
CAMERAS = ("cam0", "cam1")


def _court() -> tuple[np.ndarray, np.ndarray]:
    template = court_template_xy(14)
    corner, size = template.min(axis=0), np.ptp(template, axis=0)
    matrix = np.array([[20, 2, 30], [1, 9, 25], [0.005, 0.0005, 1]])
    points = cv2.perspectiveTransform(((template - corner) / size * [10, 24])[None], matrix)[0]
    probability: np.ndarray = np.zeros((320, 320), np.float32)
    for edge in COURT_HOMOGRAPHY_EDGES:
        a, b = (tuple(np.rint(points[i]).astype(int)) for i in edge)
        cv2.line(probability, a, b, 0.95, 3)
    return points, probability


def _fit(crop: np.ndarray) -> HybridFit:
    """Noisy keypoints that identify the camera, the clip and the region of a crop."""
    points, probability = _court()
    height, width = crop.shape[:2]
    noise = np.random.default_rng([int(crop[0, 0, 0]), height, width])
    return HybridFit(
        points + noise.normal(0, 0.3, points.shape),
        np.full(14, 0.9, np.float32),
        np.ascontiguousarray(probability[:height, :width]),
        (height, width),
        ResizeMapping((1.0, 1.0)),
        CONFIG,
    )


def _frame(video: SimpleNamespace) -> np.ndarray:
    return np.full((320, 320, 3), video.brightness, np.uint8)


def test_seeds_equal_the_fits_of_one_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Other processes have one thread each, and finish in another order."""
    crops: list[np.ndarray] = []

    def predict(crop: np.ndarray, *, postprocess: str, heads: Any) -> CourtPrediction:
        assert (postprocess, heads) == ("none", ("kp", "line"))
        crops.append(crop)
        return replace(geometry_prediction(), homography=None)

    network = SimpleNamespace(
        predict=predict, hybrid_fit=lambda _prediction: _fit(crops[-1])
    )
    model = ModelSpec("court", {}, "fixture", "cpu", "float32", {}, lambda: network)
    monkeypatch.setattr(geometry.CourtKPModule, "model_specs", lambda _: {"court": model})
    monkeypatch.setattr(geometry.CourtKPModule, "asset_identities", lambda _: {})
    monkeypatch.setattr(geometry, "read_court_frame", _frame)
    monkeypatch.setattr(regions, "region_proposals", lambda _: REGIONS)

    def clip(name: str, brightness: int) -> SimpleNamespace:
        videos = {
            camera: SimpleNamespace(sha256=f"{name}-{camera}", brightness=brightness + index)
            for index, camera in enumerate(CAMERAS)
        }
        source = SimpleNamespace(
            clip_id=name, camera_ids=CAMERAS, size=(320, 320), video=videos.__getitem__
        )
        files = SimpleNamespace(snapshot=SimpleNamespace(files=()))
        return SimpleNamespace(
            inputs=files, media=SimpleNamespace(source=source, snapshot=files.snapshot)
        )

    clips: Any = [clip(*item) for item in CLIPS.items()]
    runtime: Any = SimpleNamespace(
        court_kp=SimpleNamespace(region_search=CourtRegionSearchConfig())
    )
    threads = cv2.getNumThreads()
    cv2.setNumThreads(4)
    try:
        match: Any = SimpleNamespace(match_id="match_001")
        result = geometry.seed_courts(match, clips, runtime, tmp_path, "code")
        expected = [_fit(crop).run().matrix for crop in crops]
    finally:
        cv2.setNumThreads(threads)

    assert [path.name for path in result.files] == ["cam0.json", "cam1.json"]
    assert len(crops) == len(CAMERAS) * len(CLIPS) * len(REGIONS)
    assert len({matrix.tobytes() for matrix in expected if matrix is not None}) == len(crops)
    rows = [
        row for path in result.files for row in json.loads(path.read_text())["candidates"]
    ]
    assert [row["candidate_id"] for row in rows] == [
        f"{clip}/{camera}/region_{index:02d}"
        for camera in CAMERAS
        for clip in CLIPS
        for index in range(len(REGIONS))
    ]
    assert [row["region_xyxy"] for row in rows] == [
        list(region) for region in REGIONS
    ] * (len(CAMERAS) * len(CLIPS))
    for row, matrix in zip(rows, expected, strict=True):
        assert matrix is not None and row["matrix"] == matrix.tolist()

