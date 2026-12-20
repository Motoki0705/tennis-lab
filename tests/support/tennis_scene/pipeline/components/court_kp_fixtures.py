from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.tasks.court_detection.geometry.quality import CourtQuality
from src.tennis_scene.pipeline.components.court.court_kp import (
    CourtKPModule,
    CourtKPResult,
)
from tests.unit.tennis_scene.pipeline.config_factories import (
    make_court_kp_config,
    materialize_model_weights,
)


@pytest.fixture(autouse=True)
def isolate_numerical_quality_from_component_persistence(monkeypatch: pytest.MonkeyPatch) -> None:
    """Geometry quality has dedicated numerical tests; these fixtures test IO."""
    import src.tasks.court_detection.inference.regions as regions

    def assess(prediction, _config, _size):
        ok = prediction.homography.status == "ok"
        return CourtQuality(ok, .25 if ok else None, () if ok else ("no_homography",), {})

    monkeypatch.setattr(regions, "assess_prediction_quality", assess)


def _run_frame_zero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prediction: Any, *, region_search: bool = False,
                    size: tuple[int, int] = (30, 20), acceptance_method: str = "legacy") -> tuple[CourtKPResult, list[Any], CourtKPModule]:
    import src.tennis_scene.pipeline.components.court.court_kp as component
    from src.tasks.court_detection.inference.regions import (
        CourtRegionSearchConfig,
        CourtRegionSelection,
    )
    from src.tennis_scene.pipeline.components.court.court_kp import CourtDetectionInput
    from src.tennis_scene.pipeline.contracts import SourceVideo

    calls: list[Any] = []
    config = make_court_kp_config(tmp_path)
    config = replace(config, region_search=CourtRegionSearchConfig(enabled=region_search, acceptance_method=acceptance_method))
    module = materialize_model_weights(CourtKPModule(config))
    def predict(image: np.ndarray, **kwargs: Any) -> Any:
        calls.append(("predict", image.shape))
        return prediction

    def read(path: Path, index: int) -> SimpleNamespace:
        calls.append(("read", index))
        return SimpleNamespace(frame=np.ones((20, 30, 3), np.uint8), index=index, original_size=size)

    def select(*args: Any) -> CourtRegionSelection:
        calls.append(("region",))
        return CourtRegionSelection((5, 4, 17, 12), ())

    predictor = SimpleNamespace(predict=predict, checkpoint_identity={"checkpoint_sha256": "fixture"})
    monkeypatch.setattr(module, "_load_predictor", lambda: predictor)
    monkeypatch.setattr(component, "read_video_frame", read)
    monkeypatch.setattr(component, "select_court_region", select)
    video = SourceVideo("cam0", tmp_path / "cam0.mp4", "media_hash", 1010, 59.94, 30, 20)
    return module.process(CourtDetectionInput(video)), calls, module
