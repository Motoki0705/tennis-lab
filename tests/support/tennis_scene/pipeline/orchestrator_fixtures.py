from pathlib import Path
from typing import Any


def _runtime_with_assets(tmp_path: Path) -> Any:
    from src.tennis_scene.pipeline.recipes.assets import enabled_model_assets
    from tests.unit.tennis_scene.pipeline.test_auto_pipeline import (
        materialize_assets,
        runtime,
    )
    cfg = runtime(tmp_path)
    materialize_assets(enabled_model_assets(cfg).values(), tmp_path, court=cfg.court_kp)
    return cfg


def _source(tmp_path: Path) -> Any:
    from src.tennis_scene.pipeline.contracts import ClipSource, SourceVideo
    return ClipSource("clip", tuple(SourceVideo(c, tmp_path / f"{c}.mp4", "hash", 24, 30., 1280, 720) for c in ("cam0", "cam1", "cam2")))
