from pathlib import Path

import pytest

from tests.support.tennis_scene.pipeline.orchestrator_fixtures import (
    _runtime_with_assets,
    _source,
)


def test_stage_only_runtime_stops_at_assembly_and_cannot_publish_a_scene(tmp_path: Path) -> None:
    from dataclasses import replace

    from src.tennis_scene.pipeline.orchestration.orchestrator import (
        TennisSceneOrchestrator,
    )
    from src.tennis_scene.pipeline.recipes.standard import standard_definition
    from src.utils.configuration import PathRole

    cfg = replace(_runtime_with_assets(tmp_path), event_detection=None)
    nodes = standard_definition(cfg, _source(tmp_path), code_identity="test")
    assert nodes[-1].name == "scene_assembly" and all(node.name != "event_detection" for node in nodes)
    app = TennisSceneOrchestrator(cfg)
    with pytest.raises(ValueError, match=r"event_detection\.method"):
        app.run((), video_role=PathRole.DATA, camera_ids=(), store_root=tmp_path / "store")
    with pytest.raises(ValueError, match=r"event_detection\.method"):
        app.publication_identity()
    assert not (tmp_path / "store").exists()


@pytest.mark.parametrize("asset", ["backbone", "dinov3_source/hubconf.py"])
def test_completed_clip_identity_includes_external_court_assets(tmp_path: Path, asset: str) -> None:
    from src.tennis_scene.pipeline.components.court.court_kp import CourtKPModule
    from src.tennis_scene.pipeline.orchestration.orchestrator import (
        TennisSceneOrchestrator,
    )

    cfg = _runtime_with_assets(tmp_path)
    pipeline = TennisSceneOrchestrator(cfg)
    original = pipeline.publication_identity()
    path = CourtKPModule(cfg.court_kp).model_specs()["court"].weights[asset]
    path.write_bytes(b"changed external Court input")
    assert pipeline.publication_identity() != original
