from __future__ import annotations

from pathlib import Path

from src.synthetic_data_generation.pipeline.contracts import (
    DatasetTarget,
    ScenePipelineRequest,
    StageName,
)


def _request(source: Path) -> ScenePipelineRequest:
    return ScenePipelineRequest(
        scene_id="scene-a",
        source_video=source.resolve(),
        targets=frozenset({DatasetTarget.COURT}),
        from_stage=StageName.COURT_DATASET,
        through_stage=StageName.REPORT,
        config_schema="canonical_scene_pipeline_v1",
    )
