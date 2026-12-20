from pathlib import Path

from src.synthetic_data_generation.pipeline import DatasetTarget, StageName
from src.synthetic_data_generation.pipeline.contracts import (
    ScenePipelineRequest,
)


def _request(
    tmp_path: Path, *, schema: str = "scene_pipeline_v1"
) -> ScenePipelineRequest:
    source = tmp_path / "video.mp4"
    source.write_bytes(b"video")
    return ScenePipelineRequest(
        scene_id="scene-a",
        source_video=source,
        targets=frozenset({DatasetTarget.COURT}),
        from_stage=StageName.INGEST,
        through_stage=StageName.REPORT,
        config_schema=schema,
    )
