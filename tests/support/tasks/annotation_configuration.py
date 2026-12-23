from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from src.tasks.annotation.configuration import (
    Configuration,
    ConfigurationReceipt,
    NewBudget,
)
from src.tasks.annotation.contracts import RuntimeSettings, StageCost
from src.tasks.ball_detection.generate_dataset.publishing.contracts import (
    BallPublicationPolicy,
)
from src.tasks.base.annotation.artifacts import (
    read_document,
    write_asset,
    write_document,
)
from src.tasks.base.annotation.collection.contracts import PreparationConfig
from src.tasks.base.annotation.contracts import ArtifactRef, ModelRef
from src.tasks.base.annotation.execution.contracts import QueueConfiguration
from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.plan import (
    CampaignPlan,
    CollectionCounts,
    ProductPlan,
    ResourceBudget,
    StageCapacity,
    TaskPlan,
    file_digest,
)
from src.tasks.base.annotation.screening.contracts import ScreeningPolicy
from tests.support.tasks.ball_detection import heatmap_annotation


@dataclass
class Example:
    layout: AnnotationLayout
    configuration: Configuration
    blob: ArtifactRef

    def receipt(self, reference: ArtifactRef) -> ConfigurationReceipt:
        result: ConfigurationReceipt = read_document(
            self.layout, reference, ConfigurationReceipt
        )
        return result


@pytest.fixture
def example(tmp_path: Path) -> Example:
    layout = AnnotationLayout.testing(tmp_path / "annotation")
    root = layout.path("campaigns", "inputs")
    blob = write_asset(layout, root / "fixture.bin", b"configuration fixture only")
    selection = write_document(layout, root / "selection.json", ScreeningPolicy())
    preparation = write_document(
        layout,
        root / "preparation.json",
        PreparationConfig(
            format_selector="fixture",
            crf=16,
            preset="ultrafast",
            minimum_clip_frames=32,
            maximum_unprepared_sources=1,
        ),
    )
    script = layout.repository / "queue.sh"
    script.write_text("# fixture --idempotency-key\n")
    stages = tuple(
        StageCapacity(stage=name, kind=kind, parallel=1, threads_per_process=1)
        for name, kind in (
            ("acquire", "io"),
            ("screen", "codex"),
            ("render", "cpu"),
            ("prepare", "cpu"),
            ("infer_ball", "gpu"),
        )
    )
    plan = CampaignPlan(
        campaign_id="fixture",
        phase="preview",
        annotation_root=str(layout.root),
        counts=CollectionCounts(
            channels=1, videos_per_channel=1, max_clips_per_video=1
        ),
        selection=selection,
        preparation=preparation,
        code_commit="a" * 40,
        code_diff_digest="b" * 64,
        agent_model="gpt-6.1-sol",
        agent_effort="max",
        resources=ResourceBudget(
            codex_workers=1,
            additional_storage_bytes=64 * 1024**2,
            minimum_free_bytes=1,
            total_pss_bytes=2 * 1024**3,
            gpu_seconds=60,
            stages=stages,
        ),
        tasks=(
            TaskPlan(
                task="ball",
                model=ModelRef(
                    task="ball",
                    version="fixture",
                    training_weights=blob,
                    inference_weights=blob,
                    configuration=write_document(
                        layout, root / "spec.json", heatmap_annotation.checkpoint_spec()
                    ),
                ),
                inference=write_document(
                    layout, root / "inference.json", heatmap_annotation.inference()
                ),
                review=None,
                learning=None,
                products=(
                    ProductPlan(
                        product="frames",
                        dataset_task="ball_detection",
                        component="frames",
                        base_snapshot=None,
                        generation_policy=write_document(
                            layout,
                            root / "publication.json",
                            BallPublicationPolicy(source_splits=()),
                        ),
                    ),
                ),
            ),
        ),
    )
    settings = RuntimeSettings(
        queue=QueueConfiguration(
            script=str(script),
            script_digest=file_digest(script),
            directory=str(layout.repository / ".training_queue"),
            session="fixture",
            issue=1088,
        ),
        codex_binary="codex",
        codex_home=str(layout.path("cache", "codex")),
        costs=tuple(
            StageCost(
                stage=stage.stage,
                pss_bytes=128 * 1024**2,
                storage_bytes=1024**2,
                timeout_seconds=10 if stage.kind == "gpu" else 120,
                gpu_seconds=20 if stage.kind == "gpu" else 0,
            )
            for stage in stages
        ),
    )
    configuration = Configuration(
        plan=plan,
        budget=NewBudget(
            scope_id="shared",
            roots=(str(layout.repository),),
            previously_allocated_bytes=1024,
            previously_used_gpu_seconds=7,
            max_pending_per_stage=10,
        ),
        runtime=settings,
    )
    return Example(layout, configuration, blob)
