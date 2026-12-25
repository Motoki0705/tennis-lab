from __future__ import annotations

from pathlib import Path

import pytest

from src.tasks.annotation.contracts import (
    HistoryManifest,
    Runtime,
    StageCost,
)
from src.tasks.annotation.jobs import Operations
from src.tasks.base.annotation.artifacts import (
    annotation_reference,
    write_document,
)
from src.tasks.base.annotation.contracts import ArtifactRef, ModelRef
from src.tasks.base.annotation.execution.contracts import (
    QueueConfiguration,
)
from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.plan import (
    CampaignPlan,
    CollectionCounts,
    ProductPlan,
    ResourceBudget,
    StageCapacity,
    TaskPlan,
    file_digest,
    save_plan,
)
from src.tasks.base.annotation.resources import (
    BudgetLimits,
    ResourceManager,
)
from src.tasks.base.annotation.resources.contracts import GPUUsage


@pytest.fixture
def operations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Operations, ArtifactRef]:
    monkeypatch.setattr(
        "src.tasks.base.annotation.resources.scheduler.gpu_usage",
        lambda _pids: GPUUsage(
            status="unavailable",
            owned_vram_bytes=None,
            device_vram_bytes=None,
            maximum_utilization_percent=None,
            reason="synthetic job tests do not query a GPU",
        ),
    )
    layout = AnnotationLayout.testing(tmp_path / "annotation")
    manifest = write_document(
        layout, layout.path("campaigns", "history.json"), HistoryManifest(entries=())
    )
    plan = CampaignPlan(
        campaign_id="backlog",
        phase="preview",
        annotation_root=str(layout.root),
        counts=CollectionCounts(
            channels=1, videos_per_channel=1, max_clips_per_video=1
        ),
        selection=manifest,
        preparation=manifest,
        code_commit="a" * 40,
        code_diff_digest="b" * 64,
        agent_model="gpt-6.1-sol",
        agent_effort="max",
        resources=ResourceBudget(
            codex_workers=1,
            additional_storage_bytes=64 * 1024**2,
            minimum_free_bytes=1,
            # Backlog recovery must have room for libraries retained by a
            # full-suite pytest worker, in addition to the stage reservation.
            total_pss_bytes=8 * 1024**3,
            gpu_seconds=60,
            stages=(
                StageCapacity(
                    stage="history", kind="io", parallel=1, threads_per_process=1
                ),
                StageCapacity(
                    stage="infer_ball", kind="gpu", parallel=1, threads_per_process=1
                ),
                StageCapacity(
                    stage="render", kind="cpu", parallel=1, threads_per_process=1
                ),
            ),
        ),
        tasks=(
            TaskPlan(
                task="ball",
                model=ModelRef(
                    task="ball",
                    version="fixture",
                    training_weights=manifest,
                    inference_weights=manifest,
                    configuration=manifest,
                ),
                inference=manifest,
                review=None,
                learning=None,
                products=(
                    ProductPlan(
                        product="frames",
                        dataset_task="ball_detection",
                        component="frames",
                        base_snapshot=None,
                        generation_policy=manifest,
                    ),
                ),
            ),
        ),
    )
    resources = ResourceManager.create(
        layout,
        scope_id="backlog",
        limits=BudgetLimits.from_budget(plan.resources),
        roots=(layout.repository,),
        previously_allocated_bytes=0,
        previously_used_gpu_seconds=0,
        max_pending_per_stage=1,
    )
    script = tmp_path / "queue.sh"
    script.write_text("# synthetic --idempotency-key\n")
    runtime = Runtime(
        plan=annotation_reference(layout, save_plan(layout, plan)),
        scope=resources.reference,
        queue=QueueConfiguration(
            script=str(script),
            script_digest=file_digest(script),
            directory=str(tmp_path / ".training_queue"),
            session="fixture",
            issue=1088,
        ),
        codex_binary="codex",
        codex_home=str(layout.path("cache", "codex")),
        costs=tuple(
            StageCost(
                stage=stage.stage,
                pss_bytes=512 * 1024**2,
                storage_bytes=1024**2,
                timeout_seconds=15 if stage.kind == "gpu" else 120,
                gpu_seconds=30 if stage.kind == "gpu" else 0,
            )
            for stage in plan.resources.stages
        ),
    )
    return Operations(layout, runtime, plan, resources), manifest
