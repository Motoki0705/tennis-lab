from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.tasks.base.annotation.artifacts import (
    annotation_reference,
    write_asset,
)
from src.tasks.base.annotation.contracts import ArtifactRef
from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.plan import CampaignPlan, save_plan
from src.tasks.base.annotation.resources import (
    BudgetLimits,
    ResourceManager,
    ResourceRequest,
)
from src.tasks.base.annotation.resources.contracts import GPUUsage


@pytest.fixture(autouse=True)
def no_hardware_telemetry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "src.tasks.base.annotation.resources.scheduler.gpu_usage",
        lambda _pids: GPUUsage(
            status="unavailable",
            owned_vram_bytes=None,
            device_vram_bytes=None,
            maximum_utilization_percent=None,
            reason="synthetic resource tests do not query a GPU",
        ),
    )


def make_plan(
    layout: AnnotationLayout, name: str = "fixture", /, **limits: int | None
) -> CampaignPlan:
    ref = write_asset(
        layout, layout.path("campaigns", "inputs", "fixture.txt"), b"resource fixture"
    ).model_dump()
    result: CampaignPlan = CampaignPlan.model_validate_json(
        json.dumps(
            {
                "campaign_id": name,
                "phase": "preview",
                "annotation_root": str(layout.root),
                "counts": {
                    "channels": 1,
                    "videos_per_channel": 1,
                    "max_clips_per_video": 1,
                },
                "selection": ref,
                "preparation": ref,
                "code_commit": "a" * 40,
                "code_diff_digest": "b" * 64,
                "agent_model": "gpt-6.1-sol",
                "agent_effort": "max",
                "resources": {
                    "codex_workers": 2,
                    "additional_storage_bytes": 100_000_000,
                    "minimum_free_bytes": 1,
                    "total_pss_bytes": 1024**3,
                    "gpu_seconds": 100,
                    "stages": [
                        {
                            "stage": stage,
                            "kind": kind,
                            "parallel": 1,
                            "threads_per_process": 1,
                        }
                        for stage, kind in [
                            ("review", "codex"),
                            ("screen", "codex"),
                            ("decode", "cpu"),
                            ("gpu", "gpu"),
                        ]
                    ],
                    **limits,
                },
                "tasks": [
                    {
                        "task": "fixture",
                        "model": {
                            "task": "fixture",
                            "version": "v1",
                            "training_weights": ref,
                            "inference_weights": ref,
                            "configuration": ref,
                        },
                        "inference": ref,
                        "review": None,
                        "learning": None,
                        "products": [
                            {
                                "product": "fixture",
                                "dataset_task": "fixture",
                                "dataset_version": "v1",
                                "component": "frames",
                                "base_snapshot": None,
                                "generation_policy": ref,
                            }
                        ],
                    }
                ],
            }
        )
    )

    return result


def manager(
    layout: AnnotationLayout,
    plan: CampaignPlan,
    *,
    pending: int = 2,
    prepaid: int = 0,
    free_space_mounts: tuple[Path, ...] = (),
) -> ResourceManager:
    return ResourceManager.create(
        layout,
        scope_id="all-cycles",
        limits=BudgetLimits.from_budget(plan.resources),
        roots=(layout.repository,),
        previously_allocated_bytes=prepaid,
        previously_used_gpu_seconds=0.0,
        max_pending_per_stage=pending,
        free_space_mounts=free_space_mounts,
    )


def request(
    layout: AnnotationLayout,
    plan: CampaignPlan,
    name: str,
    *,
    stage: str = "review",
    pss: int = 1024,
    storage: int = 0,
    gpu: float = 0.0,
) -> ResourceRequest:
    return ResourceRequest(
        request_id=name,
        plan=annotation_reference(layout, save_plan(layout, plan)),
        stage=stage,
        pss_bytes=pss,
        storage_bytes=storage,
        gpu_seconds=gpu,
    )


def retained(guard: ResourceManager) -> set[ArtifactRef]:
    return {
        reference
        for record in guard.storage.catalog.snapshot().protections
        for reference in record.references
    }


def attempt_is_protected(guard: ResourceManager, item: ResourceRequest) -> bool:
    return any(
        record.protection_id == "resource-attempt-v1-" + guard.key(item)
        for record in guard.storage.catalog.snapshot().protections
    )
