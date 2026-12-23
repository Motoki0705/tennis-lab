from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from src.tasks.base.annotation.artifacts import (
    write_asset,
)
from src.tasks.base.annotation.contracts import ArtifactRef
from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.plan import CampaignPlan
from src.tasks.base.annotation.resources import (
    BudgetLimits,
    ResourceManager,
)
from src.tasks.base.annotation.resources.contracts import GPUUsage
from src.tasks.base.annotation.telemetry.contracts import RenderedImage
from src.tasks.base.annotation.workers.contracts import (
    ExitReceipt,
    PreparedWorker,
    WorkOutcome,
    WorkRequest,
)
from src.tasks.base.annotation.workers.pool import WorkerPool


@pytest.fixture(autouse=True)
def no_hardware_telemetry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "src.tasks.base.annotation.resources.scheduler.gpu_usage",
        lambda _pids: GPUUsage(
            status="unavailable",
            owned_vram_bytes=None,
            device_vram_bytes=None,
            maximum_utilization_percent=None,
            reason="synthetic worker tests do not query a GPU",
        ),
    )


@dataclass
class Adapter:
    name: str = "fixture"
    version: str = "v1"
    validations: int = 0
    outcome: str = "complete"
    adopt: bool = False
    expects_telemetry: bool = False
    dependencies: tuple[ArtifactRef, ...] = ()

    def input_references(
        self,
        layout: AnnotationLayout,
        plan: CampaignPlan,
        request: WorkRequest,
    ) -> tuple[ArtifactRef, ...]:
        return self.dependencies

    def prepare(
        self,
        layout: AnnotationLayout,
        plan: CampaignPlan,
        request: WorkRequest,
        directory: Path,
        *,
        timeout_seconds: float,
    ) -> PreparedWorker:
        del plan, request, timeout_seconds
        return PreparedWorker(
            prompt=write_asset(layout, directory / "prompt.md", b"fixture only"),
            inputs=(write_asset(layout, directory / "context.txt", b"attempt input"),),
        )

    def validate(
        self,
        layout: AnnotationLayout,
        plan: CampaignPlan,
        request: WorkRequest,
        directory: Path,
        result: ArtifactRef,
        execution: ExitReceipt,
        telemetry: ArtifactRef | None,
    ) -> WorkOutcome:
        del plan, request
        assert (telemetry is not None) == self.expects_telemetry
        self.validations += 1
        assert execution.status == "succeeded"
        if json.loads(layout.artifact_path(result).read_text()) != {"fixture": True}:
            raise ValueError("fixture labels failed their mechanical validation")
        receipt = write_asset(
            layout, directory / "validated.json", b'{"fixture_validated":true}\n'
        )
        outcome: WorkOutcome = WorkOutcome.model_validate_json(
            json.dumps(
                {
                    "status": self.outcome,
                    "receipt": receipt.model_dump(),
                    "adoption": receipt.model_dump() if self.adopt else None,
                    "reason": None
                    if self.outcome == "complete"
                    else "fixture remains unresolved",
                }
            )
        )
        return outcome

    def telemetry_images(
        self,
        layout: AnnotationLayout,
        plan: CampaignPlan,
        request: WorkRequest,
        directory: Path,
    ) -> tuple[RenderedImage, ...]:
        del layout, plan, request, directory
        return ()

    def tool_evidence(self, *args: Any) -> None:
        return None

    def classify_tool(self, name: str | None, raw_input: str) -> str:
        del name, raw_input
        return "fixture"


@dataclass
class Setup:
    layout: AnnotationLayout
    plan: CampaignPlan
    adapter: Adapter
    request: WorkRequest
    script: Path

    def pool(
        self, *, timeout: float = 120, plan: CampaignPlan | None = None
    ) -> WorkerPool:
        return WorkerPool(
            self.layout,
            plan or self.plan,
            (self.adapter,),
            timeout_seconds=timeout,
            test_command=(sys.executable, str(self.script)),
        )

    def program(
        self, *, delay: float = 0.0, quota: bool = False, invalid: bool = False
    ) -> None:
        body = f"""import json, pathlib, sys, time
sys.stdin.read()
with pathlib.Path({str(self.script.parent / "launches.txt")!r}).open('a') as handle:
    handle.write('launched\\n')
print(json.dumps({{"type":"thread.started","thread_id":"fixture-thread"}}), flush=True)
time.sleep({delay!r})
pathlib.Path('result.json').write_text(json.dumps({{"fixture":{not invalid!r}}}))
print(json.dumps({{"type":"error","message":"usage limit reached"}}) if {quota!r} else json.dumps({{"type":"turn.completed","usage":{{}}}}), flush=True)
"""
        self.script.write_text(body)

    def launches(self) -> int:
        path = self.script.parent / "launches.txt"
        return len(path.read_text().splitlines()) if path.exists() else 0


def plan_for(
    layout: AnnotationLayout, reference: ArtifactRef, name: str = "fixture"
) -> CampaignPlan:
    ref = reference.model_dump()
    plan: CampaignPlan = CampaignPlan.model_validate_json(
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
                    "codex_workers": 1,
                    "additional_storage_bytes": 30 * 1024**3,
                    "minimum_free_bytes": 30 * 1024**3,
                    "total_pss_bytes": 22 * 1024**3,
                    "gpu_seconds": 43200,
                    "stages": [
                        {
                            "stage": "review",
                            "kind": "codex",
                            "parallel": 1,
                            "threads_per_process": 1,
                        }
                    ],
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
    return plan


@pytest.fixture
def setup(tmp_path: Path) -> Setup:
    layout = AnnotationLayout.testing(tmp_path / "annotation")
    reference = write_asset(
        layout, layout.path("campaigns", "inputs", "payload.txt"), b"fixture"
    )
    request = WorkRequest(
        adapter="fixture",
        adapter_version="v1",
        stage="review",
        subject_id="c" * 64,
        payload=reference,
        inputs=(reference,),
    )
    result = Setup(
        layout,
        plan_for(layout, reference),
        Adapter(),
        request,
        layout.path("campaigns", "inputs", "fake_worker.py"),
    )
    result.program()
    return result


def directory(pool: WorkerPool, request: WorkRequest) -> Path:
    _, launch = pool._launch(pool.ledger.task(request.work_id))
    return Path(launch.directory)


def protected(pool: WorkerPool) -> set[ArtifactRef]:
    return {
        reference
        for record in pool.ledger.storage.catalog.snapshot().protections
        for reference in record.references
    }


@pytest.fixture(params=[False, True], ids=["shared", "benchmark"])
def resource_pool(setup: Setup, request: pytest.FixtureRequest) -> WorkerPool:
    raw = setup.plan.model_dump(mode="json")
    raw["resources"]["minimum_free_bytes"] = 1
    if request.param:
        raw["phase"] = "benchmark"
        raw["tasks"][0]["review"] = {
            key: setup.request.payload.model_dump()
            for key in ("policy", "preview_evidence", "decision")
        }
    plan = CampaignPlan.model_validate_json(json.dumps(raw))
    resources = ResourceManager.create(
        setup.layout,
        scope_id="interrupted-workers",
        limits=BudgetLimits.from_budget(plan.resources),
        roots=(setup.layout.repository,),
        previously_allocated_bytes=0,
        previously_used_gpu_seconds=0.0,
        max_pending_per_stage=1,
    )
    layout = setup.layout
    if request.param:
        layout = layout.for_benchmark(plan.campaign_id)
    return WorkerPool(
        layout,
        plan,
        (setup.adapter,),
        test_command=(sys.executable, str(setup.script)),
        resources=resources,
        worker_pss_bytes=128 * 1024**2,
        worker_storage_bytes=1024**2,
    )
