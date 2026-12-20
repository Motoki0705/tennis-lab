from __future__ import annotations

import json
import sys

import pytest

from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.plan import CampaignPlan
from src.tasks.base.annotation.resources import (
    BudgetLimits,
    CapacityUnavailable,
    ResourceManager,
)
from src.tasks.base.annotation.workers.pool import WorkerPool
from tests.support.tasks.annotation_workers import (
    Setup,
)
from tests.support.tasks.annotation_workers import (
    no_hardware_telemetry as no_hardware_telemetry,
)
from tests.support.tasks.annotation_workers import resource_pool as resource_pool
from tests.support.tasks.annotation_workers import setup as setup


def test_supervisor_test_clock_is_rejected_before_production_admission(
    setup: Setup,
) -> None:
    production_layout = AnnotationLayout(
        setup.layout.repository,
        setup.layout.repository / "outputs/chat_annotation",
        "production",
    )
    plan = setup.plan.model_copy(
        update={"annotation_root": str(production_layout.root)}
    )
    with pytest.raises(ValueError, match="test commands/clocks are forbidden"):
        WorkerPool(production_layout, plan, (setup.adapter,), test_clock=True)


def test_worker_budget_admission_precedes_process_launch(setup: Setup) -> None:
    raw = setup.plan.model_dump(mode="json")
    raw["resources"]["minimum_free_bytes"] = 1
    plan = CampaignPlan.model_validate_json(json.dumps(raw))
    resources = ResourceManager.create(
        setup.layout,
        scope_id="workers",
        limits=BudgetLimits.from_budget(plan.resources),
        roots=(setup.layout.repository,),
        previously_allocated_bytes=0,
        previously_used_gpu_seconds=0.0,
        max_pending_per_stage=2,
    )
    pool = WorkerPool(
        setup.layout,
        plan,
        (setup.adapter,),
        test_command=(sys.executable, str(setup.script)),
        resources=resources,
        worker_pss_bytes=30 * 1024**3,
        worker_storage_bytes=0,
    )
    with pytest.raises(CapacityUnavailable, match="PSS"):
        pool.start(setup.request)
    assert setup.launches() == 0
    assert resources.status()["requests"][0]["reason"] == "PSS reservations do not fit"
