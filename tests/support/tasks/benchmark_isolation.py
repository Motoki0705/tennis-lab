from __future__ import annotations

from pathlib import Path

import pytest

from src.tasks.base.annotation.artifacts import (
    annotation_reference,
)
from src.tasks.base.annotation.benchmarks.contracts import (
    ConditionSpec,
    WorkerBinding,
)
from src.tasks.base.annotation.contracts import (
    ArtifactRef,
)
from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.plan import (
    CampaignPlan,
    save_plan,
)
from src.tasks.base.annotation.resources import (
    BudgetLimits,
    ResourceManager,
)
from tests.support.tasks.ball_detection.annotation import Environment


class Setup:
    def __init__(self, root: Path) -> None:
        self.env = Environment(root)
        self.shared = self.env.layout
        self.manager = ResourceManager.create(
            self.shared,
            scope_id="all-conditions",
            limits=BudgetLimits.from_budget(self.env.plan.resources),
            roots=(self.shared.repository,),
            previously_allocated_bytes=17,
            previously_used_gpu_seconds=7.0,
            max_pending_per_stage=50,
        )

    def condition(
        self, number: int
    ) -> tuple[CampaignPlan, ArtifactRef, AnnotationLayout]:
        env = self.env
        plan: CampaignPlan = env.plan.model_copy(
            update={
                "campaign_id": f"condition-{number}",
                "phase": "benchmark",
                "resources": env.plan.resources.model_copy(
                    update={
                        "codex_workers": number,
                        "stages": tuple(
                            stage.model_copy(update={"parallel": number})
                            for stage in env.plan.resources.stages
                        ),
                    }
                ),
            }
        )
        local = self.shared.for_benchmark(plan.campaign_id)
        ref = env.save(
            ConditionSpec(
                benchmark_id="comparison",
                condition_id=plan.campaign_id,
                plan=annotation_reference(local, save_plan(local, plan)),
                scope=self.manager.reference,
                predictions=(env.context.prediction,),
                bindings=(
                    WorkerBinding(
                        stage="review",
                        adapter="ball_review",
                        adapter_version="v1",
                        task="ball",
                    ),
                ),
                target_workers=number,
                maximum_observations=10,
            )
        )
        return plan, ref, local


@pytest.fixture
def setup(tmp_path: Path) -> Setup:
    return Setup(tmp_path / "annotation")
