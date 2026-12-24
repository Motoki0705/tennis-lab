from __future__ import annotations

import time
from pathlib import Path

from src.tasks.annotation.contracts import (
    OperationInput,
    Runtime,
    StageCost,
)
from src.tasks.annotation.jobs import Operations
from src.tasks.base.annotation.artifacts import (
    read_document,
)
from src.tasks.base.annotation.execution.contracts import QueueConfiguration
from src.tasks.base.annotation.images.contracts import (
    RenderReceipt,
)
from src.tasks.base.annotation.plan import file_digest
from src.tasks.base.annotation.resources import BudgetLimits, ResourceManager
from tests.support.tasks.prediction_preview import operation, prepared


def test_preview_runs_in_resource_owned_cpu_subprocess(tmp_path: Path) -> None:
    env, prediction, plan = prepared(tmp_path, "player")
    resources = ResourceManager.create(
        env.layout,
        scope_id="preview",
        limits=BudgetLimits.from_budget(env.plan.resources),
        roots=(env.layout.repository,),
        previously_allocated_bytes=0,
        previously_used_gpu_seconds=0,
        max_pending_per_stage=2,
    )
    script = env.layout.repository / "queue.sh"
    script.write_text("# fixture --idempotency-key\n")
    runtime = Runtime(
        plan=plan,
        scope=resources.reference,
        queue=QueueConfiguration(
            script=str(script),
            script_digest=file_digest(script),
            directory=str(env.layout.repository / ".training_queue"),
            session="fixture",
            issue=1088,
        ),
        codex_binary="codex",
        codex_home=str(env.layout.path("cache", "codex")),
        costs=(
            StageCost(
                stage="render",
                pss_bytes=2 * 1024**3,
                storage_bytes=1024**2,
                timeout_seconds=120,
                gpu_seconds=0.0,
            ),
        ),
    )
    jobs = Operations(env.layout, runtime, env.plan, resources)
    data = OperationInput(plan=plan, operation=operation(prediction, "player"))
    deadline = time.monotonic() + 120
    state = jobs.operation(data)
    while (
        state["state"] in {"pending", "running", "draining", "waiting"}
        and time.monotonic() < deadline
    ):
        time.sleep(0.1)
        state = jobs.operation(data)
    assert state["state"] == "succeeded", state
    receipt = jobs.receipt(state)
    assert read_document(env.layout, receipt.results[0], RenderReceipt).tiles
    assert jobs.operation(data) == state
    sample = resources.sample()
    assert (
        sample.gpu_charged_seconds
        == sample.gpu_active_seconds
        == sample.gpu_reserved_seconds
        == 0
    )
