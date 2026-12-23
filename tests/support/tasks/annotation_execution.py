import json
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from src.tasks.base.annotation.artifacts import (
    annotation_reference,
    write_asset,
)
from src.tasks.base.annotation.contracts import ArtifactRef
from src.tasks.base.annotation.execution.contracts import (
    QueueConfiguration,
    StageLaunch,
)
from src.tasks.base.annotation.execution.runner import (
    StageRunner,
)
from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.plan import (
    CampaignPlan,
    file_digest,
    save_plan,
)
from src.tasks.base.annotation.resources import (
    BudgetLimits,
    ResourceManager,
    ResourceRequest,
)
from src.tasks.base.annotation.resources.measurements import process_usage
from src.tasks.base.annotation.workers.processes import process_snapshot
from src.utils.paths import PROJECT_ROOT


@pytest.fixture
def setup(tmp_path: Path) -> tuple[AnnotationLayout, ResourceManager, StageLaunch]:
    layout = AnnotationLayout.testing(tmp_path / "annotation")
    controller = process_snapshot(os.getpid())
    assert controller is not None
    controller_pss = sum(
        item.pss_bytes for item in process_usage((), (controller[0],))
    )
    ref = write_asset(layout, layout.path("campaigns", "input.txt"), b"fixture")
    plan = CampaignPlan.model_validate_json(
        json.dumps(
            {
                "campaign_id": "execution",
                "phase": "preview",
                "annotation_root": str(layout.root),
                "counts": {
                    "channels": 1,
                    "videos_per_channel": 1,
                    "max_clips_per_video": 1,
                },
                "selection": ref.model_dump(),
                "preparation": ref.model_dump(),
                "code_commit": "a" * 40,
                "code_diff_digest": "b" * 64,
                "agent_model": "gpt-6.1-sol",
                "agent_effort": "max",
                "resources": {
                    "codex_workers": 1,
                    "additional_storage_bytes": 100_000_000,
                    "minimum_free_bytes": 1,
                    # StageRunner observes this pytest process. Keep the same
                    # reservation headroom after imports from the full suite.
                    "total_pss_bytes": controller_pss + 2 * 1024**3,
                    "gpu_seconds": 60,
                    "stages": [
                        {
                            "stage": name,
                            "kind": name,
                            "parallel": 1,
                            "threads_per_process": 1,
                        }
                        for name in ("cpu", "gpu")
                    ],
                },
                "tasks": [
                    {
                        "task": "fixture",
                        "model": {
                            "task": "fixture",
                            "version": "v1",
                            "training_weights": ref.model_dump(),
                            "inference_weights": ref.model_dump(),
                            "configuration": ref.model_dump(),
                        },
                        "inference": ref.model_dump(),
                        "review": None,
                        "learning": None,
                        "products": [
                            {
                                "product": "frames",
                                "dataset_task": "fixture",
                                "dataset_version": "v1",
                                "component": "frames",
                                "base_snapshot": None,
                                "generation_policy": ref.model_dump(),
                            }
                        ],
                    }
                ],
            }
        )
    )
    manager = ResourceManager.create(
        layout,
        scope_id="execution",
        limits=BudgetLimits.from_budget(plan.resources),
        roots=(layout.repository,),
        previously_allocated_bytes=0,
        previously_used_gpu_seconds=0.0,
        max_pending_per_stage=5,
    )
    launch = StageLaunch(
        scope=manager.reference,
        resource=ResourceRequest(
            request_id="operation",
            plan=annotation_reference(layout, save_plan(layout, plan)),
            stage="cpu",
            pss_bytes=100_000_000,
            storage_bytes=100_000,
            gpu_seconds=0.0,
        ),
        command=(sys.executable, "-c", "print('completed')"),
        code_root=str(PROJECT_ROOT),
        timeout_seconds=120,
        test_root=str(layout.root),
    )
    return layout, manager, launch


def queue_config(layout: AnnotationLayout) -> QueueConfiguration:
    script = layout.repository / "training_queue.sh"
    script.write_text("# fixture queue protocol --idempotency-key\n")
    return QueueConfiguration(
        script=str(script),
        script_digest=file_digest(script),
        directory=str(layout.repository / ".training_queue"),
        session="fixture-session",
        issue=1088,
    )


def gpu_launch(launch: StageLaunch, queue: QueueConfiguration) -> StageLaunch:
    """Turn a CPU stage into a queued GPU stage.

    A GPU reservation must outlast the stage by ten seconds of teardown.
    """
    return launch.model_copy(
        update={
            "queue": queue,
            "timeout_seconds": 20.0,
            "resource": launch.resource.model_copy(
                update={"stage": "gpu", "gpu_seconds": 30.0}
            ),
        }
    )


def wait_for(predicate: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("queue transition did not complete")


def wait_exit(runner: StageRunner, ref: ArtifactRef) -> dict[str, object]:
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        state: dict[str, object] = runner.status(ref)
        if state["state"] not in {
            "running",
            "unfinished",
            "queued",
            "draining",
            "waiting",
        }:
            return state
        time.sleep(0.02)
    raise AssertionError("stage supervisor did not exit")
