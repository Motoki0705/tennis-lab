from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from src.tasks.annotation.configuration import (
    Configuration,
    ExistingBudget,
    NewBudget,
    configure,
    configure_local_videos,
)
from src.tasks.annotation.contracts import Runtime
from src.tasks.annotation.controller import Controller
from src.tasks.base.annotation.artifacts import (
    read_document,
)
from src.tasks.base.annotation.plan import (
    file_digest,
)
from src.tasks.base.annotation.resources import ResourceManager
from tests.support.tasks.annotation_configuration import Example
from tests.support.tasks.annotation_configuration import example as example
from tests.support.tasks.annotation_resources import (
    no_hardware_telemetry as no_hardware_telemetry,
)
from tests.support.tasks.local_annotation import local_configuration


def test_existing_scope_mismatch_is_rejected_before_new_campaign_is_saved(
    example: Example,
) -> None:
    configure(example.layout, example.configuration)
    assert isinstance(example.configuration.budget, NewBudget)
    changed = example.configuration.model_copy(
        update={
            "plan": example.configuration.plan.model_copy(
                update={"campaign_id": "changed"}
            ),
            "budget": example.configuration.budget.model_copy(
                update={"previously_used_gpu_seconds": 0.0}
            ),
        }
    )
    with pytest.raises(ValueError, match="existing resource scope differs"):
        configure(example.layout, changed)
    assert not example.layout.path("campaigns", "changed").exists()


@pytest.mark.parametrize(
    "damage",
    ["missing_cost", "gpu_kind", "pss", "codex_home", "queue", "selection", "root",
     "blank_cost", "blank_gpu", "blank_pts", "blank_bytes", "blank_overlap", "blank_model", "blank_queue"],
)
def test_invalid_configuration_does_not_create_budget_or_plan(
    example: Example, damage: str
) -> None:
    if damage.startswith("blank_"):
        local = local_configuration(example.layout)
        if damage == "blank_model":
            local = local.model_copy(update={"campaign": example.configuration.plan.model_copy(update={"phase": "production"})})
        elif damage == "blank_queue":
            local = local.model_copy(update={"runtime": example.configuration.runtime})
        elif damage == "blank_cost":
            local = local.model_copy(update={"runtime": local.runtime.model_copy(update={"costs": local.runtime.costs[:1]})})
        elif damage == "blank_gpu":
            costs = (local.runtime.costs[0].model_copy(update={"gpu_seconds": 1.0}), local.runtime.costs[1])
            local = local.model_copy(update={"runtime": local.runtime.model_copy(update={"costs": costs})})
        elif damage == "blank_bytes":
            Path(local.videos[0].path).write_bytes(b"same input was replaced")
        elif damage == "blank_overlap":
            local = local.model_copy(update={"videos": (local.videos[0], local.videos[0])})
        else:
            assert damage == "blank_pts"
            video = local.videos[0]
            expected = video.annotation
            expected = expected.model_copy(update={"frames": (expected.frames[0].model_copy(update={"pts": expected.frames[0].pts + 1}), *expected.frames[1:])})
            local = local.model_copy(update={"videos": (video.model_copy(update={"annotation": expected}), *local.videos[1:])})
        with pytest.raises(ValueError):
            configure_local_videos(example.layout, local)
        assert not example.layout.path("resources", "local-scope", "scope.json").exists()
        assert not example.layout.path("campaigns", "local-fixture").exists()
        assert not example.layout.path("clips").exists()
        return
    data = example.configuration
    if damage == "missing_cost":
        data = data.model_copy(
            update={
                "runtime": data.runtime.model_copy(
                    update={"costs": data.runtime.costs[:-1]}
                )
            }
        )
    elif damage == "gpu_kind":
        costs = (
            *data.runtime.costs[:-1],
            data.runtime.costs[-1].model_copy(update={"gpu_seconds": 0}),
        )
        data = data.model_copy(
            update={"runtime": data.runtime.model_copy(update={"costs": costs})}
        )
    elif damage == "pss":
        costs = (
            data.runtime.costs[0].model_copy(update={"pss_bytes": 3 * 1024**3}),
            *data.runtime.costs[1:],
        )
        data = data.model_copy(
            update={"runtime": data.runtime.model_copy(update={"costs": costs})}
        )
    elif damage == "codex_home":
        data = data.model_copy(
            update={
                "runtime": data.runtime.model_copy(
                    update={
                        "codex_home": str(
                            example.layout.repository.parent / "unmeasured"
                        )
                    }
                )
            }
        )
    elif damage == "queue":
        data = data.model_copy(
            update={
                "runtime": data.runtime.model_copy(
                    update={
                        "queue": data.runtime.queue.model_copy(
                            update={"script_digest": "0" * 64}
                        )
                    }
                )
            }
        )
    elif damage == "selection":
        data = data.model_copy(
            update={"plan": data.plan.model_copy(update={"selection": example.blob})}
        )
    elif damage == "root":
        data = data.model_copy(
            update={
                "budget": NewBudget(
                    scope_id="invalid",
                    roots=(str(example.layout.repository / "absent"),),
                    previously_allocated_bytes=0,
                    previously_used_gpu_seconds=0,
                    max_pending_per_stage=1,
                )
            }
        )
    with pytest.raises(ValueError):
        configure(example.layout, data)
    assert not example.layout.path("resources").exists()
    assert not example.layout.path("campaigns", data.plan.campaign_id).exists()


@pytest.mark.parametrize("field", ["previously_allocated_bytes", "previously_used_gpu_seconds"])
@pytest.mark.parametrize("recovery", ["create", "reuse"])
def test_scope_input_conflict_allows_corrected_configuration(
    example: Example, field: str, recovery: str
) -> None:
    original = example.configuration
    assert isinstance(original.budget, NewBudget)
    first = example.receipt(configure(example.layout, original))
    resources = ResourceManager(example.layout, first.scope)
    baseline = example.layout.artifact_path(resources.scope.baseline)
    inode, digest = baseline.stat().st_ino, file_digest(baseline)
    plan = original.plan.model_copy(update={"campaign_id": "next"})
    conflicting = original.model_copy(
        update={
            "plan": plan,
            "budget": original.budget.model_copy(update={field: 0}),
        }
    )
    with pytest.raises(ValueError, match="existing resource scope differs"):
        configure(example.layout, conflicting)
    assert not example.layout.path("campaigns", "next").exists()
    corrected = original.model_copy(
        update={
            "plan": plan,
            "budget": original.budget
            if recovery == "create"
            else ExistingBudget(scope=first.scope),
        }
    )
    reference = configure(example.layout, corrected)
    receipt = example.receipt(reference)
    assert receipt.scope == first.scope
    assert read_document(example.layout, receipt.request, Configuration) == corrected
    assert configure(example.layout, corrected) == reference
    assert baseline.stat().st_ino == inode and file_digest(baseline) == digest


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("agent_model", "unapproved-model"),
        *(("agent_effort", value) for value in ("low", "medium", "high", "xhigh", "ultra")),
    ],
)
def test_configuration_rejects_undecided_worker_before_budget_or_plan(
    example: Example, field: str, value: str
) -> None:
    data = example.configuration.model_copy(
        update={"plan": example.configuration.plan.model_copy(update={field: value})}
    )
    with pytest.raises(ValueError, match="agent_model|user decision"):
        configure(example.layout, data)
    assert not example.layout.path("resources").exists()
    assert not example.layout.path("campaigns", data.plan.campaign_id).exists()
    assert not example.layout.registry.exists()


def test_code_update_refuses_live_resource_owner(
    example: Example, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.tasks.annotation.code_update import update_code
    from src.tasks.base.annotation.resources import ResourceRequest

    configured = example.receipt(configure(example.layout, example.configuration))
    controller = Controller(
        example.layout, read_document(example.layout, configured.runtime, Runtime)
    )
    monkeypatch.setattr(
        "src.tasks.annotation.code_update.checkout_identity",
        lambda _: ("c" * 40, hashlib.sha256(b"").hexdigest()),
    )
    request = ResourceRequest(
        request_id="live-before-code-update",
        plan=configured.plan,
        stage="acquire",
        pss_bytes=1024,
        storage_bytes=1024,
        gpu_seconds=0.0,
    )
    with (
        controller.resources.lease(request),
        pytest.raises(ValueError, match="stop and drain"),
    ):
        update_code(
            controller,
            configured.runtime,
            example.blob,
            reason="synthetic live guard",
        )
    assert not list(
        example.layout.path(
            "campaigns", controller.plan.campaign_id, "code-updates"
        ).glob("*/result.json")
    )
