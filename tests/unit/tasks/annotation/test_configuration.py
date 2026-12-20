from __future__ import annotations

import hashlib
import os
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
from src.tasks.ball_detection.generate_dataset.publishing.contracts import (
    BallPublicationPolicy,
)
from src.tasks.base.annotation.artifacts import (
    read_document,
    write_document,
)
from src.tasks.base.annotation.collection.contracts import PreparationConfig
from src.tasks.base.annotation.plan import (
    ProductPlan,
    file_digest,
)
from src.tasks.base.annotation.resources import ResourceManager
from src.tasks.player_detection.annotation.contracts import DinoInferenceConfig
from tests.support.tasks.annotation_configuration import Example
from tests.support.tasks.annotation_configuration import example as example
from tests.support.tasks.annotation_resources import (
    no_hardware_telemetry as no_hardware_telemetry,
)
from tests.support.tasks.ball_detection import heatmap_annotation
from tests.support.tasks.local_annotation import local_configuration


def test_ball_product_rejects_version_and_preserves_other_products(example: Example) -> None:
    product = example.configuration.plan.tasks[0].products[0]
    values = product.model_dump()
    assert "dataset_version" not in values
    with pytest.raises(ValueError, match="does not accept a dataset version"):
        ProductPlan.model_validate({**values, "dataset_version": "old"})
    with pytest.raises(ValueError, match="version is required"):
        ProductPlan.model_validate({**values, "dataset_task": "player_detection"})


@pytest.mark.parametrize(
    "invalid,reason",
    [("stride", "stride"), ("decoder", "Video preparation"), ("weights", "checkpoint root")],
)
def test_ball_plan_rejects_incompatible_settings_before_registration(
    example: Example, invalid: str, reason: str
) -> None:
    plan = example.configuration.plan
    task = plan.tasks[0]
    if invalid == "weights":
        spec = heatmap_annotation.checkpoint_spec().model_copy(update={"checkpoint_weights_only": False})
        ref = write_document(example.layout, example.layout.path("campaigns", "unsafe.json"), spec)
        task = task.model_copy(update={"model": task.model.model_copy(update={"configuration": ref})})
    else:
        config = heatmap_annotation.inference(jpeg=invalid == "decoder")
        if invalid == "stride":
            config = config.model_copy(update={"stride": 9})
        ref = write_document(example.layout, example.layout.path("campaigns", "invalid.json"), config)
        task = task.model_copy(update={"inference": ref})
    changed = plan.model_copy(update={"tasks": (task,)})
    with pytest.raises(ValueError, match=reason):
        configure(example.layout, example.configuration.model_copy(update={"plan": changed}))
    assert not example.layout.path("resources", "shared", "scope.json").exists()


@pytest.mark.parametrize(
    "variant", ["valid", "video_decoder", "video_output", "quality"]
)
def test_jpeg_configuration_requires_one_explicit_frame_contract(
    example: Example, variant: str
) -> None:
    layout = example.layout
    inputs = layout.path("campaigns", "jpeg-inputs")
    preparation = write_document(
        layout,
        inputs / "preparation.json",
        PreparationConfig(
            format_selector="fixture",
            retained_media="jpeg_q90",
            source_retention="delete_after_verified_frames",
            crf=None,
            preset=None,
            minimum_clip_frames=32,
            maximum_unprepared_sources=1,
        ),
    )
    inference = write_document(
        layout, inputs / "inference.json",
        heatmap_annotation.inference(jpeg=variant != "video_decoder"),
    )
    if variant in {"quality", "video_output"}:
        with pytest.raises(ValueError):
            BallPublicationPolicy.model_validate(dict(source_splits=(), **(
                {"jpeg_quality": 80} if variant == "quality" else {"image_storage": "video_q90"}
            )))
        return
    publication = write_document(layout, inputs / "publication.json", BallPublicationPolicy(source_splits=()))
    task = example.configuration.plan.tasks[0]
    plan = example.configuration.plan.model_copy(
        update={
            "preparation": preparation,
            "tasks": (
                task.model_copy(
                    update={
                        "inference": inference,
                        "products": (
                            task.products[0].model_copy(
                                update={"generation_policy": publication}
                            ),
                        ),
                    }
                ),
            ),
        }
    )
    config = example.configuration.model_copy(update={"plan": plan})
    if variant == "valid":
        assert example.receipt(configure(layout, config)).plan
    else:
        with pytest.raises(ValueError, match="JPEG preparation requires"):
            configure(layout, config)
        assert not layout.path("resources", "shared", "scope.json").exists()


@pytest.mark.parametrize("kind", ["missing", "fifo"])
def test_new_scope_rejects_unmeasurable_roots(example: Example, kind: str) -> None:
    external = example.layout.repository.with_name(
        example.layout.repository.name + ".state"
    )
    if kind == "fifo":
        os.mkfifo(external)
    assert isinstance(example.configuration.budget, NewBudget)
    configured = example.configuration.model_copy(
        update={
            "budget": example.configuration.budget.model_copy(
                update={"roots": (*example.configuration.budget.roots, str(external))}
            )
        }
    )
    with pytest.raises(ValueError, match="regular files or directories"):
        configure(example.layout, configured)
    assert not example.layout.path("campaigns", "fixture", "configuration").exists()


def test_file_inventory_does_not_cover_a_codex_home(example: Example) -> None:
    external = example.layout.repository.with_name(
        example.layout.repository.name + ".state"
    )
    external.write_text("a file cannot contain Codex state")
    assert isinstance(example.configuration.budget, NewBudget)
    configured = example.configuration.model_copy(
        update={
            "budget": example.configuration.budget.model_copy(
                update={"roots": (*example.configuration.budget.roots, str(external))}
            ),
            "runtime": example.configuration.runtime.model_copy(
                update={"codex_home": str(external / "codex")}
            ),
        }
    )
    with pytest.raises(ValueError, match="inside the resource inventory"):
        configure(example.layout, configured)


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


@pytest.mark.parametrize(
    ("kind", "gpu_seconds"), [("cpu", 0), ("io", 0), ("gpu", 0), ("cpu", 20)]
)
def test_player_inference_requires_gpu_reservation_before_freezing_configuration(
    example: Example, kind: str, gpu_seconds: float
) -> None:
    data = example.configuration.model_dump()
    task = data["plan"]["tasks"][0]
    task["task"] = task["model"]["task"] = "player"
    task["products"][0].update(
        product="bbox", dataset_task="player_detection", dataset_version="fixture", component="bbox"
    )
    inference = write_document(
        example.layout,
        example.layout.path("campaigns", "inputs", "player-inference.json"),
        DinoInferenceConfig(
            confidence_threshold=0.5, short_side=800, max_long_side=1333
        ),
    )
    task["inference"] = inference.model_dump()
    data["plan"]["resources"]["stages"][-1]["stage"] = "infer_player"
    data["runtime"]["costs"][-1]["stage"] = "infer_player"
    valid = Configuration.model_validate(data)
    data["plan"]["resources"]["stages"][-1]["kind"] = kind
    data["runtime"]["costs"][-1]["gpu_seconds"] = gpu_seconds
    invalid = Configuration.model_validate(data)

    with pytest.raises(ValueError, match="GPU|stage kinds"):
        configure(example.layout, invalid)
    assert not example.layout.path("resources").exists()
    assert not example.layout.path("campaigns", valid.plan.campaign_id).exists()

    reference = configure(example.layout, valid)
    receipt = example.receipt(reference)
    assert read_document(example.layout, receipt.request, Configuration) == valid
    runtime = read_document(example.layout, receipt.runtime, Runtime)
    assert runtime.cost("infer_player").gpu_seconds == 20
    assert configure(example.layout, valid) == reference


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
