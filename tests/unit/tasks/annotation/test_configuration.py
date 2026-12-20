from __future__ import annotations

import os

import pytest

from src.tasks.annotation.configuration import (
    Configuration,
    NewBudget,
    configure,
)
from src.tasks.annotation.contracts import Runtime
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
)
from src.tasks.player_detection.annotation.contracts import DinoInferenceConfig
from tests.support.tasks.annotation_configuration import Example
from tests.support.tasks.annotation_configuration import example as example
from tests.support.tasks.annotation_resources import (
    no_hardware_telemetry as no_hardware_telemetry,
)
from tests.support.tasks.ball_detection import heatmap_annotation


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
