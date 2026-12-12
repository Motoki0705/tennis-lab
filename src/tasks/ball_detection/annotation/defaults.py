"""Freeze the standard scene detector once, before registering a new campaign."""

from pathlib import Path

import yaml

from src.tasks.base.annotation.artifacts import file_reference, write_document
from src.tasks.base.annotation.contracts import ArtifactRef, ModelRef
from src.tasks.base.annotation.paths import AnnotationLayout
from src.utils.configuration import PathRole
from src.utils.paths import PROJECT_ROOT

from .contracts import ConvNeXtCheckpointSpec, Decoder, Device, InferenceConfig


def pin_scene_defaults(
    layout: AnnotationLayout, *, device: Device, decode: Decoder
) -> tuple[ModelRef, ArtifactRef]:
    """Return the ball task's model and inference references for the frozen plan."""
    pipeline = PROJECT_ROOT / "src/tennis_scene/configs/pipeline.yaml"
    scene = yaml.safe_load(pipeline.read_text())["ball_detection"]
    if scene["method"] != "model" or scene["checkpoint_strict"] is not True:
        raise ValueError("Annotation requires strict scene model loading")
    spec = ConvNeXtCheckpointSpec(
        model_type=scene["model_type"],
        input_channels=scene["input_channels"],
        num_frames=scene["num_frames"],
        image_size=tuple(scene["image_size"]),
        normalize_imagenet=scene["normalize_imagenet"],
        checkpoint_weights_only=scene["checkpoint_weights_only"],
    )
    config = InferenceConfig(
        stride=scene["window_stride"],
        overlap_policy=scene["overlap_aggregation"],
        tail_policy=scene["tail_policy"],
        decode=decode,
        device=device,
        precision=scene["precision"],
        score_threshold=scene["score_threshold"],
        subpixel_refine=scene["subpixel_refine"],
    )
    path: Path = layout.resolver.resolve(PathRole.CHECKPOINT, scene["checkpoint"])
    weights = file_reference(layout, path, role="checkpoint")
    directory = layout.path("models", "ball", weights.digest)
    model = ModelRef(
        task="ball",
        version=path.stem,
        training_weights=weights,
        inference_weights=weights,
        configuration=write_document(layout, directory / f"{spec.sha256}.json", spec),
    )
    inference = write_document(layout, directory / f"{config.sha256}.json", config)
    return model, inference
