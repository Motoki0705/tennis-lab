"""Restore the coordinate checkpoints used by annotation inference."""

from __future__ import annotations

from typing import Any

from src.tasks.ball_detection.checkpoints.configuration import checkpoint_model_config
from src.tasks.ball_detection.model_io.predict import CoordinateModel
from src.tasks.ball_detection.models.mdd import (
    DeepMDDQueryDetector,
    MDDPoseConfig,
    MDDPoseDetector,
    MDDPretrainConfig,
    MDDQueryDetector,
)
from src.tasks.ball_detection.preprocessing import RGBToMDD
from src.tasks.ball_detection.preprocessing.rgb_mdd import input_transform_from_contract

COORDINATE_CHECKPOINT_SCHEMA = "mdd_coordinates.v4"


def query_checkpoint_config(saved: dict[str, Any]) -> tuple[MDDPretrainConfig, RGBToMDD]:
    """Validate a stage-two config and its inherited input identity without loading weights."""
    if saved.get("schema") != "mdd_query_posttraining.v1" or saved.get("stage") != "query_posttraining":
        raise ValueError("Expected a query posttraining checkpoint with matching stage and schema")
    recipe = saved["recipe"]
    if recipe["model"] != saved["model_config"]:
        raise ValueError("Posttraining model configuration differs from its recipe")
    if recipe["input_contract"] != recipe["parent"]["input_contract"] or recipe["image_decode"] != recipe["parent"]["image_decode"]:
        raise ValueError("Posttraining preprocessing differs from the transferred encoder")
    config = checkpoint_model_config(saved)
    preprocessing = input_transform_from_contract(recipe["input_contract"], input_channels=config.input_channels)
    return config, preprocessing


def restore_coordinate_model(saved: dict[str, Any]) -> tuple[CoordinateModel, dict[str, Any], str]:
    """Load supported coordinate schemas without requiring the training data or parent weights."""
    if saved.get("schema") == COORDINATE_CHECKPOINT_SCHEMA:
        preprocessing = validate_coordinate_checkpoint(saved)
        config = MDDPoseConfig(**saved["model_config"])
        model: CoordinateModel = (
            MDDPoseDetector(config, mdd_a=preprocessing.a, mdd_b=preprocessing.b)
            if config.requires_pose else MDDQueryDetector(config, mdd_a=preprocessing.a, mdd_b=preprocessing.b)
        )
        recipe = saved["training_state"]["recipe"]
        manifest = saved["manifest_sha256"]
    elif saved.get("schema") == "mdd_query_posttraining.v1":
        query_config, preprocessing = query_checkpoint_config(saved)
        recipe = saved["recipe"]
        model = DeepMDDQueryDetector(query_config, mdd_a=preprocessing.a, mdd_b=preprocessing.b)
        manifest = recipe["manifest_sha256"]
    else:
        raise ValueError("Unsupported coordinate checkpoint schema; explicit v4 or posttraining v1 required")
    model.load_state_dict(saved["state_dict"], strict=True)
    return model, recipe, manifest


def validate_coordinate_checkpoint(saved: dict[str, Any]) -> RGBToMDD:
    if saved.get("schema") != COORDINATE_CHECKPOINT_SCHEMA:
        raise ValueError("Expected a v4 coordinate checkpoint with explicit JPEG decoder; legacy MDD-input v2 is not accepted")
    preprocessing = RGBToMDD.from_contract(saved["input_contract"])
    if saved["training_state"]["recipe"]["input_contract"] != preprocessing.input_contract():
        raise ValueError("Checkpoint input contract and training recipe disagree")
    if saved["image_decode"] != saved["training_state"]["recipe"]["image_decode"]:
        raise ValueError("Checkpoint JPEG decoder and training recipe disagree")
    decoder = saved["training_state"]["recipe"]["runtime"]["jpeg_decoder"]
    if decoder not in {"opencv", "nvjpeg"} or saved["image_decode"]["decoder"] != (
            "opencv" if decoder == "opencv" else "torchvision.io.decode_jpeg/nvjpeg"):
        raise ValueError("Checkpoint JPEG decoder contract does not match its runtime")
    return preprocessing
