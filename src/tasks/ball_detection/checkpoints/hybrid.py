"""Restore the heatmap and presence checkpoints used by annotation inference."""

from __future__ import annotations

import math
from typing import Any

from src.tasks.ball_detection.models.mdd import DeepMDDHybridDetector, MDDHybridConfig
from src.tasks.ball_detection.preprocessing.rgb_mdd import input_transform_from_contract
from src.tasks.ball_detection.training.runtime.images import jpeg_decoder_contract

HYBRID_CHECKPOINT_SCHEMA = "mdd_hybrid_training.v1"
HYBRID_MODEL_KIND = "mdd_hybrid"


def _validate_loss(loss: dict[str, Any]) -> None:
    if set(loss) != {"heatmap_weight", "presence_weight", "sigma_ratio", "focal_gamma"}:
        raise ValueError("Declare both hybrid loss weights, sigma_ratio and focal_gamma")
    for key, value in loss.items():
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (key != "focal_gamma" and value == 0):
            raise ValueError(f"Invalid hybrid loss parameter: {key}")


def _validate_threshold(value: Any) -> None:
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value < 1:
        raise ValueError("presence_threshold must be explicitly set in (0,1)")


def restore_hybrid_model(saved: dict[str, Any]) -> tuple[DeepMDDHybridDetector, dict[str, Any]]:
    """Restore without opening training data, previous runs or ancestor weights."""
    if (saved.get("schema") != HYBRID_CHECKPOINT_SCHEMA or saved.get("stage") != "hybrid"
            or saved.get("model_kind") != HYBRID_MODEL_KIND):
        raise ValueError("Expected an explicit mdd_hybrid_training.v1 checkpoint")
    recipe = saved["recipe"]
    if recipe["model"] != saved["model_config"]:
        raise ValueError("Hybrid model configuration differs from its recipe")
    config = MDDHybridConfig(**saved["model_config"])
    preprocessing = input_transform_from_contract(recipe["input_contract"], input_channels=config.input_channels)
    _validate_threshold(recipe["presence_threshold"])
    _validate_loss(recipe["loss"])
    if recipe["parent"]["input_contract"] != preprocessing.input_contract() or recipe["parent"]["image_decode"] != recipe["image_decode"]:
        raise ValueError("Hybrid preprocessing differs from its initialization receipt")
    if recipe["image_decode"] != jpeg_decoder_contract(recipe["runtime"]["jpeg_decoder"]):
        raise ValueError("Hybrid JPEG decoder/version differs from its saved contract")
    model = DeepMDDHybridDetector(config, mdd_a=preprocessing.a, mdd_b=preprocessing.b)
    model.load_state_dict(saved["state_dict"], strict=True)
    return model, recipe
