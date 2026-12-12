"""Resolve historical CNN configurations from their saved, versioned input contract."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from src.tasks.ball_detection.models.mdd import MDDPretrainConfig
from src.tasks.ball_detection.preprocessing.rgb_mdd import input_transform_from_contract


def checkpoint_model_config(saved: dict[str, Any]) -> MDDPretrainConfig:
    """Accept missing channels only for a fully identified historical MDD input.

    Saved query weights may use two or five channels. The input contract
    identifies the channels independently of the weights and architecture.
    """
    if saved.get("schema") != "mdd_query_posttraining.v1":
        raise ValueError("Unsupported CNN checkpoint schema")
    raw = dict(saved["model_config"])
    contract = saved["recipe"].get("input_contract")
    if "input_channels" not in raw:
        # This exact versioned contract denotes the original two-channel MDD.
        # Missing, partial, unknown and RGB+MDD contracts are rejected here.
        input_transform_from_contract(contract, input_channels=2)
        raw["input_channels"] = 2
    expected = set(MDDPretrainConfig.__dataclass_fields__)
    if set(raw) != expected:
        raise ValueError("Incomplete query CNN configuration")
    for key in ("stem_channels", "mixed_channels", "residual_blocks"):
        raw[key] = tuple(raw[key])
    config = MDDPretrainConfig(**raw)
    input_transform_from_contract(contract, input_channels=config.input_channels)
    return config


def checkpoint_training_recipe(
    saved: dict[str, Any], config: MDDPretrainConfig,
) -> dict[str, Any]:
    """Verify the saved recipe and resolve the model fields for inference."""
    recipe = saved["recipe"]
    if recipe["model"] != saved["model_config"]:
        raise ValueError("Checkpoint model configuration differs from its recipe")
    return dict(recipe, model=asdict(config))
