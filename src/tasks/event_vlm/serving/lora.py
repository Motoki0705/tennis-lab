"""Concatenate two plain PEFT LoRA adapters for inference against their common base."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from src.utils.io import write_json_atomic

from .registry.schema import HubSource
from .registry.weights import ADAPTER_CONFIG, ADAPTER_WEIGHTS

_LINEAR_WEIGHT = re.compile(r"base_model\.model\.(.+)\.lora_[AB]\.weight")


def _plain_config(path: Path) -> dict[str, Any]:
    config: dict[str, Any] = json.loads((path / ADAPTER_CONFIG).read_bytes())
    if (
        config["peft_type"] != "LORA"
        or config["bias"] != "none"
        or type(config["r"]) is not int
        or config["r"] <= 0
        or type(config["lora_alpha"]) is not int
        or config["lora_alpha"] <= 0
        or any(
            config.get(key)
            for key in (
                "alora_invocation_tokens",
                "alpha_pattern",
                "exclude_modules",
                "fan_in_fan_out",
                "layer_replication",
                "lora_bias",
                "modules_to_save",
                "rank_pattern",
                "target_parameters",
                "trainable_token_indices",
                "use_bdlora",
                "use_dora",
                "use_qalora",
                "use_rslora",
            )
        )
    ):
        raise ValueError(f"Expected a plain linear PEFT LoRA adapter: {path}")
    return config


def concatenate_adapters(
    parent: Path, child: Path, output: Path, *, hub: HubSource
) -> None:
    """Write a standard PEFT adapter with the sum of the two LoRA deltas."""
    left, right = _plain_config(parent), _plain_config(child)
    targets = left["target_modules"]
    if (
        not isinstance(targets, list)
        or not targets
        or not isinstance(right["target_modules"], list)
        or set(targets) != set(right["target_modules"])
        or left["task_type"] != right["task_type"]
        or left.get("revision") != hub.revision
        or right.get("revision") != hub.revision
    ):
        raise ValueError("LoRA targets, task or base revision disagree")
    left_weights = load_file(parent / ADAPTER_WEIGHTS, device="cpu")
    right_weights = load_file(child / ADAPTER_WEIGHTS, device="cpu")
    modules = {
        match[1]
        for name in left_weights
        if (match := _LINEAR_WEIGHT.fullmatch(name)) is not None
    }
    matches = {
        module: {
            target
            for target in targets
            if module == target or module.endswith(f".{target}")
        }
        for module in modules
    }
    names = {
        f"base_model.model.{name}.lora_{part}.weight"
        for name in modules
        for part in ("A", "B")
    }
    if (
        not all(matches.values())
        or set().union(*matches.values()) != set(targets)
        or left_weights.keys() != names
        or right_weights.keys() != names
    ):
        raise ValueError("LoRA tensor keys differ from the declared linear targets")
    rank = left["r"] + right["r"]
    alpha = left["lora_alpha"] + right["lora_alpha"]
    scale_left = (left["lora_alpha"] / left["r"]) / (alpha / rank)
    scale_right = (right["lora_alpha"] / right["r"]) / (alpha / rank)
    weights = {}
    for name in sorted(names):
        a, b = left_weights[name], right_weights[name]
        is_a = name.endswith(".lora_A.weight")
        rank_axis = 0 if is_a else 1
        feature_axis = 1 - rank_axis
        if (
            a.ndim != 2
            or b.ndim != 2
            or a.shape[rank_axis] != left["r"]
            or b.shape[rank_axis] != right["r"]
            or a.shape[feature_axis] != b.shape[feature_axis]
            or not a.is_floating_point()
            or not b.is_floating_point()
        ):
            raise ValueError(f"Invalid linear LoRA tensor for {name}")
        joined = (
            torch.cat((a.float(), b.float()), dim=0)
            if is_a
            else torch.cat((a.float() * scale_left, b.float() * scale_right), dim=1)
        )
        if not bool(joined.isfinite().all()):
            raise ValueError(f"Nonfinite value in adapter tensor {name}")
        weights[name] = joined.contiguous()
    output.mkdir(parents=True)
    write_json_atomic(
        output / ADAPTER_CONFIG,
        {
            **left,
            "base_model_name_or_path": hub.repo_id,
            "inference_mode": True,
            "lora_alpha": alpha,
            "lora_dropout": 0.0,
            "r": rank,
            "target_modules": sorted(targets),
        },
    )
    save_file(weights, output / ADAPTER_WEIGHTS, metadata={"format": "pt"})
