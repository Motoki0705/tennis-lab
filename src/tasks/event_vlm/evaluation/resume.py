"""Preserve effective generation settings across resumed evaluation runs."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Sequence
from typing import Any

from src.utils.io import json_value

from .inference import candidate_seed
from .scoring import GenerationSettings

_LOGGER = logging.getLogger(__name__)
_RUNTIME_FIELDS = (
    "vllm",
    "xgrammar",
    "transformers",
    "outlines",
    "outlines_core",
    "sampling_params",
    "generation_config",
    "request_seed",
    "eos_token_ids",
    "thinking_end_token_id",
    "chat_template_kwargs",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "tool_parser",
    "tool_template_revision",
    "structured_outputs_config",
    "logits_constraint_regex",
)
_DERIVED_FIELDS = {
    "batch_size",
    "max_length",
    "candidate_seeds_sha256",
    "structured_outputs_sha256",
}


def _sha256_json(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _generation_runtime(runtime: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(runtime, dict):
        raise ValueError("The evaluation runtime must be a JSON object")
    settings = {
        key: json_value(runtime[key]) for key in _RUNTIME_FIELDS if key in runtime
    }
    structured_config = runtime.get("structured_outputs_config")
    # Older M4 tool-call records store the boundary in the parser configuration.
    if structured_config is not None and "reasoning_end_token_id" in structured_config:
        settings.setdefault(
            "thinking_end_token_id", structured_config["reasoning_end_token_id"]
        )
    return settings


def generation_runtime_identity(
    runtime: dict[str, Any],
    generation: GenerationSettings,
    batch_size: int,
    candidate_ids: Sequence[str],
) -> dict[str, Any]:
    settings = _generation_runtime(runtime)
    settings.update(batch_size=batch_size, max_length=generation.max_length)
    grammar = {
        "config": runtime.get("structured_outputs_config"),
        "sampling_params": runtime.get("sampling_params", {}).get("structured_outputs"),
        "logits_constraint_regex": runtime.get("logits_constraint_regex"),
    }
    if any(value is not None for value in grammar.values()):
        settings["structured_outputs_sha256"] = _sha256_json(grammar)
    if generation.seed is not None:
        settings["candidate_seeds_sha256"] = _sha256_json(
            [
                candidate_seed(generation.seed, candidate_id)
                for candidate_id in candidate_ids
            ]
        )
    return settings


def _require_same_runtime(saved: dict[str, Any], current: dict[str, Any]) -> None:
    differing = sorted(
        key
        for key in saved.keys() | current.keys()
        if key not in saved or key not in current or saved[key] != current[key]
    )
    if differing:
        raise ValueError(
            "The saved generation runtime differs from this request: "
            + ", ".join(differing)
        )


def validate_resume_runtime(
    saved_identity: dict[str, Any] | None,
    saved_run: dict[str, Any] | None,
    current: dict[str, Any],
    *,
    model: str,
    has_predictions: bool,
) -> None:
    if saved_identity is not None:
        _require_same_runtime(saved_identity, current)
    recorded: dict[str, Any] = {}
    record_identity = None
    if saved_run is not None:
        record_identity = saved_run.get("runtime_identity")
        if "runtime_identity" in saved_run:
            if not isinstance(record_identity, dict):
                raise ValueError("The saved run has an invalid runtime identity")
            _require_same_runtime(record_identity, current)
        recorded = _generation_runtime(saved_run.get("runtime", {}))
        _require_same_runtime(
            recorded, {key: current[key] for key in recorded if key in current}
        )
    if has_predictions and saved_identity is None and record_identity is None:
        # Limits, seeds and grammar are checked through their recorded inputs.
        missing = current.keys() - recorded.keys() - _DERIVED_FIELDS
        if model == "M5" and missing:
            raise ValueError(
                "The saved M5 generation runtime is incomplete: "
                + ", ".join(sorted(missing))
            )
        if missing:
            _LOGGER.warning(
                "Older evaluation lacks runtime settings for %s. "
                "The continuation records the current values.",
                ", ".join(sorted(missing)),
            )
