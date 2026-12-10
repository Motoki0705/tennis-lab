"""Call the local vLLM OpenAI API and retain the tokens used for strict scoring."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx
from transformers import AutoTokenizer

from src.tasks.event_vlm.contact_tool import (
    THINK_END,
    TOOL_NAME,
    ContactToolError,
    parse_contact_tool,
)
from src.tasks.event_vlm.evaluation.inference import (
    Completion,
    _finish_completion,
    _stop_index,
)
from src.tasks.event_vlm.evaluation.model_files import model_identity_sha256

from ..engine.launch import EngineLease
from ..engine.profile import WeightPin
from ..registry.weights import adapter_identity_sha256
from .conditions import Condition


class EngineResponseError(ValueError):
    pass


class TokenLimitError(ValueError):
    pass


def _matches_weights(lease: EngineLease, model: str, expected: WeightPin) -> bool:
    if (
        lease.base_sha256 != expected.base_sha256
        or lease.adapter_sha256.get(model) != expected.adapter_sha256
    ):
        return False
    claimed: str = lease.weights[model]
    expected_base: str = expected.base_sha256
    if expected.adapter_sha256 is None:
        return claimed == expected_base
    adapter = lease.adapter_files.get(model)
    if not lease.base_files or not adapter:
        return False
    base_digest: str
    if expected.snapshot_sha256 is None:
        base_digest = model_identity_sha256(lease.base_files)
    else:
        if model_identity_sha256(lease.snapshot_files) != expected.snapshot_sha256:
            return False
        base_digest = model_identity_sha256(lease.snapshot_files, lease.base_files)
    checked_adapter: str = adapter_identity_sha256(adapter)
    checked_model: str = model_identity_sha256(lease.base_files, adapter)
    return (
        base_digest == expected.base_sha256
        and checked_adapter == expected.adapter_sha256
        and checked_model == claimed
    )


def lease_for(
    path: Path, model: str, weights: Mapping[str, tuple[WeightPin, ...]]
) -> EngineLease:
    try:
        lease: EngineLease = EngineLease.model_validate_json(path.read_bytes())
    except FileNotFoundError as exc:
        raise EngineResponseError("No training-queue engine is ready") from exc
    except ValueError as exc:
        raise EngineResponseError("Invalid training-queue engine lease") from exc
    if time.time() >= lease.expires_at or model not in lease.weights:
        raise EngineResponseError(f"No ready engine for {model}")
    if not any(
        _matches_weights(lease, model, expected)
        for expected in weights.get(lease.weight_format, ())
    ):
        raise EngineResponseError(f"Weight SHA-256 mismatch for {model}")
    return lease


def _error(response: httpx.Response) -> None:
    if response.is_success:
        return
    try:
        detail = response.json().get("error", {}).get("message")
    except ValueError:
        detail = None
    raise EngineResponseError(detail or f"vLLM returned HTTP {response.status_code}")


async def preflight(
    client: httpx.AsyncClient,
    lease: EngineLease,
    body: dict[str, Any],
    condition: Condition,
) -> list[int]:
    if condition.max_new_tokens >= lease.max_model_len:
        raise TokenLimitError(
            f"Output budget {condition.max_new_tokens} leaves no input tokens in context {lease.max_model_len}"
        )
    response = await client.post(
        "/v1/chat/completions/render", json={**body, "mm_payload": "none"}
    )
    try:
        _error(response)
    except EngineResponseError as exc:
        if response.status_code == 400 and "maximum context length" in str(exc):
            raise TokenLimitError(str(exc)) from exc
        raise
    data = response.json()
    ids = data.get("token_ids")
    if not isinstance(ids, list) or not ids or any(type(i) is not int for i in ids):
        raise EngineResponseError("vLLM did not return expanded prompt token IDs")
    requested = len(ids) + condition.max_new_tokens
    if (
        requested > lease.max_model_len
        or data["sampling_params"]["max_tokens"] != condition.max_new_tokens
    ):
        raise TokenLimitError(
            f"Requested {len(ids)} prompt + {condition.max_new_tokens} output tokens with context {lease.max_model_len}"
        )
    return ids


def client_for(lease: EngineLease) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        base_url=lease.url,
        headers={"Authorization": f"Bearer {lease.api_key}"},
        trust_env=False,
        timeout=httpx.Timeout(300, connect=5),
    )


async def complete(client: httpx.AsyncClient, body: dict[str, Any]) -> dict[str, Any]:
    response = await client.post("/v1/chat/completions", json=body)
    _error(response)
    result: dict[str, Any] = response.json()
    return result


async def chunks(
    client: httpx.AsyncClient, body: dict[str, Any]
) -> AsyncIterator[dict[str, Any]]:
    async with client.stream(
        "POST",
        "/v1/chat/completions",
        json={**body, "stream": True, "stream_options": {"include_usage": True}},
    ) as response:
        if not response.is_success:
            await response.aread()
            _error(response)
        async for line in response.aiter_lines():
            if not line.startswith("data: "):
                continue
            payload = line.removeprefix("data: ")
            if payload == "[DONE]":
                return
            value = json.loads(payload)
            if "error" in value:
                raise EngineResponseError(value["error"]["message"])
            yield value
    raise EngineResponseError("vLLM stream ended without [DONE]")


@lru_cache(maxsize=4)
def load_tokenizer(path: Path, template_sha256: str) -> Any:
    return AutoTokenizer.from_pretrained(path, local_files_only=True)


def decode_completion(
    lease: EngineLease,
    condition: Condition,
    prompt_ids: Sequence[int],
    ids: Sequence[int],
    finish_reason: str,
    stop_reason: object,
    native_calls: list[dict[str, Any]],
) -> Completion:
    if finish_reason == "tool_calls":
        finish_reason = "stop"
    if finish_reason not in ("stop", "length"):
        raise EngineResponseError(f"Unexpected finish reason: {finish_reason}")
    tokenizer = load_tokenizer(lease.tokenizer, lease.template_sha256)
    generation_path = lease.tokenizer / "generation_config.json"
    generation = (
        json.loads(generation_path.read_bytes()) if generation_path.is_file() else {}
    )
    eos_ids = generation.get("eos_token_id", [])
    eos = [eos_ids] if isinstance(eos_ids, int) else list(eos_ids)
    if tokenizer.eos_token_id is not None:
        eos.append(tokenizer.eos_token_id)
    end = _stop_index(ids, eos)
    decoded_ids = list(ids[:end])
    preserve_tokens = (
        condition.enable_thinking or condition.answer_format == "tool_call"
    )
    text = tokenizer.decode(
        decoded_ids,
        skip_special_tokens=not preserve_tokens,
        clean_up_tokenization_spaces=False,
    )
    video_id = tokenizer.convert_tokens_to_ids("<|video_pad|>")
    visual = prompt_ids.count(video_id)
    if not visual:
        raise EngineResponseError("vLLM did not receive video tokens")
    completion = Completion(
        text,
        len(prompt_ids),
        visual,
        len(ids),
        finish_reason,
        stop_token_id=ids[end]
        if end < len(ids)
        else (stop_reason if type(stop_reason) is int else None),
    )
    think_end = (
        tokenizer.convert_tokens_to_ids(THINK_END)
        if condition.enable_thinking
        else None
    )
    if condition.enable_thinking and (
        type(think_end) is not int or tokenizer.decode([think_end]) != THINK_END
    ):
        raise EngineResponseError(
            "The served tokenizer does not expose the thinking delimiter"
        )
    completion = _finish_completion(completion, tokenizer, decoded_ids, think_end)
    answer = completion.final_answer if condition.enable_thinking else text
    if condition.answer_format == "tool_call" and answer is not None:
        try:
            expected = json.loads(parse_contact_tool(answer))
        except ContactToolError:
            return completion
        mismatch = (
            len(native_calls) != 1
            or native_calls[0].get("function", {}).get("name") != TOOL_NAME
        )
        if not mismatch:
            try:
                mismatch = (
                    json.loads(native_calls[0]["function"]["arguments"]) != expected
                )
            except (KeyError, TypeError, ValueError):
                mismatch = True
        completion = replace(completion, tool_parser_mismatch=mismatch)
    return completion
