"""Translate a sample selection into the gateway's OpenAI-compatible request."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from typing import Any

from ..generation import PRESET_LABELS, SamplingOptions

A1_DATASET = "event-vlm-sft-v1"
DB_QA_UNAVAILABLE = "DB-QA（未対応）"
EVALUATION = "評価既定"
PICKER_COMMAND = "/samples"
REPLAY_IDS = ("m4-replay", "m5-replay")
OPTIONS: dict[str, tuple[str, dict[str, bool | str]]] = {
    "思考": ("enable_thinking", {"あり": True, "なし": False}),
    "上流kind": ("show_upstream_kind", {"あり": True, "なし": False}),
    "回答形式": (
        "answer_format",
        {value: value for value in ("tool_call", "clarified", "free")},
    ),
}


def includes_replay(models: Sequence[str]) -> bool:
    return any(model in REPLAY_IDS for model in models)


def _request(model_id: str, command: str) -> dict[str, Any]:
    return {
        "model": model_id,
        "messages": [{"role": "user", "content": command}],
        "stream": True,
    }


def sample_request(
    model_id: str, command: str, *, selected_models: Sequence[str] = ()
) -> tuple[dict[str, Any], tuple[str, ...]]:
    """Return the gateway request and conditions unsupported by a replay."""
    parts = command.split()
    if parts == [PICKER_COMMAND]:
        return _request(model_id, PICKER_COMMAND), ()
    if not parts or parts[0] != "/sample":
        raise ValueError("/samples または /event-vlm で A1 サンプルを選んでください。")
    sample, conditions = [], []
    for part in parts[1:]:
        if "=" in part:
            conditions.append(part)
        elif not conditions:
            sample.append(part)
        else:
            raise ValueError("比較条件はサンプルIDの後に指定してください。")
    if len(sample) == 2:
        sample.insert(0, A1_DATASET)
    if len(sample) != 3:
        raise ValueError("データセット・split・サンプルIDを指定してください。")
    dataset, split, sample_id = sample
    if dataset in (DB_QA_UNAVAILABLE, "meiji-db-qa-v2-3696"):
        raise ValueError("DB QA はこの比較UIでは未対応です。A1 を選んでください。")
    if dataset != A1_DATASET:
        raise ValueError(f"未登録のデータセットです。{A1_DATASET} を選んでください。")
    if split not in ("train", "val"):
        raise ValueError("split は train または val を選んでください。")

    overrides: dict[str, Any] = {}
    explicit = []
    seen = set()
    for condition in conditions:
        label, value = condition.split("=", 1)
        if label in seen or (label not in OPTIONS and label != "生成"):
            raise ValueError(f"不明または重複した条件です。{label}")
        seen.add(label)
        if label == "生成":
            generation = SamplingOptions.model_validate_json(value)
            overrides.update(generation.model_dump(exclude_none=True))
            preset = generation.generation_preset
            explicit.append(f"生成={PRESET_LABELS[preset or 'custom']}")
            continue
        key, values = OPTIONS[label]
        if value == EVALUATION:
            continue
        if value not in values:
            raise ValueError(f"{label} の指定が無効です。{value}")
        overrides[key] = values[value]
        explicit.append(f"{label}={value}")

    request = _request(model_id, f"/sample {dataset} {split} {sample_id}")
    if split == "train" and includes_replay((*selected_models, model_id)):
        raise ValueError(
            "M4・M5 のリプレイは A1 の val のみ選べます。"
            "train を比較するにはリプレイを外してください。"
        )
    if model_id in REPLAY_IDS:
        return request, tuple(explicit)
    if overrides:
        request["tennis_lab"] = overrides
    if overrides.get("show_upstream_kind") is True:
        request["tennis_lab_trace"] = True
    return request, ()


def _upstream_text(metadata: dict[str, Any]) -> str:
    requested = metadata["settings"]["show_upstream_kind"]
    if type(requested) is not bool:
        raise ValueError("gateway の上流kind設定が無効です。")
    if not requested:
        return "上流kindなし"

    # A1 adds this sentence only when prepare_chat finds an upstream detection.
    (question,) = (
        part["text"]
        for message in metadata["trace"]["messages"]
        if message["role"] == "user"
        for part in message["content"]
        if part["type"] == "text"
    )
    if hashlib.sha256(question.encode()).hexdigest() != metadata["question_sha256"]:
        raise ValueError("gateway の質問とトレースが一致しません。")
    if re.search(r"(?:^|\s)The upstream detector proposed [a-z_]+\.(?:\s|$)", question):
        return "上流kindあり"
    return "上流kind未対応（このサンプルに上流検出結果なし）"


def condition_text(metadata: dict[str, Any]) -> str:
    settings = metadata["settings"]
    thinking = settings["enable_thinking"]
    answer_format = settings["answer_format"]
    if type(thinking) is not bool or answer_format not in OPTIONS["回答形式"][1]:
        raise ValueError("gateway の思考モードまたは回答形式が無効です。")
    labels = ["思考あり" if thinking else "思考なし", answer_format]
    route = metadata["route"]
    if route == "replay":
        labels.insert(0, "リプレイ（保存条件）")
    elif route == "sample":
        labels.append(_upstream_text(metadata))
        if metadata["condition"].startswith("custom-"):
            labels.insert(0, "非評価条件")
    else:
        raise ValueError("gateway の応答経路が無効です。")
    return " · ".join(labels)


def served_weight_text(metadata: dict[str, Any]) -> str:
    format = metadata["weight_format"]
    sha256 = metadata["weight_sha256"]
    if format not in ("bf16", "lora", "lora-training-base", "replay") or (
        not isinstance(sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", sha256)
    ):
        raise ValueError("gateway の配信重みの形式または SHA-256 が無効です。")
    label = "保存応答の重み" if format == "replay" else "この回答の配信重み"
    return f"- {label}　`{format}` · SHA-256 `{sha256}`"


def preview_urls(metadata: dict[str, Any], gateway: str) -> list[str]:
    videos = metadata["videos"]
    pattern = re.escape(gateway) + r"/media/[0-9a-f]{64}\.mp4"
    if (
        not isinstance(videos, list)
        or not videos
        or any(
            not isinstance(url, str) or not re.fullmatch(pattern, url) for url in videos
        )
    ):
        raise ValueError("gateway の入力映像URLが無効です。")
    return videos
