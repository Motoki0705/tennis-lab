"""Translate a sample selection into the gateway's OpenAI-compatible request."""

from __future__ import annotations

import re
from typing import Any

A1_DATASET = "event-vlm-sft-v1"
DB_QA_UNAVAILABLE = "DB-QA（未対応）"
EVALUATION = "評価既定"
REPLAY_IDS = ("m4-replay", "m5-replay")
OPTIONS: dict[str, tuple[str, dict[str, bool | str]]] = {
    "思考": ("enable_thinking", {"あり": True, "なし": False}),
    "上流kind": ("show_upstream_kind", {"あり": True, "なし": False}),
    "回答形式": (
        "answer_format",
        {value: value for value in ("tool_call", "clarified", "free")},
    ),
}


def sample_request(model_id: str, command: str) -> dict[str, Any]:
    """Use one A1 sample per turn and retain the fixed conditions of replays."""
    parts = command.split()
    if not parts or parts[0] != "/sample":
        raise ValueError("/event-vlm のフォームから A1 のサンプルを選んでください。")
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

    overrides: dict[str, bool | str] = {}
    seen = set()
    for condition in conditions:
        label, value = condition.split("=", 1)
        if label not in OPTIONS or label in seen:
            raise ValueError(f"不明または重複した条件です。{label}")
        seen.add(label)
        key, values = OPTIONS[label]
        if value == EVALUATION:
            continue
        if value not in values:
            raise ValueError(f"{label} の指定が無効です。{value}")
        overrides[key] = values[value]

    request: dict[str, Any] = {
        "model": model_id,
        "messages": [
            {"role": "user", "content": f"/sample {dataset} {split} {sample_id}"}
        ],
        "stream": True,
    }
    if model_id in REPLAY_IDS:
        if split != "val":
            raise ValueError("M4・M5 のリプレイは A1 の val のみ選べます。")
    elif overrides:
        request["tennis_lab"] = overrides
    return request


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
        if type(settings["show_upstream_kind"]) is not bool:
            raise ValueError("gateway の上流kind設定が無効です。")
        labels.append(
            "上流kindあり" if settings["show_upstream_kind"] else "上流kindなし"
        )
        if metadata["condition"].startswith("custom-"):
            labels.insert(0, "非評価条件")
    else:
        raise ValueError("gateway の応答経路が無効です。")
    return " · ".join(labels)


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
