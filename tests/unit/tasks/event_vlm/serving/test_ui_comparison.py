"""The UI plugin preserves sample identity and the gateway's result metadata."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from src.tasks.event_vlm.serving.gateway.conditions import ChatRequest
from src.tasks.event_vlm.serving.ui_plugins.comparison import sample_request
from src.tasks.event_vlm.serving.ui_plugins.open_webui_filter import Filter

SAMPLE_ID = "video_000/clip_023/oracle_gt/e025"
GATEWAY = "http://127.0.0.1:8000"
PREVIEW = GATEWAY + "/media/" + "d8" * 32 + ".mp4"


def test_filter_sends_only_the_current_sample_and_evaluation_defaults() -> None:
    body = {
        "model": "m2-grpo-runA-e01",
        "messages": [
            {"role": "system", "content": "workspace instructions"},
            {"role": "user", "content": "/sample val earlier-sample"},
            {"role": "assistant", "content": "earlier answer"},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"/sample  val  {SAMPLE_ID}\n思考=評価既定\n回答形式=評価既定",
                    }
                ],
            },
        ],
        "metadata": {"chat_id": "the chat", "message_id": "this answer"},
        "max_tokens": 128,
        "temperature": 0,
        "tools": [{"name": "workspace tool"}],
    }
    actual = asyncio.run(Filter().request(body))
    assert actual.pop("metadata") is body["metadata"]
    assert actual == {
        "model": "m2-grpo-runA-e01",
        "messages": [
            {"role": "user", "content": f"/sample event-vlm-sft-v1 val {SAMPLE_ID}"}
        ],
        "stream": True,
    }
    request = ChatRequest.model_validate(actual)
    assert request.sample().sample_id == SAMPLE_ID
    assert request.overrides() == {}


def test_live_conditions_include_explicit_false_and_a1_train() -> None:
    payload = sample_request(
        "m2-grpo-runA-e01",
        "/sample event-vlm-sft-v1 train train/example\n"
        "思考=なし\n上流kind=あり\n回答形式=clarified",
    )
    request = ChatRequest.model_validate(payload)
    assert request.sample().split == "train"
    assert request.sample().sample_id == "train/example"
    assert request.overrides() == {
        "enable_thinking": False,
        "show_upstream_kind": True,
        "answer_format": "clarified",
    }


@pytest.mark.parametrize("model", ["m4-replay", "m5-replay"])
def test_replays_keep_saved_conditions_when_compared_with_custom_live(
    model: str,
) -> None:
    payload = sample_request(
        model, f"/sample val {SAMPLE_ID}\n思考=あり\n回答形式=free"
    )
    request = ChatRequest.model_validate(payload)
    assert request.model == model
    assert request.sample().sample_id == SAMPLE_ID
    assert "tennis_lab" not in payload


@pytest.mark.parametrize(
    ("model", "command", "error"),
    [
        ("m2-base", "/sample DB-QA（未対応） val row", "DB QA.*未対応"),
        ("m2-base", "/sample meiji-db-qa-v2-3696 train row", "DB QA.*未対応"),
        ("m2-base", "/sample test row", "train または val"),
        ("m5-replay", "/sample train row", "リプレイは A1 の val のみ"),
        ("m2-base", "/sample val row 思考=あり 思考=なし", "重複"),
        ("m2-base", "/sample val row 回答形式=unknown", "回答形式.*無効"),
    ],
)
def test_invalid_sample_or_conditions_fail_before_sending(
    model: str, command: str, error: str
) -> None:
    with pytest.raises(ValueError, match=error):
        sample_request(model, command)


def test_filter_rejects_multimodal_upload_as_a_sample() -> None:
    with pytest.raises(ValueError, match="フォーム"):
        asyncio.run(
            Filter().request(
                {
                    "model": "m2-base",
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": f"/sample val {SAMPLE_ID}"},
                                {"type": "video_url", "video_url": {"url": PREVIEW}},
                            ],
                        }
                    ],
                }
            )
        )


def test_filter_rejects_file_references_attached_to_a_valid_sample() -> None:
    with pytest.raises(ValueError, match="添付ファイル"):
        asyncio.run(
            Filter().request(
                {
                    "model": "m2-base",
                    "messages": [
                        {"role": "user", "content": f"/sample val {SAMPLE_ID}"}
                    ],
                    "metadata": {"user_message": {"files": [{"type": "file"}]}},
                }
            )
        )


def _model() -> dict[str, Any]:
    return {
        "id": "m2-grpo-runA-e01",
        "info": {
            "meta": {
                "event_vlm_gateway": GATEWAY,
                "event_vlm_provenance": "- checkpoint epoch-01\n- knowledge未記録",
            }
        },
    }


def _closing() -> dict[str, Any]:
    return {
        "model": "m2-grpo-runA-e01",
        "choices": [
            {"delta": {"content": "\n\n| モデルの回答 |"}, "finish_reason": "stop"}
        ],
        "tennis_lab": {
            "model_id": "m2-grpo-runA-e01",
            "route": "sample",
            "condition": "custom-cab234f09abc",
            "settings": {
                "enable_thinking": False,
                "show_upstream_kind": True,
                "answer_format": "tool_call",
            },
            "videos": [PREVIEW],
        },
    }


def test_filter_preserves_reasoning_and_displays_actual_response_condition() -> None:
    emitted: list[dict[str, Any]] = []

    async def emit(message: dict[str, Any]) -> None:
        emitted.append(message)

    plugin = Filter()
    reasoning = {"choices": [{"delta": {"reasoning_content": "native reasoning"}}]}
    assert asyncio.run(plugin.stream(reasoning, _model(), emit)) is reasoning
    assert not emitted

    actual = asyncio.run(plugin.stream(_closing(), _model(), emit))
    content = actual["choices"][0]["delta"]["content"]
    assert "非評価条件 · 思考なし · tool_call · 上流kindあり" in content
    assert "| モデルの回答 |" in content
    assert "<summary>来歴</summary>" in content and "knowledge未記録" in content
    assert emitted == [
        {
            "type": "files",
            "data": {
                "files": [{"type": "video", "name": "入力映像 1", "url": PREVIEW}]
            },
        }
    ]


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("videos", ["http://127.0.0.1:9000/media/" + "d8" * 32 + ".mp4"], "映像URL"),
        ("model_id", "m2-base", "モデルID"),
    ],
)
def test_filter_never_shows_a_preview_from_another_origin_or_model(
    field: str, value: Any, error: str
) -> None:
    event = _closing()
    event["tennis_lab"][field] = value

    async def emit(_: dict[str, Any]) -> None:
        pytest.fail("Rejected response must not emit a video")

    result = asyncio.run(Filter().stream(event, _model(), emit))
    assert error in result["error"]["message"]
