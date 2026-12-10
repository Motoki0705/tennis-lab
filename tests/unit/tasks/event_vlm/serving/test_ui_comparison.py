"""The UI plugin preserves sample identity and the gateway's result metadata."""

from __future__ import annotations

import asyncio
import hashlib
from typing import Any

import pytest

from src.tasks.event_vlm.serving.gateway.conditions import ChatRequest
from src.tasks.event_vlm.serving.ui_plugins.chat_history import saved_state
from src.tasks.event_vlm.serving.ui_plugins.comparison import sample_request
from src.tasks.event_vlm.serving.ui_plugins.open_webui_filter import Filter

SAMPLE_ID = "video_000/clip_023/oracle_gt/e025"
GATEWAY = "http://127.0.0.1:8000"
PREVIEW = GATEWAY + "/media/" + "d8" * 32 + ".mp4"
SERVED_LORA = "0cd5cc4271866bc3590dcc3532d0912198e0628ee911cd9ffc6c4d2e83988d65"
EVALUATED_BF16 = "14571772bb204c49edf87986a19ddafbdf4b530bec1dc9e7db9a7ea83cc2dcf7"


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
    payload, unsupported = sample_request(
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
    assert request.tennis_lab_trace
    assert not unsupported


@pytest.mark.parametrize(
    ("model", "condition", "saved_thinking"),
    [
        ("m4-replay", "思考=あり", False),
        ("m5-replay", "思考=なし", True),
        ("m5-replay", "回答形式=free", True),
    ],
)
def test_replays_keep_saved_conditions_when_compared_with_custom_live(
    model: str, condition: str, saved_thinking: bool
) -> None:
    plugin = Filter()
    context: dict[str, Any] = {}
    payload = asyncio.run(
        plugin.request(
            {
                "model": model,
                "messages": [
                    {"role": "user", "content": f"/sample val {SAMPLE_ID}\n{condition}"}
                ],
            },
            context,
        )
    )
    request = ChatRequest.model_validate(payload)
    assert request.model == model
    assert request.sample().sample_id == SAMPLE_ID
    assert "tennis_lab" not in payload
    assert not request.tennis_lab_trace
    event = _closing()
    event["model"] = model
    event["tennis_lab"].update(
        model_id=model,
        route="replay",
        weight_format="replay",
        settings={
            "enable_thinking": saved_thinking,
            "answer_format": "tool_call",
            "seed": None,
            "max_new_tokens": 512,
        },
    )
    result = asyncio.run(plugin.stream(event, _model(model), _ignore, context))
    text = result["choices"][0]["delta"]["content"]
    thinking = "思考あり" if saved_thinking else "思考なし"
    assert f"リプレイ（保存条件） · {thinking} · tool_call" in text
    assert f"リプレイでは未対応**　{condition}" in text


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


def _model(model_id: str = "m2-a1-e03") -> dict[str, Any]:
    return {
        "id": model_id,
        "info": {
            "meta": {
                "event_vlm_gateway": GATEWAY,
                "event_vlm_provenance": (
                    "- 学習checkpoint　epoch-03\n"
                    f"- 統合BF16の照合値　SHA-256 `{EVALUATED_BF16}`"
                ),
            }
        },
    }


def _closing(question: str = "Classify the contact in this clip.") -> dict[str, Any]:
    return {
        "model": "m2-a1-e03",
        "choices": [
            {"delta": {"content": "\n\n| モデルの回答 |"}, "finish_reason": "stop"}
        ],
        "tennis_lab": {
            "model_id": "m2-a1-e03",
            "route": "sample",
            "weight_format": "lora",
            "weight_sha256": SERVED_LORA,
            "condition": "custom-cab234f09abc",
            "generation_preset": "evaluation",
            "settings": {
                "enable_thinking": False,
                "show_upstream_kind": True,
                "answer_format": "tool_call",
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": 0,
                "presence_penalty": 0,
                "seed": None,
                "max_new_tokens": 512,
            },
            "question_sha256": hashlib.sha256(question.encode()).hexdigest(),
            "trace": {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "video_url", "sha256": "77" * 32},
                            {"type": "text", "text": question},
                        ],
                    }
                ]
            },
            "videos": [PREVIEW],
        },
    }


async def _ignore(_: dict[str, Any]) -> None:
    pass


@pytest.mark.parametrize(
    ("model_id", "models", "location", "suffix"),
    [
        ("m2-a1-e03", ["m2-a1-e03", "m5-replay"], GATEWAY + "/samples", "?replay=1"),
        ("m4-replay", [], GATEWAY + "/samples", "?replay=1"),
        ("m2-a1-e03", ["m2-a1-e03", "m2-base"], GATEWAY + "/samples", ""),
        ("m2-a1-e03", ["m5-replay", "m2-a1-e03"], GATEWAY + "/samples", None),
        ("m2-a1-e03", ["m2-a1-e03"], "http://127.0.0.1:9000/samples", None),
    ],
)
def test_picker_embeds_only_the_registered_gateway_in_the_first_model_column(
    model_id: str, models: list[str], location: str, suffix: str | None
) -> None:
    received: list[dict[str, Any]] = []

    async def emit(message: dict[str, Any]) -> None:
        received.append(message)

    command, overrides = sample_request(model_id, " /samples ")
    assert not overrides and command["messages"] == [
        {"role": "user", "content": "/samples"}
    ]
    event = {
        "model": model_id,
        "choices": [{"delta": {"content": "サンプルを選ぶ"}, "finish_reason": "stop"}],
        "tennis_lab_picker": location,
    }
    result = asyncio.run(
        Filter().stream(
            event, _model(model_id), emit, {"user_message": {"models": models}}
        )
    )
    if suffix is not None:
        assert received == [
            {"type": "embeds", "data": {"embeds": [GATEWAY + "/samples" + suffix]}}
        ]
    else:
        assert not received
    if location != GATEWAY + "/samples":
        assert "URL が無効" in result["error"]["message"]
    elif suffix is None:
        assert "先頭のモデル列" in result["choices"][0]["delta"]["content"]


def test_filter_uses_current_comparison_before_forwarding_a_train_sample() -> None:
    live = "m2-a1-e03"
    replay = "m4-replay"
    command = {"role": "user", "content": "/sample train event-1"}
    plugin = Filter()

    # A train selection from an earlier live-only picker can arrive after adding a replay.
    current = {"user_message": {"models": [live, replay]}}
    for model_id in (live, replay):
        with pytest.raises(ValueError, match="train を比較するにはリプレイを外して"):
            asyncio.run(
                plugin.request({"model": model_id, "messages": [command]}, current)
            )

    current["user_message"]["models"] = [live, "m2-base"]
    forwarded = asyncio.run(
        plugin.request({"model": live, "messages": [command]}, current)
    )
    assert forwarded["messages"] == [
        {"role": "user", "content": "/sample event-vlm-sft-v1 train event-1"}
    ]


@pytest.mark.parametrize(
    ("question", "message"),
    [
        ("Classify the contact.", "上流kind未対応（このサンプルに上流検出結果なし）"),
        ("Classify the contact. The upstream detector proposed shot.", "上流kindあり"),
    ],
)
def test_filter_preserves_reasoning_and_displays_actual_response_condition(
    question: str, message: str
) -> None:
    emitted: list[dict[str, Any]] = []

    async def emit(message: dict[str, Any]) -> None:
        emitted.append(message)

    plugin = Filter()
    reasoning = {"choices": [{"delta": {"reasoning_content": "native reasoning"}}]}
    assert asyncio.run(plugin.stream(reasoning, _model(), emit)) is reasoning
    assert not emitted

    actual = asyncio.run(plugin.stream(_closing(question), _model(), emit))
    content = actual["choices"][0]["delta"]["content"]
    assert f"非評価条件 · 思考なし · tool_call · {message}" in content
    assert "trace" not in actual["tennis_lab"]
    assert "| モデルの回答 |" in content
    details = content.split("<summary>来歴</summary>", 1)[1]
    assert f"この回答の配信重み　`lora` · SHA-256 `{SERVED_LORA}`" in details
    assert f"統合BF16の照合値　SHA-256 `{EVALUATED_BF16}`" in details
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
        ("question_sha256", "00" * 32, "質問とトレースが一致しません"),
        ("weight_sha256", "invalid", "配信重み"),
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


def test_the_first_live_column_opens_free_chat_settings_and_saves_its_answer() -> None:
    plugin = Filter()
    emitted: list[dict[str, Any]] = []

    async def emit(message: dict[str, Any]) -> None:
        emitted.append(message)

    event = _closing()
    source = {"answer": '{"status":"unresolved","kind":null,"subtype":null}'}
    event["tennis_lab"]["sample_history"] = source
    result = asyncio.run(
        plugin.stream(
            event,
            _model(),
            emit,
            {"user_message": {"models": ["m4-replay", "m2-a1-e03", "m2-base"]}},
        )
    )
    assert saved_state(result["choices"][0]["delta"]) == source
    assert emitted[-1] == {
        "type": "embeds",
        "data": {"embeds": [GATEWAY + "/sample-chat-settings"]},
    }
