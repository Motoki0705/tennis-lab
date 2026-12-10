"""Protect model branches and the upload contract at the WebUI request boundary."""

import asyncio
from typing import Any

import pytest

from src.tasks.event_vlm.serving.gateway.conditions import ChatRequest, resolve_video
from src.tasks.event_vlm.serving.ui_plugins.chat_history import (
    check_comparison_start,
    history_reference,
)
from src.tasks.event_vlm.serving.ui_plugins.open_webui_filter import Filter
from src.tasks.event_vlm.serving.ui_plugins.video_chat import conversation_request
from src.tasks.event_vlm.serving.video_chat import VIDEO_FOOTER

UPLOAD = {"id": "uploaded-by-webui", "type": "file", "content_type": "video/mp4"}


def _user(key: str, parent: str | None, content: str, **fields: Any) -> dict[str, Any]:
    return {"id": key, "parentId": parent, "role": "user", "content": content, **fields}


def _reply(key: str, parent: str, model: str, answer: str) -> dict[str, Any]:
    return {
        "id": key,
        "parentId": parent,
        "role": "assistant",
        "model": model,
        "output": [
            {
                "type": "reasoning",
                "content": [{"type": "output_text", "text": "Private reasoning"}],
            },
            {
                "type": "message",
                "content": [
                    {
                        "type": "output_text",
                        "text": answer
                        + VIDEO_FOOTER
                        + "UI fields"
                        + history_reference({"overrides": {"temperature": 0.5}}),
                    }
                ],
            },
        ],
    }


def _comparison() -> dict[str, Any]:
    return {
        "config": _user("config", None, "/video", files=[UPLOAD]),
        "embed": {
            "id": "embed",
            "parentId": "config",
            "role": "assistant",
            "model": "m2-base",
            "content": "Input settings",
            "embeds": ["http://127.0.0.1:8000/video-settings/" + "a" * 64],
        },
        "first": _user(
            "first",
            "embed",
            '/video-chat {"target_s":1.25,"fps":4}\nThe question.',
            childrenIds=["left", "right"],
        ),
        "left": _reply("left", "first", "m2-base", "Base answer"),
        "right": _reply("right", "first", "m2-a1-e03", "Adapter answer"),
        "next": _user("next", "left", "And afterwards?"),
    }


def test_follow_up_replays_the_full_matching_branch_without_display_text() -> None:
    history = _comparison()
    settings = {"target_s": 1.25, "fps": 4}
    for model, answer in (("m2-base", "Base answer"), ("m2-a1-e03", "Adapter answer")):
        request, upload = conversation_request(
            {
                "model": model,
                "messages": [{"role": "user", "content": "Compacted"}],
                "temperature": 0.5,
            },
            history,
            "next",
        )
        assert upload == UPLOAD["id"]
        assert request == {
            "messages": [
                {"role": "user", "content": "The question."},
                {"role": "assistant", "content": answer},
                {"role": "user", "content": "And afterwards?"},
            ],
            "tennis_lab_video": {"settings": settings},
            "temperature": 0.5,
        }


def test_reasoning_only_reply_preserves_the_video_conversation() -> None:
    history = _comparison()
    reply = _reply("left", "first", "m2-base", "")
    final = reply["output"][1]["content"][0]
    final["text"] = (
        final["text"]
        .lstrip("\n")
        .replace(
            "UI fields",
            "UI fields\n\n出力上限（1,024 token）に達しました。最終回答が生成されませんでした。",
        )
    )
    history["left"] = reply
    history["right"]["error"] = {"content": "The other column failed"}

    request, upload = conversation_request(
        {"model": "m2-base", "messages": []}, history, "next"
    )
    assert upload == UPLOAD["id"]
    assert request["messages"][1] == {"role": "assistant", "content": ""}
    assert request["temperature"] == 0.5
    with pytest.raises(ValueError, match="別のサンプルを比較するには新しい会話"):
        check_comparison_start(history, "next")


@pytest.mark.parametrize("branch", ("next", "new_root"))
def test_second_video_is_rejected_on_either_branch(branch: str) -> None:
    history = _comparison()
    history[branch] = _user(
        branch,
        "left" if branch == "next" else None,
        "/video",
        files=[{**UPLOAD, "id": "second-upload"}],
    )
    with pytest.raises(ValueError, match="2本目を試すには新しい会話"):
        conversation_request({"model": "m2-base", "messages": []}, history, branch)


def test_cannot_implicitly_use_a_different_models_answer() -> None:
    with pytest.raises(ValueError, match="このモデルの前の回答がありません"):
        conversation_request(
            {"model": "m2-mixed-e01", "messages": []}, _comparison(), "next"
        )


def test_error_in_another_column_does_not_drop_this_models_reply() -> None:
    history = _comparison()
    history["left"].pop("output")
    history["left"]["error"] = {"content": "An error in the base column"}
    request, _ = conversation_request(
        {"model": "m2-a1-e03", "messages": []}, history, "next"
    )
    assert [message["content"] for message in request["messages"]] == [
        "The question.",
        "Adapter answer",
        "And afterwards?",
    ]


def test_plain_prompt_can_send_the_first_attachment_with_defaults() -> None:
    first = _user("first", None, "What happens?", files=[UPLOAD])
    request, upload = conversation_request(
        {"model": "m2-base", "messages": []}, {"first": first}, "first"
    )
    assert upload == UPLOAD["id"]
    assert request["messages"] == [{"role": "user", "content": "What happens?"}]
    assert request["tennis_lab_video"] == {"settings": {}}


def test_video_generation_is_frozen_even_if_webui_parameters_change() -> None:
    history = _comparison()
    body = {"model": "m2-base", "messages": []}
    request, _ = conversation_request(body, history, "next")
    assert request["temperature"] == 0.5
    with pytest.raises(ValueError, match="生成条件を変更するには新しい会話"):
        conversation_request({**body, "temperature": 0.7}, history, "next")


@pytest.mark.parametrize("alias", ["max_tokens", "max_completion_tokens"])
def test_saved_legacy_greedy_video_keeps_its_generation(alias: str) -> None:
    history = _comparison()
    history["left"].pop("output")
    history["left"]["content"] = (
        "Base answer"
        + VIDEO_FOOTER
        + "</summary>\n\n- 生成 temperature 0 · top-p 1 · top-k 0 · 最大 512 token\n"
    )
    body = {"model": "m2-base", "messages": [], alias: 512}
    request, _ = conversation_request(body, history, "next")
    expected = {
        "temperature": 0,
        "top_p": 1,
        "top_k": 0,
        "presence_penalty": 0,
        "max_completion_tokens": 512,
    }
    assert {key: request[key] for key in expected} == expected
    request["model"] = body["model"]
    request["tennis_lab_video"]["data"] = "eA=="
    chat = ChatRequest.model_validate(request)
    _, condition, _ = resolve_video(chat, training=False)
    upstream = condition.request_body(chat.model, "video-hash", [])
    assert {key: upstream[key] for key in expected} == expected
    with pytest.raises(ValueError, match="生成条件を変更するには新しい会話"):
        conversation_request({**body, alias: 1024}, history, "next")


def test_replay_model_displays_the_unsupported_video_error() -> None:
    with pytest.raises(ValueError, match="自由会話は未対応"):
        asyncio.run(
            Filter().request(
                {
                    "model": "m4-replay",
                    "messages": [{"role": "user", "content": "/video"}],
                }
            )
        )
