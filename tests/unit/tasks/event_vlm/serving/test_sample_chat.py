"""Check free questions use only the matching model's saved final answers."""

from typing import Any

import pytest

from src.tasks.event_vlm.serving.ui_plugins.chat_history import (
    check_comparison_start,
    history_reference,
)
from src.tasks.event_vlm.serving.ui_plugins.video_chat import conversation_request
from src.tasks.event_vlm.serving.video_chat import SAMPLE_CHAT_FOOTER


def _turn(key: str, parent: str | None, text: str, **extra: Any) -> dict[str, Any]:
    return {"id": key, "parentId": parent, "role": "user", "content": text, **extra}


def _reply(parent: str, model: str, text: str) -> dict[str, Any]:
    return {
        "parentId": parent,
        "role": "assistant",
        "model": model,
        "output": [
            {
                "type": "reasoning",
                "content": [{"type": "output_text", "text": "MODEL REASONING"}],
            },
            {"type": "message", "content": [{"type": "output_text", "text": text}]},
        ],
    }


def _initial(answer: str, thinking: bool) -> dict[str, Any]:
    return {
        "ref": {
            "dataset": "event-vlm-sft-v1",
            "split": "val",
            "sample_id": "clip/e001",
        },
        "answer_format": "tool_call",
        "show_upstream_kind": False,
        "enable_thinking": thinking,
        "question_sha256": "a" * 64,
        "video_payload_sha256": ["b" * 64, "c" * 64],
        "answer": answer,
    }


_JSON = '{"status":"resolved","kind":"bounce","subtype":"bounce"}'
_MODEL = {"model": "m2-a1-e03"}


def _branch() -> dict[str, Any]:
    return {
        "sample": _turn(
            "sample", None, "/sample val clip/e001", childrenIds=["left", "right"]
        ),
        "left": _reply(
            "sample",
            "m2-base",
            "Score table" + history_reference(_initial("Other answer", False)),
        ),
        "right": _reply(
            "sample",
            "m2-a1-e03",
            "Score table" + history_reference(_initial(_JSON, True)),
        ),
        "ask": _turn(
            "ask",
            "left",
            '/sample-chat {"generation_preset":"qwen-instruct"}\nWhat color?',
            childrenIds=["later-left", "later-right"],
        ),
        "later-left": _reply("ask", "m2-base", "Other color" + SAMPLE_CHAT_FOOTER),
        "later-right": _reply(
            "ask", "m2-a1-e03", "Yellow." + SAMPLE_CHAT_FOOTER + "UI details"
        ),
        "last": _turn("last", "later-left", "Where did it land?"),
    }


def test_model_branch_for_two_free_questions_keeps_the_same_generation() -> None:
    request, attachment = conversation_request(_MODEL, _branch(), "last")
    comparison = _initial(_JSON, True)
    del comparison["answer"]
    assert attachment is None
    assert request == {
        "messages": [
            {"role": "assistant", "content": _JSON},
            {"role": "user", "content": "What color?"},
            {"role": "assistant", "content": "Yellow."},
            {"role": "user", "content": "Where did it land?"},
        ],
        "tennis_lab_sample_chat": comparison,
        "tennis_lab": {"generation_preset": "qwen-instruct"},
    }


def test_reasoning_only_reply_keeps_an_empty_final_answer() -> None:
    history = _branch()
    history["ask"]["content"] = "What color?"
    history["later-right"] = _reply(
        "ask", "m2-a1-e03", SAMPLE_CHAT_FOOTER.lstrip("\n") + "</summary>\nUI details"
    )

    request, _ = conversation_request(_MODEL, history, "last")
    assert request["messages"] == [
        {"role": "assistant", "content": _JSON},
        {"role": "user", "content": "What color?"},
        {"role": "assistant", "content": ""},
        {"role": "user", "content": "Where did it land?"},
    ]


def test_saved_selection_cannot_change_after_the_first_successful_free_question() -> (
    None
):
    history = _branch()
    history["last"]["content"] = (
        '/sample-chat {"generation_preset":"evaluation"}\nWhere?'
    )
    with pytest.raises(ValueError, match="生成条件を変更するには新しい会話"):
        conversation_request(_MODEL, history, "last")
    history["later-right"]["error"] = {"message": "Server error"}
    payload, _ = conversation_request(_MODEL, history, "last")
    assert payload["tennis_lab"]["generation_preset"] == "evaluation"
    assert [message["content"] for message in payload["messages"]] == [_JSON, "Where?"]


def test_first_free_question_can_be_sent_without_opening_settings() -> None:
    history = _branch()
    history["ask"]["content"] = "What color?"
    payload, _ = conversation_request(_MODEL, history, "ask")
    assert payload["tennis_lab"] == {}
    assert payload["messages"][0]["content"] == _JSON


def test_new_sample_cannot_replace_the_input_on_an_existing_branch() -> None:
    history = _branch()
    history["ask"]["content"] = "/sample val clip/e002"
    with pytest.raises(ValueError, match="別のサンプルを比較するには新しい会話"):
        check_comparison_start(history, "ask")
    history["left"]["error"] = history["right"]["error"] = {"message": "Failed"}
    check_comparison_start(history, "ask")
