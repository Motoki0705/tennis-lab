"""Continue a comparison with the selected model's own sample and conversation."""

from __future__ import annotations

from typing import Any

from ..generation import SamplingOptions
from ..video_chat import (
    SAMPLE_CHAT_DRAFT,
    SAMPLE_CHAT_FOOTER,
    VIDEO_COMMAND,
    VIDEO_DRAFT,
)
from .chat_history import (
    message_text,
    model_reply,
    question_settings,
    saved_answer,
    saved_state,
)
from .comparison import sample_request


def sample_chat_request(
    model: str,
    history: dict[str, Any],
    prior: list[tuple[dict[str, Any], dict[str, Any]]],
    anchor: int,
    active: dict[str, Any],
) -> dict[str, Any]:
    text = message_text(active)
    if (
        active.get("files")
        or text.strip() == VIDEO_COMMAND
        or text.startswith(VIDEO_DRAFT)
    ):
        raise ValueError("添付動画を使うには新しい会話を開いてください。")

    comparison, reply = prior[anchor]
    initial = saved_state(model_reply(history, comparison, reply, model))
    if initial is None:
        raise ValueError(
            "自由会話を始めるには、新しい会話でサンプルを比較してください。"
        )
    payload, _ = sample_request(model, message_text(comparison))
    _, dataset, split, sample_id = payload["messages"][0]["content"].split()
    expected = {"dataset": dataset, "split": split, "sample_id": sample_id}
    if initial.get("ref") != expected or not isinstance(initial.get("answer"), str):
        raise ValueError("保存された比較の質問と回答が一致しません。")

    messages = [{"role": "assistant", "content": initial.pop("answer")}]
    options = None
    for turn, reply in prior[anchor + 1 :]:
        reply = model_reply(history, turn, reply, model)
        if reply.get("error"):
            continue
        question, selection = question_settings(message_text(turn), SAMPLE_CHAT_DRAFT)
        if options is None:
            options = selection or {}
        messages.extend(
            [
                {"role": "user", "content": question},
                {
                    "role": "assistant",
                    "content": saved_answer(reply, SAMPLE_CHAT_FOOTER),
                },
            ]
        )
    question, selection = question_settings(text, SAMPLE_CHAT_DRAFT)
    if selection is not None and options is not None:
        raise ValueError("自由会話の生成条件を変更するには新しい会話を開いてください。")
    if not question.strip():
        raise ValueError("サンプルについて質問を入力してください。")
    messages.append({"role": "user", "content": question})
    generation = SamplingOptions.model_validate(options or selection or {})
    return {
        "messages": messages,
        "tennis_lab_sample_chat": initial,
        "tennis_lab": generation.model_dump(exclude_none=True),
    }
