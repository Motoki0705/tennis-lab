"""Read Open WebUI's saved attachment and the selected model's conversation."""

from __future__ import annotations

import asyncio
import re
from base64 import b64encode
from pathlib import Path
from typing import Any

from ..generation import SAMPLING_FIELDS
from ..video_chat import (
    MAX_UPLOAD_BYTES,
    SECOND_VIDEO,
    UPLOAD_SIZE_ERROR,
    VIDEO_COMMAND,
    VIDEO_DRAFT,
    VIDEO_FOOTER,
)
from .chat_history import (
    final_text,
    message_text,
    model_reply,
    question_settings,
    read_history,
    saved_answer,
    saved_state,
    turns,
)
from .sample_chat import sample_chat_request

_ATTACH = "チャットの添付ボタンから動画を1本追加してください。"
_GENERATE = (*SAMPLING_FIELDS, "max_tokens", "max_completion_tokens")
_UNSUPPORTED_GENERATION = {
    "truncate_prompt_tokens",
    "frequency_penalty",
    "repetition_penalty",
    "min_p",
    "logit_bias",
    "stop",
}


def is_sample_command(content: str) -> bool:
    command = content.split(maxsplit=1)
    return bool(command and command[0] in {"/sample", "/samples", "/event-vlm"})


def _attachment(message: dict[str, Any]) -> str | None:
    files = message.get("files") or []
    if len(files) > 1:
        raise ValueError(SECOND_VIDEO)
    if not files:
        return None
    (file,) = files
    content_type = file.get("content_type") or (file.get("file") or {}).get(
        "meta", {}
    ).get("content_type")
    if not isinstance(content_type, str) or not content_type.startswith("video/"):
        raise ValueError("添付できるのは動画1本です。動画ファイルを選んでください。")
    if not isinstance(file.get("id"), str) or not file["id"]:
        raise ValueError(
            "Open WebUI に動画が保存されていません。アップロード完了後に送ってください。"
        )
    return str(file["id"])


def conversation_request(
    body: dict[str, Any], history: dict[str, Any], current: str
) -> tuple[dict[str, Any], str | None]:
    active, prior = turns(history, current)
    for anchor in reversed(range(len(prior))):
        command = message_text(prior[anchor][0]).split(maxsplit=1)
        if command and command[0] == "/sample":
            return sample_chat_request(
                body["model"], history, prior, anchor, active
            ), None
    return _video_request(body, history, current, active, prior)


def _first_generation(reply: dict[str, Any]) -> dict[str, Any]:
    footer = final_text(reply)
    state = saved_state(reply)
    if state is not None:
        overrides = state.get("overrides")
        if isinstance(overrides, dict) and overrides.keys() <= set(_GENERATE):
            limit = re.search(r"^- 生成 [^\n]+ · 出力上限 ([\d,]+)", footer, re.M)
            if limit and not {"max_tokens", "max_completion_tokens"} & overrides.keys():
                return {
                    **overrides,
                    "max_completion_tokens": int(limit[1].replace(",", "")),
                }
            return overrides
        raise ValueError("保存された動画の生成条件を読み取れません。")
    # The legacy greedy request omitted presence_penalty, which vLLM treated as 0.
    limit = re.search(
        r"^- 生成 temperature 0 · top-p 1 · top-k 0 · 最大 ([\d,]+) token$",
        footer,
        re.M,
    )
    if limit:
        return {
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 0,
            "presence_penalty": 0.0,
            "max_completion_tokens": int(limit[1].replace(",", "")),
        }
    raise ValueError("前の生成条件を読み取れません。新しい会話で動画を開いてください。")


def _video_request(
    body: dict[str, Any],
    history: dict[str, Any],
    current: str,
    active: dict[str, Any],
    prior: list[tuple[dict[str, Any], dict[str, Any]]],
) -> tuple[dict[str, Any], str]:
    model = body["model"]
    current_attachment = _attachment(active)
    current_text = message_text(active)
    if current_attachment and any(
        file.get("id") not in {None, current_attachment}
        and str(file.get("content_type", "")).startswith("video/")
        for entry in history.values()
        if entry.get("role") == "user" and entry.get("id") != current
        for file in entry.get("files") or []
    ):
        raise ValueError(SECOND_VIDEO)

    earlier: list[dict[str, str]] = []
    attachment = None
    settings = None
    generation = None
    for turn, reply in prior:
        text = message_text(turn)
        if is_sample_command(text):
            raise ValueError("添付動画を使うには新しい会話を開いてください。")
        if text.strip() == VIDEO_COMMAND:
            if not reply.get("error"):
                attachment = _attachment(turn) or attachment
            continue

        reply = model_reply(history, turn, reply, model)
        if reply.get("error"):
            continue
        answer = saved_answer(reply, VIDEO_FOOTER)
        turn_attachment = _attachment(turn)
        if attachment and turn_attachment and attachment != turn_attachment:
            raise ValueError(SECOND_VIDEO)
        attachment = turn_attachment or attachment
        question, first_settings = question_settings(text, VIDEO_DRAFT)
        if not earlier:
            settings = first_settings or {}
            generation = _first_generation(reply)
        earlier.extend(
            [
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer},
            ]
        )

    if attachment and current_attachment:
        raise ValueError(SECOND_VIDEO)
    attachment = attachment or current_attachment
    if attachment is None:
        raise ValueError(_ATTACH)
    if current_text.strip() == VIDEO_COMMAND:
        if earlier:
            raise ValueError("動画の入力設定を変更するには新しい会話を開いてください。")
        return {"messages": [{"role": "user", "content": VIDEO_COMMAND}]}, attachment

    question, new_settings = question_settings(current_text, VIDEO_DRAFT)
    if settings is not None and new_settings is not None:
        raise ValueError(
            "同じ会話では最初の入力設定を使います。質問だけ入力してください。"
        )
    if not question.strip():
        raise ValueError("動画について質問を入力してください。")
    unsupported = [
        key
        for key in sorted(_UNSUPPORTED_GENERATION)
        if body.get(key) not in (None, "", [], {})
    ]
    if unsupported:
        raise ValueError(
            f"動画の会話では生成設定 {', '.join(unsupported)} は未対応です。設定を解除してください。"
        )
    requested = {key: body[key] for key in _GENERATE if body.get(key) is not None}
    if generation is not None:
        saved = dict(generation)
        if "max_tokens" in saved or "max_completion_tokens" in saved:
            limit = saved.get("max_completion_tokens", saved.get("max_tokens"))
            saved.update(max_tokens=limit, max_completion_tokens=limit)
        if any(saved.get(key) != value for key, value in requested.items()):
            raise ValueError("生成条件を変更するには新しい会話を開いてください。")
    system = [
        {"role": "system", "content": message["content"]}
        for message in body["messages"]
        if message["role"] == "system"
        and not str(message["content"]).startswith("[CONVERSATION SUMMARY]")
    ]
    result: dict[str, Any] = {
        "messages": [*system, *earlier, {"role": "user", "content": question}],
        "tennis_lab_video": {
            "settings": settings if settings is not None else new_settings or {}
        },
    }
    result.update(requested if generation is None else generation)
    return result, attachment


async def read_conversation_request(
    body: dict[str, Any], metadata: dict[str, Any], user_id: str | None
) -> dict[str, Any]:
    history, message_id = await read_history(metadata, user_id)
    payload, file_id = conversation_request(body, history, message_id)
    if file_id is None:
        return {"model": body["model"], "stream": True, **payload}

    from open_webui.models.files import Files  # type: ignore[import-not-found]
    from open_webui.storage.provider import Storage  # type: ignore[import-not-found]

    assert user_id is not None
    file = await Files.get_file_by_id_and_user_id(file_id, user_id)
    if (
        file is None
        or not file.path
        or not str((file.meta or {}).get("content_type", "")).startswith("video/")
    ):
        raise ValueError("添付動画を読み取れません。自分の動画を添付してください。")

    def read() -> str:
        try:
            with Path(Storage.get_file(file.path)).open("rb") as handle:
                data = handle.read(MAX_UPLOAD_BYTES + 1)
        except (OSError, ValueError) as exc:
            raise ValueError(
                "保存された動画を読み取れません。動画を添付し直してください。"
            ) from exc
        if len(data) > MAX_UPLOAD_BYTES:
            raise ValueError(UPLOAD_SIZE_ERROR)
        return b64encode(data).decode("ascii")

    upload = payload.setdefault("tennis_lab_video", {})
    upload["data"] = await asyncio.to_thread(read)
    upload["media_type"] = file.meta["content_type"]
    return {"model": body["model"], "stream": True, **payload}
