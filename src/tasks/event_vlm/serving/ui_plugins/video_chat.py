"""Read Open WebUI's saved attachment and the selected model's conversation."""

from __future__ import annotations

import asyncio
import json
from base64 import b64encode
from pathlib import Path
from typing import Any

from ..video_chat import (
    MAX_UPLOAD_BYTES,
    SECOND_VIDEO,
    UPLOAD_SIZE_ERROR,
    VIDEO_COMMAND,
    VIDEO_DRAFT,
    VIDEO_FOOTER,
)

_ATTACH = "チャットの添付ボタンから動画を1本追加してください。"
_GENERATE = (
    "temperature",
    "top_p",
    "top_k",
    "seed",
    "max_tokens",
    "max_completion_tokens",
)
_UNSUPPORTED_GENERATION = {
    "truncate_prompt_tokens",
    "frequency_penalty",
    "presence_penalty",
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


def _branch(history: dict[str, Any], current: str) -> list[dict[str, Any]]:
    branch = []
    seen = set()
    key: str | None = current
    while key is not None:
        if key in seen or key not in history:
            raise ValueError(
                "Open WebUI の会話履歴を読み取れません。保存された会話を開き直してください。"
            )
        seen.add(key)
        entry = history[key]
        branch.append(entry)
        key = entry.get("parentId")
    return list(reversed(branch))


def _text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if not isinstance(content, str):
        raise ValueError("動画の会話ではテキストで質問してください。")
    return content


def _saved_answer(reply: dict[str, Any]) -> str | None:
    # Open WebUI 0.14 keeps final text and reasoning in separate output items.
    text = "".join(
        part["text"]
        for item in reply.get("output") or []
        if item.get("type") == "message"
        for part in item.get("content") or []
        if part.get("type") == "output_text"
    )
    content = text or reply.get("content") or ""
    answer, separator, _ = content.rpartition(VIDEO_FOOTER)
    return answer if separator else None


def _question(text: str) -> tuple[str, dict[str, Any] | None]:
    if not text.startswith(VIDEO_DRAFT):
        return text, None
    header, _, question = text.partition("\n")
    try:
        settings = json.loads(header.removeprefix(VIDEO_DRAFT))
        if not isinstance(settings, dict):
            raise ValueError("Invalid settings")
    except ValueError as exc:
        raise ValueError(
            "入力設定を読み取れません。設定画面から入力欄に反映し直してください。"
        ) from exc
    return question.strip(), settings


def video_request(
    body: dict[str, Any], history: dict[str, Any], current: str
) -> tuple[dict[str, Any], str]:
    model = body["model"]
    branch = _branch(history, current)
    active = branch[-1]
    questions = branch[:-1:2]
    branch_replies = branch[1::2]
    if (
        active.get("role") != "user"
        or len(branch) % 2 != 1
        or any(
            question.get("role") != "user" or reply.get("role") != "assistant"
            for question, reply in zip(questions, branch_replies, strict=True)
        )
    ):
        raise ValueError("保存された質問と回答を順番に開いてください。")
    current_attachment = _attachment(active)
    current_text = _text(active)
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
    for turn, reply in zip(questions, branch_replies, strict=True):
        text = _text(turn)
        if is_sample_command(text):
            raise ValueError("添付動画を使うには新しい会話を開いてください。")
        if text.strip() == VIDEO_COMMAND:
            if not reply.get("error"):
                attachment = _attachment(turn) or attachment
            continue

        if reply.get("model") == model:
            answer = _saved_answer(reply)
        else:
            answer = next(
                (
                    candidate_answer
                    for child in reversed(turn.get("childrenIds") or [])
                    if (candidate := history.get(child, {})).get("model") == model
                    and (candidate_answer := _saved_answer(candidate)) is not None
                ),
                None,
            )
        if answer is None:
            if reply.get("model") == model and reply.get("error"):
                continue
            raise ValueError(
                "このモデルの前の回答がありません。回答済みのモデルを選ぶか、新しい会話を開いてください。"
            )
        turn_attachment = _attachment(turn)
        if attachment and turn_attachment and attachment != turn_attachment:
            raise ValueError(SECOND_VIDEO)
        attachment = turn_attachment or attachment
        question, first_settings = _question(text)
        if not earlier:
            settings = first_settings or {}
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

    question, new_settings = _question(current_text)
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
    result.update({key: body[key] for key in _GENERATE if body.get(key) is not None})
    return result, attachment


async def read_video_request(
    body: dict[str, Any], metadata: dict[str, Any], user_id: str | None
) -> dict[str, Any]:
    chat_id, message_id = metadata.get("chat_id"), metadata.get("user_message_id")
    if not (user_id and chat_id and message_id):
        raise ValueError(
            "動画の会話には Open WebUI の保存されるチャットを使ってください。"
        )
    from open_webui.models.chats import Chats  # type: ignore[import-not-found]
    from open_webui.models.files import Files  # type: ignore[import-not-found]
    from open_webui.storage.provider import Storage  # type: ignore[import-not-found]

    chat = await Chats.get_chat_metadata_by_id(chat_id)
    if chat is None or chat.user_id != user_id:
        raise ValueError("自分の保存された会話で動画を添付してください。")
    history = await Chats.get_messages_map_by_chat_id(chat_id)
    payload, file_id = video_request(body, history or {}, message_id)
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

    payload.setdefault("tennis_lab_video", {})["data"] = await asyncio.to_thread(read)
    return {"model": body["model"], "stream": True, **payload}
