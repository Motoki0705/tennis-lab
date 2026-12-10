"""Read the authenticated Open WebUI branch and the matching model's replies."""

from __future__ import annotations

import json
from base64 import b64decode, b64encode
from typing import Any

from ..video_chat import VIDEO_FOOTER

_HISTORY_REFERENCE = "\n\n[event-vlm-history]: /event-vlm-history/"
_REPLY_MISSING = "このモデルの前の回答がありません。回答済みのモデルを選ぶか、新しい会話を開いてください。"


async def read_history(
    metadata: dict[str, Any], user_id: str | None
) -> tuple[dict[str, Any], str]:
    chat_id, message_id = metadata.get("chat_id"), metadata.get("user_message_id")
    if not (user_id and chat_id and isinstance(message_id, str) and message_id):
        raise ValueError(
            "自由会話には Open WebUI の保存されるチャットを使ってください。"
        )
    from open_webui.models.chats import Chats  # type: ignore[import-not-found]

    chat = await Chats.get_chat_metadata_by_id(chat_id)
    if chat is None or chat.user_id != user_id:
        raise ValueError("自分の保存された会話を開いてください。")
    return await Chats.get_messages_map_by_chat_id(chat_id) or {}, message_id


def turns(
    history: dict[str, Any], current: str
) -> tuple[dict[str, Any], list[tuple[dict[str, Any], dict[str, Any]]]]:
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
    branch.reverse()
    if len(branch) % 2 != 1 or branch[-1].get("role") != "user":
        raise ValueError("保存された質問と回答を順番に開いてください。")
    pairs = list(zip(branch[:-1:2], branch[1::2], strict=True))
    if any(
        question.get("role") != "user" or reply.get("role") != "assistant"
        for question, reply in pairs
    ):
        raise ValueError("保存された質問と回答を順番に開いてください。")
    return branch[-1], pairs


def message_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if not isinstance(content, str):
        raise ValueError("自由会話ではテキストで質問してください。")
    return content


def model_reply(
    history: dict[str, Any],
    turn: dict[str, Any],
    reply: dict[str, Any],
    model: str,
) -> dict[str, Any]:
    if reply.get("model") == model:
        return reply
    for child in reversed(turn.get("childrenIds") or []):
        candidate = history.get(child, {})
        if candidate.get("model") == model and candidate.get("role") == "assistant":
            return dict(candidate)
    raise ValueError(_REPLY_MISSING)


def final_text(reply: dict[str, Any]) -> str:
    # Open WebUI 0.14 keeps final text and reasoning in separate output items.
    text = "".join(
        part["text"]
        for item in reply.get("output") or []
        if item.get("type") == "message"
        for part in item.get("content") or []
        if part.get("type") == "output_text"
    )
    return text or reply.get("content") or ""


def _answer_before_footer(text: str, footer: str) -> str | None:
    answer, separator, _ = text.rpartition(footer)
    if separator:
        return answer
    # Open WebUI trims the leading newlines when the footer is the whole reply.
    if text.lstrip("\n").startswith(footer.lstrip("\n")):
        return ""
    return None


def check_comparison_start(history: dict[str, Any], current: str) -> None:
    _, prior = turns(history, current)
    for turn, reply in prior:
        command = message_text(turn).split(maxsplit=1)
        for candidate in (
            reply,
            *(history.get(key, {}) for key in turn.get("childrenIds") or []),
        ):
            if candidate.get("error"):
                continue
            text = final_text(candidate)
            has_video_reply = _answer_before_footer(text, VIDEO_FOOTER) is not None
            if text and (command[:1] == ["/sample"] or has_video_reply):
                raise ValueError(
                    "別のサンプルを比較するには新しい会話を開いてください。"
                )


def saved_answer(reply: dict[str, Any], footer: str) -> str:
    answer = _answer_before_footer(final_text(reply), footer)
    if answer is None:
        raise ValueError(_REPLY_MISSING)
    return answer


def history_reference(state: dict[str, Any]) -> str:
    # Open WebUI saves the Markdown text. The renderer consumes link definitions.
    payload = b64encode(json.dumps(state, ensure_ascii=False).encode()).decode()
    return f"{_HISTORY_REFERENCE}{payload}\n"


def saved_state(reply: dict[str, Any]) -> dict[str, Any] | None:
    _, separator, rest = final_text(reply).rpartition(_HISTORY_REFERENCE)
    if not separator:
        return None
    try:
        fields = json.loads(b64decode(rest.partition("\n")[0], validate=True))
        if isinstance(fields, dict):
            return fields
    except ValueError as exc:
        raise ValueError("保存された Event VLM の入力条件を読み取れません。") from exc
    raise ValueError("保存された Event VLM の入力条件を読み取れません。")


def question_settings(text: str, command: str) -> tuple[str, dict[str, Any] | None]:
    if not text.startswith(command):
        return text, None
    header, _, question = text.partition("\n")
    try:
        settings = json.loads(header.removeprefix(command))
        if isinstance(settings, dict):
            return question.strip(), settings
    except ValueError as exc:
        raise ValueError(
            "入力設定を読み取れません。設定画面から入力欄に反映し直してください。"
        ) from exc
    raise ValueError(
        "入力設定を読み取れません。設定画面から入力欄に反映し直してください。"
    )
