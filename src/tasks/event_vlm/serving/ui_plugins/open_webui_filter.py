"""
title: Event VLM Comparison
version: 1.1.1
"""

from collections.abc import Awaitable, Callable
from typing import Any

from src.tasks.event_vlm.serving.ui_plugins.comparison import (
    PICKER_COMMAND,
    condition_text,
    includes_replay,
    preview_urls,
    sample_request,
    served_weight_text,
)

REPLAY_OVERRIDES = "event_vlm_replay_overrides"


def _selected_models(metadata: dict[str, Any] | None) -> tuple[str, ...]:
    user_message = (metadata or {}).get("user_message") or {}
    return tuple(user_message.get("models") or ())


class Filter:
    async def request(
        self, body: dict[str, Any], __metadata__: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        metadata = body.get("metadata", {})
        user_message = metadata.get("user_message") or {}
        if user_message.get("files"):
            raise ValueError(
                "添付ファイルを外し、フォームからサンプルを選んでください。"
            )
        message = body["messages"][-1]
        content = message["content"]
        if (
            isinstance(content, list)
            and len(content) == 1
            and content[0].get("type") == "text"
        ):
            content = content[0].get("text")
        if message["role"] != "user" or not isinstance(content, str):
            raise ValueError("サンプル指定は /event-vlm のフォームから送ってください。")
        models = _selected_models(__metadata__) or _selected_models(metadata)
        payload, unsupported = sample_request(
            body["model"], content, selected_models=models
        )
        if unsupported and __metadata__ is None:
            raise ValueError(
                "リプレイの条件を表示できません。評価既定を選んでください。"
            )
        if __metadata__ is not None:
            __metadata__.pop(REPLAY_OVERRIDES, None)
            if unsupported:
                __metadata__[REPLAY_OVERRIDES] = unsupported
        # Open WebUI uses this to route the response to its chat and message.
        if "metadata" in body:
            payload["metadata"] = metadata
        return payload

    async def stream(
        self,
        event: dict[str, Any],
        __model__: dict[str, Any],
        __event_emitter__: Callable[[dict[str, Any]], Awaitable[None]],
        __metadata__: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if "tennis_lab_picker" in event:
            gateway = __model__["info"]["meta"]["event_vlm_gateway"]
            location = f"{gateway}{PICKER_COMMAND}"
            if (
                event.get("model") != __model__["id"]
                or event["tennis_lab_picker"] != location
            ):
                return {
                    "error": {
                        "message": "gateway のサンプル選択画面の URL が無効です。"
                    }
                }
            models = _selected_models(__metadata__)
            if models and __model__["id"] in models and __model__["id"] != models[0]:
                event["choices"][0]["delta"]["content"] = (
                    "サンプル選択画面は先頭のモデル列にあります。"
                )
            else:
                if includes_replay((*models, __model__["id"])):
                    location += "?replay=1"
                await __event_emitter__(
                    {"type": "embeds", "data": {"embeds": [location]}}
                )
            return event

        if "tennis_lab" not in event:
            return event

        try:
            metadata = event["tennis_lab"]
            if (
                event["model"] != __model__["id"]
                or metadata["model_id"] != __model__["id"]
            ):
                raise ValueError("gateway のモデルIDが比較モデルと一致しません。")
            model = __model__["info"]["meta"]
            videos = preview_urls(metadata, model["event_vlm_gateway"])
            condition = condition_text(metadata)
            metadata.pop("trace", None)
            weight = served_weight_text(metadata)
            provenance = model["event_vlm_provenance"]
            unsupported = (
                __metadata__.get(REPLAY_OVERRIDES)
                if __metadata__ is not None and metadata["route"] == "replay"
                else None
            )
            (choice,) = event["choices"]
            delta = choice["delta"]
            if not isinstance(delta["content"], str) or not provenance:
                raise ValueError("gateway の回答またはモデル来歴が空です。")
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            return {"error": {"message": f"比較結果を表示できません。{exc}"}}

        await __event_emitter__(
            {
                "type": "files",
                "data": {
                    "files": [
                        {"type": "video", "name": f"入力映像 {index}", "url": url}
                        for index, url in enumerate(videos, 1)
                    ]
                },
            }
        )
        notice = ""
        if unsupported:
            choices = "・".join(unsupported)
            notice = f"\n\n**リプレイでは未対応**　{choices} は適用せず、保存条件で表示します。"
        delta["content"] = (
            f"\n\n**{condition}**{notice}"
            f"{delta['content']}\n\n<details>\n<summary>来歴</summary>\n\n"
            f"{weight}\n{provenance}\n\n</details>\n"
        )
        return event
