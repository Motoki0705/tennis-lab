"""
title: Event VLM Comparison
version: 1.0.0
"""

from collections.abc import Awaitable, Callable
from typing import Any

from src.tasks.event_vlm.serving.ui_plugins.comparison import (
    condition_text,
    preview_urls,
    sample_request,
)


class Filter:
    async def request(self, body: dict[str, Any]) -> dict[str, Any]:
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
        payload = sample_request(body["model"], content)
        # Open WebUI uses this to route the response to its chat and message.
        if "metadata" in body:
            payload["metadata"] = metadata
        return payload

    async def stream(
        self,
        event: dict[str, Any],
        __model__: dict[str, Any],
        __event_emitter__: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> dict[str, Any]:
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
            provenance = model["event_vlm_provenance"]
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
        delta["content"] = (
            f"\n\n**{condition}**"
            f"{delta['content']}\n\n<details>\n<summary>来歴</summary>\n\n"
            f"{provenance}\n\n</details>\n"
        )
        return event
