"""
title: Event VLM Comparison
version: 1.2.1
"""

import re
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
from src.tasks.event_vlm.serving.ui_plugins.video_chat import (
    is_sample_command,
    read_video_request,
)
from src.tasks.event_vlm.serving.video_chat import (
    VIDEO_FOOTER,
    VIDEO_MODELS,
    VIDEO_SETTINGS_PATH,
    VIDEO_UNSUPPORTED,
)

REPLAY_OVERRIDES = "event_vlm_replay_overrides"
GENERATION_LABELS = {
    "enable_thinking": "思考",
    "temperature": "temperature",
    "top_p": "top-p",
    "top_k": "top-k",
    "max_new_tokens": "出力上限",
    "seed": "seed",
}


def _selected_models(metadata: dict[str, Any] | None) -> tuple[str, ...]:
    user_message = (metadata or {}).get("user_message") or {}
    return tuple(user_message.get("models") or ())


class Filter:
    file_handler = True

    def inlet(self, body: dict[str, Any]) -> dict[str, Any]:
        # Keep uploaded videos out of Open WebUI's retrieval stage. The request
        # hook reads the saved file associated with the authenticated user.
        return body

    async def request(
        self,
        body: dict[str, Any],
        __metadata__: dict[str, Any] | None = None,
        __user__: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        metadata = body.get("metadata", {})
        context = __metadata__ if __metadata__ is not None else metadata
        user_message = context.get("user_message") or metadata.get("user_message") or {}
        message = body["messages"][-1]
        content = message["content"]
        if isinstance(user_message.get("content"), str):
            content = user_message["content"]
        if (
            isinstance(content, list)
            and len(content) == 1
            and content[0].get("type") == "text"
        ):
            content = content[0].get("text")
        if message["role"] != "user" or not isinstance(content, str):
            raise ValueError(
                "質問をテキストで入力するか、 /event-vlm のフォームを使ってください。"
            )
        if not is_sample_command(content):
            if body["model"] not in VIDEO_MODELS:
                raise ValueError(VIDEO_UNSUPPORTED)
            payload: dict[str, Any] = await read_video_request(
                body, context, (__user__ or {}).get("id")
            )
            if "metadata" in body:
                payload["metadata"] = metadata
            return payload
        if user_message.get("files"):
            raise ValueError(
                "添付ファイルを外し、フォームからサンプルを選んでください。"
            )
        models = _selected_models(__metadata__) or _selected_models(metadata)
        sample_payload: dict[str, Any]
        sample_payload, unsupported = sample_request(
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
            sample_payload["metadata"] = metadata
        return sample_payload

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

        if "tennis_lab_video_settings" in event:
            gateway = __model__["info"]["meta"]["event_vlm_gateway"]
            location = event["tennis_lab_video_settings"]
            if (
                event.get("model") != __model__["id"]
                or not isinstance(location, str)
                or not re.fullmatch(
                    re.escape(f"{gateway}{VIDEO_SETTINGS_PATH}/") + r"[0-9a-f]{64}",
                    location,
                )
            ):
                return {"error": {"message": "動画の入力設定画面の URL が無効です。"}}
            models = tuple(
                model
                for model in _selected_models(__metadata__)
                if model in VIDEO_MODELS
            )
            if not models or models[0] == __model__["id"]:
                await __event_emitter__(
                    {"type": "embeds", "data": {"embeds": [location]}}
                )
            else:
                event["choices"][0]["delta"]["content"] = (
                    "動画の入力設定画面は先頭の M2 の列にあります。"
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
            is_video = metadata["route"] == "video_chat"
            if is_video:
                summary, condition = video_condition_text(metadata)
            else:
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
        if is_video:
            delta["content"] += (
                f"{VIDEO_FOOTER} · {summary}</summary>\n\n{condition}\n{weight}\n{provenance}\n\n</details>\n"
            )
            return event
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


def _setting_value(value: bool | int | float | None) -> str:
    if value is None:
        return "なし"
    if isinstance(value, bool):
        return "あり" if value else "なし"
    return f"{value:g}" if isinstance(value, float) else f"{value:,}"


def video_condition_text(metadata: dict[str, Any]) -> tuple[str, str]:
    digest = metadata["video_sha256"]
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("動画の SHA-256 が無効です。")
    settings = metadata["settings"]
    inputs = metadata["input_settings"]
    prompt = {"free": "自由プロンプト", "training": "学習プロンプト"}[
        metadata["prompt_type"]
    ]
    thinking = "思考あり" if settings["enable_thinking"] else "思考なし"
    mode = "greedy" if settings["temperature"] == 0 else "サンプリング"
    changes = metadata["condition_changes"]
    condition = "非評価条件" if changes else "登録条件と一致"
    differences = " · ".join(
        f"{GENERATION_LABELS[key]} {_setting_value(change['registered'])} → {_setting_value(change['applied'])}"
        for key, change in changes.items()
    )
    comparison = f"- 登録値からの変更　{differences}\n" if differences else ""
    target = inputs["target_s"]
    anchor = (
        f" · 判定 {target:g} 秒"
        if target is not None
        else f" · 開始 {inputs['start_s']:g} 秒"
    )
    return f"{prompt} · {thinking} · {mode} · {condition}", (
        f"- 動画 SHA-256 `{digest}`\n"
        f"- 区間 {inputs['duration_s']:g} 秒{anchor} · {inputs['fps']} fps · {inputs['width']}×{inputs['height']}\n"
        f"- 入力 {inputs['frames']} フレーム（{inputs['first_s']:.3f}〜{inputs['last_s']:.3f} 秒） · {metadata['prompt_tokens']:,} token\n"
        f"- 生成 temperature {settings['temperature']:g} · top-p {settings['top_p']:g} · top-k {settings['top_k']} · 最大 {settings['max_new_tokens']:,} token\n"
        f"{comparison}"
        "- カメラ cam0。カメラ番号は表示用です。モデルには番号を入れる前の映像が渡ります。"
    )
