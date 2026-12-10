"""
title: Event VLM Comparison
version: 1.3.0
"""

import re
from collections.abc import Awaitable, Callable
from typing import Any

from src.tasks.event_vlm.serving.generation import PRESET_LABELS
from src.tasks.event_vlm.serving.ui_plugins.chat_history import (
    check_comparison_start,
    history_reference,
    read_history,
)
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
    read_conversation_request,
)
from src.tasks.event_vlm.serving.video_chat import (
    SAMPLE_CHAT_FOOTER,
    SAMPLE_CHAT_SETTINGS_PATH,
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
    "presence_penalty": "presence_penalty",
    "max_new_tokens": "出力上限",
    "seed": "seed",
}


def _selected_models(metadata: dict[str, Any] | None) -> tuple[str, ...]:
    user_message = (metadata or {}).get("user_message") or {}
    return tuple(user_message.get("models") or ())


def _first_live_model(model_id: str, metadata: dict[str, Any] | None) -> bool:
    first = next(
        (model for model in _selected_models(metadata) if model in VIDEO_MODELS),
        model_id,
    )
    return first == model_id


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
            payload: dict[str, Any] = await read_conversation_request(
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
        user_id = (__user__ or {}).get("id")
        if user_id and context.get("chat_id") and context.get("user_message_id"):
            history, current = await read_history(context, user_id)
            check_comparison_start(history, current)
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
            if _first_live_model(__model__["id"], __metadata__):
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
            route = metadata["route"]
            if route == "video_chat":
                summary, condition = video_condition_text(metadata)
            elif route == "sample_chat":
                condition = (
                    f"- サンプル `{metadata['sample_id']}` · {metadata['prompt_tokens']:,} token\n"
                    f"- 生成 {generation_text(metadata)}"
                )
            else:
                condition = condition_text(metadata)
                generation = generation_text(metadata)
            metadata.pop("trace", None)
            weight = served_weight_text(metadata)
            provenance = model["event_vlm_provenance"]
            unsupported = (
                __metadata__.get(REPLAY_OVERRIDES)
                if __metadata__ is not None and route == "replay"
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
        # Everything after the conversation footer is excluded from model history.
        output_notice = metadata.get("output_notice")
        output_status = f"\n\n**{output_notice}**\n" if output_notice else ""
        if route == "video_chat":
            delta["content"] += (
                f"{VIDEO_FOOTER} · {summary}</summary>\n\n{condition}\n{weight}\n{provenance}\n\n</details>\n"
                + output_status
                + history_reference({"overrides": metadata["request_generation"]})
            )
            return event
        if route == "sample_chat":
            delta["content"] += (
                f"{SAMPLE_CHAT_FOOTER}</summary>\n\n{condition}\n{weight}\n{provenance}\n\n</details>\n"
                + output_status
            )
            return event
        notice = ""
        if unsupported:
            choices = "・".join(unsupported)
            notice = f"\n\n**リプレイでは未対応**　{choices} は適用せず、保存条件で表示します。"
        delta["content"] = (
            f"{output_status}\n\n**{condition}**\n\n{generation}{notice}"
            f"{delta['content']}\n\n<details>\n<summary>来歴</summary>\n\n"
            f"{weight}\n{provenance}\n\n</details>\n"
        )
        if history := metadata.pop("sample_history", None):
            delta["content"] += history_reference(history)
            if _first_live_model(__model__["id"], __metadata__):
                await __event_emitter__(
                    {
                        "type": "embeds",
                        "data": {
                            "embeds": [
                                model["event_vlm_gateway"] + SAMPLE_CHAT_SETTINGS_PATH
                            ]
                        },
                    }
                )
        return event


def _setting_value(value: bool | int | float | None) -> str:
    if value is None:
        return "なし"
    if isinstance(value, bool):
        return "あり" if value else "なし"
    return str(value) if isinstance(value, float) else f"{value:,}"


def generation_text(metadata: dict[str, Any]) -> str:
    settings = metadata["settings"]
    if metadata["route"] == "replay":
        settings = {
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 0,
            "presence_penalty": 0.0,
            **(settings.get("sampling") or {}),
            **settings,
        }
    values = " · ".join(
        f"{GENERATION_LABELS[key]} {_setting_value(settings[key])}"
        for key in (
            "enable_thinking",
            "temperature",
            "top_p",
            "top_k",
            "presence_penalty",
            "seed",
            "max_new_tokens",
        )
    )
    seed = metadata.get("vllm_sampling", {}).get("seed")
    sent = (
        f"（vLLM seed {seed}）" if seed is not None and seed != settings["seed"] else ""
    )
    return f"{PRESET_LABELS[metadata['generation_preset']]} · {values}{sent}"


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
    target = inputs["event_s"]
    event = (
        f"- イベント 元動画 {target:.6f} 秒 · 入力内 {inputs['event_offset_s']:.6f} 秒（{inputs['event_sample']} フレーム目）\n"
        if target is not None
        else ""
    )
    placement = " · ".join(inputs["training_differences"])
    notice = f"- 学習時との違い　{placement}\n" if placement else ""
    frame_times = ", ".join(f"{stamp:.6f}" for stamp in inputs["frame_times_s"])
    return f"{prompt} · {thinking} · {mode} · {condition}", (
        f"- 動画 SHA-256 `{digest}`\n"
        f"- 指定区間 {inputs['interval_start_s']:.6f}〜{inputs['interval_end_s']:.6f} 秒（{inputs['interval_duration_s']:.6f} 秒） · {inputs['fps']} fps · {inputs['width']}×{inputs['height']}\n"
        f"{event}{notice}"
        f"- 入力 {inputs['frames']} フレーム · {metadata['prompt_tokens']:,} token\n"
        f"- 元動画の入力フレーム時刻（秒）　{frame_times}\n"
        f"- 生成 {generation_text(metadata)}\n"
        f"{comparison}"
        "- カメラ cam0。カメラ番号は表示用です。モデルには番号を入れる前の映像が渡ります。"
    )
