"""OpenAI-compatible local chat for dataset comparisons and uploaded videos."""

from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Lock
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    StreamingResponse,
)
from starlette.concurrency import run_in_threadpool

from src.tasks.event_vlm.camera_layout import describe_camera_layout
from src.tasks.event_vlm.contact_tool import (
    ARGUMENTS,
    ContactToolError,
    parse_contact_tool,
)
from src.tasks.event_vlm.db_qa.schema import AnswerSpec
from src.tasks.event_vlm.db_qa.scoring import score_answer
from src.tasks.event_vlm.evaluation.inference import Completion
from src.tasks.event_vlm.evaluation.scoring import (
    AnswerFormat,
    Prediction,
    _parse_row,
    parse_prediction,
)
from src.tasks.event_vlm.evaluation.vllm_video import video_part
from src.tasks.event_vlm.schema import ContactLabel, Sha256

from ..engine.launch import EngineLease
from ..engine.profile import PROFILES, ModelProfile, WeightPin
from ..generation import SAMPLING_FIELDS, Preset
from ..ui_plugins.comparison import PICKER_COMMAND
from ..video_chat import (
    SAMPLE_CHAT_DRAFT,
    SAMPLE_CHAT_SETTINGS_PATH,
    VIDEO_COMMAND,
    VIDEO_MODELS,
    VIDEO_SETTINGS_PATH,
    VIDEO_UNSUPPORTED,
)
from . import engine
from .conditions import ChatRequest, changes_from_registration, resolve, resolve_video
from .media import store_previews
from .picker import SamplePicker
from .replay import Replay
from .samples import A1_DATASET, DatasetUnavailableError, DbQaRelease, Samples
from .settings_ui import settings_page
from .video_input import CAMERAS, VideoSettings, VideoUploads


@dataclass(frozen=True)
class LiveModel:
    summary: str
    weights: Mapping[str, tuple[WeightPin, ...]]
    profile: ModelProfile | None = None
    provenance: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class Journal:
    path: Path
    lock: Lock

    def write(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
        with self.lock, self.path.open("a", encoding="utf-8") as output:
            output.write(line)


def _evaluate(
    completion: Completion,
    reference: ContactLabel | AnswerSpec,
    answer_format: AnswerFormat,
) -> tuple[Prediction | None, Any, Any, bool]:
    answer = (
        completion.final_answer
        if completion.thinking_text is not None
        else completion.text
    )
    prediction = None
    if answer is None:
        if completion.finish_reason == "length":
            prediction = Prediction("truncated")
        else:
            reason = (
                "missing_call"
                if answer_format == "tool_call"
                else "missing_final_answer"
            )
            prediction = Prediction("parse_error", parse_error_reason=reason)
    elif answer_format == "tool_call":
        if completion.tool_parser_mismatch:
            prediction = Prediction("parse_error", parse_error_reason="parser_mismatch")
        else:
            try:
                answer = parse_contact_tool(answer)
            except ContactToolError as exc:
                prediction = Prediction("parse_error", parse_error_reason=exc.reason)
    if isinstance(reference, AnswerSpec) and reference.answer_type != "contact_a1":
        correct, parse_error, _, value = score_answer(reference, answer or "")
        if parse_error:
            prediction = prediction or Prediction("parse_error")
        return prediction, value, reference.value, correct
    label = (
        reference
        if isinstance(reference, ContactLabel)
        else ContactLabel.model_validate(reference.value)
    )
    if prediction is None:
        assert answer is not None
        prediction = parse_prediction(answer)
    value = (
        prediction.label.model_dump(mode="json")
        if prediction.label
        else {"status": prediction.status, "kind": None, "subtype": None}
    )
    return prediction, value, label.model_dump(mode="json"), prediction.label == label


def _submitted(
    completion: Completion, answer_format: AnswerFormat
) -> dict[str, Any] | None:
    answer = _answer(completion)
    if not answer:
        return None
    try:
        if answer_format == "tool_call":
            answer = parse_contact_tool(answer)
        fields = json.loads(answer)
    except ValueError:
        return None
    if isinstance(fields, dict) and fields.keys() == set(ARGUMENTS):
        return {key: fields[key] for key in ARGUMENTS}
    return None


def _trace_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep text and order of video parts without logging the base64 payloads."""
    return [
        {
            **message,
            "content": [
                {
                    "type": "video_url",
                    "sha256": hashlib.sha256(
                        part["video_url"]["url"].encode()
                    ).hexdigest(),
                }
                if part["type"] == "video_url"
                else part
                for part in message["content"]
            ],
        }
        for message in messages
    ]


def _video_hashes(trace: list[dict[str, Any]]) -> list[str]:
    return [
        part["sha256"]
        for message in trace
        for part in message["content"]
        if part["type"] == "video_url"
    ]


def _sse(payload: dict[str, Any]) -> str:
    return "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"


def _error(message: str, code: str, status: int) -> JSONResponse:
    return JSONResponse(
        {"error": {"message": message, "type": code, "code": code, "param": None}},
        status_code=status,
    )


def _embed_response(
    envelope: dict[str, Any], stream: bool, event: str, url: str, notice: str
) -> JSONResponse | StreamingResponse:
    metadata = {**envelope, event: url}
    message = {"role": "assistant", "content": notice}
    if stream:

        async def events() -> AsyncIterator[str]:
            yield _sse(
                {
                    **metadata,
                    "object": "chat.completion.chunk",
                    "choices": [
                        {"index": 0, "delta": message, "finish_reason": "stop"}
                    ],
                }
            )
            yield "data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")
    return JSONResponse(
        {
            **metadata,
            "object": "chat.completion",
            "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        }
    )


def _display(metadata: dict[str, Any]) -> str:
    def label(value: Any) -> str:
        if isinstance(value, dict):
            return " / ".join(
                str(value[key]) if value[key] is not None else "null"
                for key in ("status", "kind", "subtype")
            )
        return str(value)

    def cell(value: Any) -> str:
        return label(value).replace("|", "\\|").replace("\n", " ")

    result = "正解" if metadata["correct"] else "不正解"
    if status := metadata.get("score_status"):
        result += f" ({status})"
    videos = " · ".join(
        f"[映像 {i}]({url})" for i, url in enumerate(metadata["videos"], 1)
    )
    camera_order = describe_camera_layout(metadata["camera_ids"], metadata["layout"])
    return (
        f"\n\n**カメラ順**　{camera_order}\n\n"
        "カメラ番号は表示用です。モデルには番号を入れる前の映像が渡ります。\n"
        f"\n\n| モデルの回答 | 教師ラベル | 厳格採点 |\n| --- | --- | --- |\n"
        f"| {cell(metadata.get('submitted') or metadata['prediction'])} | {cell(metadata['reference'])} | {result} |\n\n"
        f"{videos}\n\n"
        f"`{metadata['model_id']}` · SHA-256 `{metadata['weight_sha256'][:12]}` · "
        f"形式 `{metadata['weight_format']}` · `{metadata['route']}` · `{metadata['condition']}`"
    )


def _conversation_messages(
    request: ChatRequest, *, starts_with_answer: bool = False
) -> tuple[list[dict[str, Any]], int]:
    messages: list[dict[str, Any]] = []
    start = 0
    for index, message in enumerate(request.messages):
        if message.role == "system" and index == 0 and not starts_with_answer:
            start = 1
        elif message.role != (
            "assistant" if (index - start + starts_with_answer) % 2 else "user"
        ):
            raise ValueError("動画の会話履歴は質問と回答を順番に含めてください。")
        if not isinstance(message.content, str) or (
            message.role != "assistant" and not message.content.strip()
        ):
            raise ValueError("動画の会話にはテキストの質問と回答を入力してください。")
        messages.append(
            {
                "role": message.role,
                "content": [{"type": "text", "text": message.content}],
            }
        )
    if messages[-1]["role"] != "user":
        raise ValueError("会話の末尾に質問を入力してください。")
    return messages, start


def _video_answer(completion: Completion) -> str:
    answer = _answer(completion)
    try:
        parsed: str = parse_contact_tool(answer)
        return parsed
    except ContactToolError:
        return answer


def create_app(
    samples: Samples,
    models: Mapping[str, LiveModel],
    replays: Mapping[str, Replay],
    *,
    lease_path: Path,
    journal_path: Path,
    preview_root: Path,
    url: str,
    picker: SamplePicker | None = None,
    client_factory: Callable[[EngineLease], httpx.AsyncClient] = engine.client_for,
) -> FastAPI:
    if models.keys() & replays.keys():
        raise ValueError("A model ID cannot name both an engine and a replay")
    preview_root.mkdir(parents=True, exist_ok=True)
    journal_path.parent.mkdir(parents=True, exist_ok=True)
    journal = Journal(journal_path, Lock())
    uploads = VideoUploads()
    video_model_defaults = {
        name: {
            "enable_thinking": profile.enable_thinking,
            "max_new_tokens": profile.max_new_tokens,
        }
        for name, live in models.items()
        if name in VIDEO_MODELS
        for profile in (live.profile or PROFILES.models[name],)
    }
    app = FastAPI(
        title="Tennis Lab Event VLM", docs_url=None, redoc_url=None, openapi_url=None
    )

    @app.get("/v1/models")  # type: ignore[untyped-decorator]
    def list_models() -> dict[str, Any]:
        listed: dict[str, LiveModel | Replay] = dict(models)
        listed.update(replays)
        return {
            "object": "list",
            "data": [
                {
                    "id": name,
                    "object": "model",
                    "created": 0,
                    "owned_by": "tennis-lab",
                    "description": item.summary,
                }
                for name, item in listed.items()
            ],
        }

    @app.get("/media/{filename}", response_model=None)  # type: ignore[untyped-decorator]
    def preview(filename: str) -> FileResponse | JSONResponse:
        path = preview_root / filename
        if not re.fullmatch(r"[0-9a-f]{64}\.mp4", filename) or not path.is_file():
            return _error("Unknown preview", "not_found", 404)
        return FileResponse(path, media_type="video/mp4")

    @app.get(PICKER_COMMAND, response_model=None)  # type: ignore[untyped-decorator]
    def sample_picker() -> HTMLResponse | JSONResponse:
        if picker is None:
            return _error("No A1 sample picker is registered", "not_found", 404)
        try:
            return HTMLResponse(picker.page)
        except (OSError, ValueError) as exc:
            return _error(str(exc), "dataset_unavailable", 503)

    @app.get(VIDEO_SETTINGS_PATH + "/{digest}", response_model=None)  # type: ignore[untyped-decorator]
    def video_settings(digest: Sha256) -> HTMLResponse:
        try:
            config = uploads.page_config(digest)
        except ValueError as exc:
            return HTMLResponse(str(exc), status_code=404)
        return HTMLResponse(
            settings_page(
                "video_settings.html",
                "auto",
                {**config, "model_defaults": video_model_defaults},
            )
        )

    @app.get(VIDEO_SETTINGS_PATH + "/{token}/source", response_model=None)  # type: ignore[untyped-decorator]
    def video_source(token: Sha256) -> FileResponse | JSONResponse:
        try:
            entry = uploads.setup(token)
        except ValueError as exc:
            return _error(str(exc), "not_found", 404)
        return FileResponse(
            entry.path,
            media_type=entry.media_type,
            headers={"Cache-Control": "no-store"},
        )

    @app.get(SAMPLE_CHAT_SETTINGS_PATH, response_model=None)  # type: ignore[untyped-decorator]
    def sample_chat_settings() -> HTMLResponse:
        return HTMLResponse(
            settings_page(
                "sample_chat_settings.html", "auto", {"command": SAMPLE_CHAT_DRAFT}
            )
        )

    @app.post(VIDEO_SETTINGS_PATH + "/{digest}/draft", response_model=None)  # type: ignore[untyped-decorator]
    async def video_draft(digest: Sha256, request: Request) -> JSONResponse:
        headers = {"Access-Control-Allow-Origin": "null"}
        try:
            settings = VideoSettings.model_validate_json(await request.body())
            result = await run_in_threadpool(uploads.draft, digest, settings)
        except ValueError as exc:
            return JSONResponse(
                {"error": {"message": str(exc)}}, status_code=400, headers=headers
            )
        return JSONResponse(result, headers=headers)

    @app.exception_handler(RequestValidationError)  # type: ignore[untyped-decorator]
    def invalid_request(_request: Request, exc: RequestValidationError) -> JSONResponse:
        body = exc.body if isinstance(exc.body, dict) else {}
        model = body.get("model")
        journal.write(
            {"time": time.time(), "model_id": model, "error": "invalid_request"}
        )
        return _error(
            " / ".join(
                f"{'.'.join(map(str, item['loc']))}: {item['msg']}"
                for item in exc.errors()
            ),
            "invalid_request",
            400,
        )

    @app.post("/v1/chat/completions", response_model=None)  # type: ignore[untyped-decorator]
    async def chat(request: ChatRequest) -> JSONResponse | StreamingResponse:
        started = time.perf_counter()
        timestamp = int(time.time())
        model = request.model
        request_id = "chatcmpl-" + uuid.uuid4().hex
        envelope = {"id": request_id, "created": timestamp, "model": model}
        log: dict[str, Any] = {
            "time": timestamp,
            "request_id": request_id,
            "model_id": model,
        }

        def record(**fields: Any) -> None:
            journal.write({**log, **fields, "seconds": time.perf_counter() - started})

        is_video = request.tennis_lab_video is not None
        is_sample_chat = request.tennis_lab_sample_chat is not None
        conversation = is_video or is_sample_chat
        traced_messages: list[dict[str, Any]] = []
        preset: Preset = "evaluation"
        try:
            saved = None
            lease = None
            condition = None
            db_qa_media = None
            prepared = None
            body: dict[str, Any] = {}
            prompt_ids: list[int] = []
            details: dict[str, Any]
            if is_video and is_sample_chat:
                raise ValueError("添付動画と評価サンプルは同じ要求に指定できません。")
            if (upload := request.tennis_lab_video) is not None:
                if model not in VIDEO_MODELS:
                    raise ValueError(VIDEO_UNSUPPORTED)
                live = models[model]
                log["route"] = "video_chat"
                if upload.settings is None:
                    if request.messages[-1].command().strip() != VIDEO_COMMAND:
                        raise ValueError(
                            "動画の入力設定がありません。/video で設定してください。"
                        )
                    token = await run_in_threadpool(uploads.register, upload)
                    return _embed_response(
                        envelope,
                        request.stream,
                        "tennis_lab_video_settings",
                        f"{url}{VIDEO_SETTINGS_PATH}/{token}",
                        "動画の入力設定を選んで、質問を入力欄に反映できます。",
                    )
                messages, first_user = _conversation_messages(request)
                digest, video_plan, videos = await run_in_threadpool(
                    uploads.prepare, upload
                )
                training = (
                    first_user == len(messages) - 1
                    and video_plan.draft == messages[first_user]["content"][0]["text"]
                )
                profile = live.profile or PROFILES.models[model]
                condition_name, condition, preset = resolve_video(
                    request, training=training, profile=profile
                )
                lease = engine.lease_for(lease_path, model, live.weights)
                video = await run_in_threadpool(video_part, videos[0])
                messages[first_user]["content"].insert(0, video)
                body = condition.request_body(model, digest, messages)
                label = condition.answer_format
                weight_sha = lease.weights[model]
                route = "video_chat"
                camera_ids, layout = CAMERAS, "separate"
                details = {
                    "condition_changes": changes_from_registration(
                        condition, profile, is_contact=training
                    ),
                    "video_sha256": digest,
                    "input_settings": video_plan.info(),
                    "prompt_type": "training" if training else "free",
                    "provenance": dict(
                        live.provenance or {"description": live.summary}
                    ),
                    "request_generation": request.model_dump(
                        include={
                            *SAMPLING_FIELDS,
                            "max_tokens",
                            "max_completion_tokens",
                        },
                        exclude_none=True,
                    ),
                }
                log.update(details)
            elif (source := request.tennis_lab_sample_chat) is not None:
                if model not in VIDEO_MODELS:
                    raise ValueError(VIDEO_UNSUPPORTED)
                if source.ref.dataset != A1_DATASET:
                    raise ValueError("自由会話では A1 のサンプルを選んでください。")
                log.update(route="sample_chat", **source.ref.model_dump(mode="json"))
                history, _ = _conversation_messages(request, starts_with_answer=True)
                overrides = request.overrides()
                if overrides.keys() & {
                    "answer_format",
                    "show_upstream_kind",
                    "enable_thinking",
                }:
                    raise ValueError("自由会話の生成条件を設定画面で指定してください。")
                live = models[model]
                condition_name, condition, preset = resolve(
                    model,
                    qa=False,
                    is_contact=False,
                    overrides=overrides,
                    profile=live.profile,
                    default_preset="auto",
                    default_thinking=source.enable_thinking,
                )
                prepared = await run_in_threadpool(
                    samples.prepare,
                    source.ref,
                    answer_format=source.answer_format,
                    show_upstream_kind=source.show_upstream_kind,
                )
                first = await run_in_threadpool(prepared.video_messages)
                traced_messages = _trace_messages(first + history)
                if (
                    prepared.question_sha256 != source.question_sha256
                    or _video_hashes(traced_messages) != source.video_payload_sha256
                ):
                    raise ValueError("比較時と同じ質問・入力映像を再現できません。")
                lease = engine.lease_for(lease_path, model, live.weights)
                body = condition.request_body(
                    model, source.ref.sample_id, first + history
                )
                videos, camera_ids, layout = (
                    prepared.videos,
                    prepared.camera_ids,
                    prepared.layout,
                )
                details = {
                    **source.ref.model_dump(mode="json"),
                    "input_sha256": prepared.input_sha256,
                    "question_sha256": prepared.question_sha256,
                }
                label = condition.answer_format
                weight_sha = lease.weights[model]
                route = "sample_chat"
            elif request.messages[-1].command().strip() == PICKER_COMMAND:
                if picker is None or (model not in models and model not in replays):
                    return _error("Unknown model or A1 sample picker", "not_found", 404)
                return _embed_response(
                    envelope,
                    request.stream,
                    "tennis_lab_picker",
                    f"{url}{PICKER_COMMAND}",
                    "選択画面でイベントを選ぶと、このチャットで比較できます。",
                )
            else:
                ref = request.sample()
                log.update(ref.model_dump(mode="json"))
                overrides = request.overrides()
                replay = replays.get(model)
                if replay is not None:
                    if overrides:
                        raise ValueError("A saved evaluation run has fixed conditions")
                    saved = replay.get(ref)
                    label = saved.generation.answer_format
                    show_upstream_kind = saved.show_upstream_kind
                    condition_name = f"evaluation-replay/{replay.run_id}"
                    weight_sha = saved.model_files_sha256
                    route = "replay"
                else:
                    live = models[model]
                    dataset, row = await run_in_threadpool(samples.get, ref)
                    lease = engine.lease_for(lease_path, model, live.weights)
                    answer = getattr(row, "answer", None)
                    condition_name, condition, preset = resolve(
                        model,
                        qa=answer is not None,
                        is_contact=answer is None or answer.answer_type == "contact_a1",
                        overrides=overrides,
                        profile=live.profile,
                    )
                    if isinstance(dataset, DbQaRelease):
                        db_qa_media = dataset.media_for(ref.split)
                        if db_qa_media.source == "raw-mp4":
                            condition_name += "/db-qa-raw-mp4"
                        log["input_media"] = db_qa_media.source
                    label = condition.answer_format
                    show_upstream_kind = condition.show_upstream_kind
                    weight_sha = lease.weights[model]
                    route = "sample"
                prepared = await run_in_threadpool(
                    samples.prepare,
                    ref,
                    answer_format=label,
                    show_upstream_kind=show_upstream_kind,
                    replay=saved,
                )
                if condition is not None:
                    messages = await run_in_threadpool(prepared.video_messages)
                    body = condition.request_body(model, ref.sample_id, messages)
                videos, camera_ids, layout = (
                    prepared.videos,
                    prepared.camera_ids,
                    prepared.layout,
                )
                details = {
                    **ref.model_dump(mode="json"),
                    "input_sha256": prepared.input_sha256,
                    "question_sha256": prepared.question_sha256,
                    "origin": prepared.origin,
                }
            if weight_sha is None:
                raise ValueError("The run did not record a weight SHA-256")
            weight_format = lease.weight_format if lease is not None else "replay"
            log.update(
                condition=condition_name,
                route=route,
                weight_sha256=weight_sha,
                weight_format=weight_format,
            )
            settings = (
                condition.applied()
                if condition is not None
                else saved.generation.model_dump(mode="json")
                if saved
                else {}
            )
            generation: dict[str, Any] = {
                "generation_preset": preset,
                "settings": settings,
            }
            if condition is not None and lease is not None:
                if not traced_messages:
                    traced_messages = _trace_messages(body["messages"])
                generation["vllm_sampling"] = {
                    key: body[key]
                    for key in (*SAMPLING_FIELDS, "max_completion_tokens")
                    if key in body
                }
                details["video_payload_sha256"] = _video_hashes(traced_messages)
                log.update(
                    generation, video_payload_sha256=details["video_payload_sha256"]
                )
                async with client_factory(lease) as client:
                    prompt_ids = await engine.preflight(client, lease, body, condition)
            else:
                log.update(generation)
            names = await run_in_threadpool(
                store_previews, preview_root, videos, camera_ids, layout
            )
            metadata: dict[str, Any] = {
                "model_id": model,
                **details,
                "route": route,
                "weight_sha256": weight_sha,
                "weight_format": weight_format,
                "condition": condition_name,
                **generation,
                "layout": layout,
                "views": len(camera_ids),
                "camera_ids": list(camera_ids),
                "videos": [f"{url}/media/{name}" for name in names],
            }
            if lease is not None:
                metadata.update(
                    base_sha256=lease.base_sha256,
                    adapter_sha256=lease.adapter_sha256.get(model),
                    engine_job=lease.queue_job,
                )
            if db_qa_media is not None:
                metadata["input_media"] = db_qa_media.source
        except KeyError as exc:
            record(error="not_found")
            return _error(
                f"Unknown model, dataset, or sample ({exc})", "not_found", 404
            )
        except engine.TokenLimitError as exc:
            detail = str(exc)
            if conversation:
                detail = (
                    f"{PROFILES.runtime.max_model_len:,} token の上限を超えました。"
                    f"{detail} 質問を短くしてください。"
                )
                if is_video:
                    detail += "出力上限や区間・fps・解像度を下げるには、入力設定を開いてください。"
                else:
                    detail += "出力上限は自由会話の開始前に調整できます。"
            record(error=detail)
            return _error(detail, "context_length_exceeded", 400)
        except DatasetUnavailableError as exc:
            record(error=str(exc))
            return _error(str(exc), "dataset_unavailable", 503)
        except (engine.EngineResponseError, httpx.HTTPError) as exc:
            record(error=str(exc))
            return _error(str(exc), "engine_unavailable", 503)
        except (ValueError, FileNotFoundError) as exc:
            record(error=str(exc))
            return _error(str(exc), "invalid_request", 400)

        def finish(completion: Completion, usage: dict[str, Any]) -> str:
            answer = (
                _video_answer(completion)
                if label == "tool_call"
                else _answer(completion)
            )
            if completion.finish_reason == "length":
                limit = settings["max_new_tokens"]
                reason = (
                    "回答が途中で終了しました。"
                    if answer.strip()
                    else "最終回答が生成されませんでした。"
                )
                metadata["output_notice"] = (
                    f"出力上限（{limit:,} token）に達しました。{reason}"
                )
            elif not answer.strip():
                metadata["output_notice"] = (
                    "モデルが最終回答を出さずに生成を終了しました。"
                )
            if conversation:
                assert lease is not None
                metadata["prompt_tokens"] = len(prompt_ids)
                record(
                    output={**metadata, "raw": asdict(completion)},
                    usage=usage,
                    messages=traced_messages,
                    prompt_token_ids_sha256=hashlib.sha256(
                        json.dumps(prompt_ids).encode()
                    ).hexdigest(),
                    tools=body.get("tools"),
                    chat_template_kwargs=body["chat_template_kwargs"],
                    template_sha256=lease.template_sha256,
                )
                return answer if label == "tool_call" else ""
            assert prepared is not None
            prediction, value, reference, correct = _evaluate(
                completion, prepared.reference, label
            )
            if saved is not None and isinstance(prepared.reference, ContactLabel):
                prediction = _parse_row(saved)
                value = (
                    prediction.label.model_dump(mode="json")
                    if prediction.label
                    else {"status": prediction.status, "kind": None, "subtype": None}
                )
                correct = prediction.label == prepared.reference
            if (
                route == "sample"
                and model in VIDEO_MODELS
                and ref.dataset == A1_DATASET
            ):
                metadata["sample_history"] = {
                    "ref": ref.model_dump(mode="json"),
                    "answer_format": label,
                    "show_upstream_kind": show_upstream_kind,
                    "enable_thinking": settings["enable_thinking"],
                    "question_sha256": prepared.question_sha256,
                    "video_payload_sha256": details["video_payload_sha256"],
                    "answer": answer,
                }
            metadata.update(
                prediction=value,
                reference=reference,
                correct=correct,
                raw=asdict(completion),
            )
            if prediction is not None and prediction.label is None:
                metadata["score_status"] = prediction.status
                if prediction.status == "invalid_label":
                    metadata["submitted"] = _submitted(completion, label)
                if prediction.parse_error_reason is not None:
                    metadata["parse_error_reason"] = prediction.parse_error_reason
            if request.tennis_lab_trace and lease is not None:
                metadata["trace"] = {
                    "prompt_token_ids": prompt_ids,
                    "messages": traced_messages,
                    "tools": body.get("tools"),
                    "chat_template_kwargs": body["chat_template_kwargs"],
                    "template_sha256": lease.template_sha256,
                    "profile_sha256": lease.profile_sha256,
                }
            record(
                output={
                    key: value for key, value in metadata.items() if key != "trace"
                },
                usage=usage,
            )
            return _display(metadata)

        def replay_output() -> tuple[Completion, dict[str, Any]]:
            assert saved is not None
            completion = Completion(
                **{key: getattr(saved, key) for key in Completion.__dataclass_fields__}
            )
            return completion, _usage(
                completion.prompt_tokens, completion.generated_tokens
            )

        def decode(
            ids: list[int],
            finish_reason: str,
            stop_reason: Any,
            calls: list[dict[str, Any]],
        ) -> Completion:
            assert lease is not None and condition is not None
            return engine.decode_completion(
                lease, condition, prompt_ids, ids, finish_reason, stop_reason, calls
            )

        if request.stream:

            async def events() -> AsyncIterator[str]:
                def frame(
                    delta: dict[str, Any],
                    *,
                    reason: str | None = None,
                    **additional: Any,
                ) -> str:
                    return _sse(
                        {
                            **envelope,
                            "object": "chat.completion.chunk",
                            "choices": [
                                {"index": 0, "delta": delta, "finish_reason": reason}
                            ],
                            **additional,
                        }
                    )

                def closing(completion: Completion, usage: dict[str, Any]) -> str:
                    tail = finish(completion, usage)
                    return frame(
                        {"content": tail},
                        reason=completion.finish_reason or "stop",
                        tennis_lab=metadata,
                    )

                completed = False
                try:
                    yield frame({"role": "assistant"})
                    if saved is not None:
                        completion, usage = replay_output()
                        if completion.thinking_text:
                            yield frame({"reasoning_content": completion.thinking_text})
                        if label != "tool_call" and (answer := _answer(completion)):
                            yield frame({"content": answer})
                    else:
                        assert lease is not None
                        ids: list[int] = []
                        calls: dict[int, dict[str, Any]] = {}
                        reason, stop_reason, usage = None, None, {}
                        seen_prompt = False
                        generation_started = time.perf_counter()
                        async with client_factory(lease) as client:
                            async for chunk in engine.chunks(client, body):
                                if chunk.get("prompt_token_ids") is not None:
                                    _verify_prompt(chunk, prompt_ids)
                                    seen_prompt = True
                                if chunk.get("usage"):
                                    usage = chunk["usage"]
                                for choice in chunk["choices"]:
                                    delta = choice["delta"]
                                    ids.extend(choice.get("token_ids") or [])
                                    _accumulate_tools(
                                        delta.get("tool_calls") or [], calls
                                    )
                                    if text := delta.get("reasoning"):
                                        yield frame({"reasoning_content": text})
                                    if label != "tool_call" and (
                                        text := delta.get("content")
                                    ):
                                        yield frame({"content": text})
                                    if choice.get("finish_reason") is not None:
                                        reason, stop_reason = (
                                            choice["finish_reason"],
                                            choice.get("stop_reason"),
                                        )
                        if not seen_prompt or reason is None or not usage:
                            raise engine.EngineResponseError(
                                "vLLM stream did not report prompt tokens, usage and completion"
                            )
                        metadata["generation_seconds"] = (
                            time.perf_counter() - generation_started
                        )
                        completion = decode(
                            ids, reason, stop_reason, list(calls.values())
                        )
                    yield closing(completion, usage)
                    completed = True
                    if (
                        request.stream_options is not None
                        and request.stream_options.include_usage
                    ):
                        yield _sse(
                            {
                                **envelope,
                                "object": "chat.completion.chunk",
                                "choices": [],
                                "usage": usage,
                            }
                        )
                except (ValueError, httpx.HTTPError) as exc:
                    record(error=str(exc))
                    completed = True
                    yield _sse(
                        {
                            "error": {
                                "message": str(exc),
                                "type": "engine_unavailable",
                                "code": "engine_unavailable",
                            }
                        }
                    )
                finally:
                    if not completed:
                        record(error="stream_interrupted")
                yield "data: [DONE]\n\n"

            return StreamingResponse(events(), media_type="text/event-stream")

        try:
            if saved is not None:
                completion, usage = replay_output()
            else:
                assert lease is not None
                generation_started = time.perf_counter()
                async with client_factory(lease) as client:
                    result = await engine.complete(client, body)
                metadata["generation_seconds"] = (
                    time.perf_counter() - generation_started
                )
                _verify_prompt(result, prompt_ids)
                (choice,) = result["choices"]
                completion = decode(
                    choice["token_ids"],
                    choice["finish_reason"],
                    choice.get("stop_reason"),
                    choice["message"].get("tool_calls") or [],
                )
                usage = result["usage"]
            answer = "" if label == "tool_call" else _answer(completion)
            message = {
                "role": "assistant",
                "content": answer + finish(completion, usage),
            }
            if completion.thinking_text is not None:
                message["reasoning_content"] = completion.thinking_text
        except (ValueError, httpx.HTTPError) as exc:
            record(error=str(exc))
            return _error(str(exc), "engine_unavailable", 503)
        return JSONResponse(
            {
                **envelope,
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": completion.finish_reason or "stop",
                    }
                ],
                "usage": usage,
                "tennis_lab": metadata,
            }
        )

    return app


def _usage(prompt_tokens: int, completion_tokens: int) -> dict[str, int]:
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


def _answer(completion: Completion) -> str:
    return (
        (completion.final_answer or "")
        if completion.thinking_text is not None
        else completion.text
    )


def _verify_prompt(value: dict[str, Any], ids: list[int]) -> None:
    if value.get("prompt_token_ids") != ids:
        raise engine.EngineResponseError(
            "The generated prompt token IDs differ from preflight"
        )


def _accumulate_tools(
    parts: list[dict[str, Any]], calls: dict[int, dict[str, Any]]
) -> None:
    for part in parts:
        function = calls.setdefault(
            part["index"], {"function": {"name": "", "arguments": ""}}
        )["function"]
        for key in ("name", "arguments"):
            function[key] += (part.get("function") or {}).get(key) or ""
