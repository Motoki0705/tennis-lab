"""Exercise the public sample/replay API using an in-memory vLLM transport."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from base64 import b64decode, b64encode
from collections.abc import Callable
from dataclasses import dataclass, replace
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit

import av
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from numpy.typing import NDArray

from src.tasks.event_vlm.contact_tool import CONTACT_TOOL, TOOL_CHOICE
from src.tasks.event_vlm.evaluation.scoring import (
    GenerationSettings,
    RawPrediction,
    SamplingSettings,
)
from src.tasks.event_vlm.evaluation.vllm_video import PresampledVideoLoader, video_part
from src.tasks.event_vlm.schema import ContactLabel
from src.tasks.event_vlm.serving.engine.launch import EngineLease
from src.tasks.event_vlm.serving.engine.profile import WeightPin
from src.tasks.event_vlm.serving.gateway import config as serving_config
from src.tasks.event_vlm.serving.gateway import engine
from src.tasks.event_vlm.serving.gateway.app import LiveModel, create_app
from src.tasks.event_vlm.serving.gateway.conditions import resolve
from src.tasks.event_vlm.serving.gateway.media import encode_preview
from src.tasks.event_vlm.serving.gateway.replay import Replay, pinned_rows
from src.tasks.event_vlm.serving.gateway.samples import (
    A1_DATASET,
    DB_QA_DATASET,
    A1Release,
    PreparedSample,
    SampleRef,
    Samples,
)
from src.tasks.event_vlm.serving.registry import Registry
from src.tasks.event_vlm.serving.registry.schema import ModelProfile
from src.tasks.event_vlm.serving.ui_plugins.chat_history import saved_answer
from src.tasks.event_vlm.serving.ui_plugins.open_webui_filter import (
    Filter,
    video_condition_text,
)
from src.tasks.event_vlm.serving.video_chat import SAMPLE_CHAT_FOOTER, VIDEO_FOOTER
from src.tasks.event_vlm.sft.chat import WEB_SETTINGS
from src.tasks.event_vlm.vlm_inputs import VideoFrames
from src.utils.provenance import build_card

WEIGHT = "a" * 64
LABEL = ContactLabel(status="resolved", kind="bounce", subtype="bounce")
TOOL = "<tool_call><function=submit_contact><parameter=status>resolved</parameter><parameter=kind>bounce</parameter><parameter=subtype>bounce</parameter></function></tool_call>"
IDS = [88, 248056, 99]
EOF_SENTINEL = 248046


class Tokenizer:
    eos_token_id = EOF_SENTINEL

    def convert_tokens_to_ids(self, token: str) -> int:
        return {"<|video_pad|>": 248056, "</think>": 248049}[token]

    def decode(self, ids: list[int], **_: bool) -> str:
        return "".join(
            {7: TOOL, 8: "Visible bounce.", 248049: "</think>"}[value] for value in ids
        )

    def batch_decode(self, parts: list[list[int]], **kwargs: bool) -> list[str]:
        return [self.decode(ids, **kwargs) for ids in parts]


def _video() -> VideoFrames:
    pixels: NDArray[np.uint8] = np.zeros((3, 24, 32, 3), np.uint8)
    pixels[0, :, :, 0] = 220
    pixels[1, :, :, 1] = 190
    pixels[2, :, :, 2] = 150
    return VideoFrames(pixels, 20, (0, 2, 7))


class FixtureSamples(Samples):
    def get(self, ref: SampleRef) -> Any:
        if ref.sample_id != "row-1":
            raise KeyError(ref.sample_id)
        return None, SimpleNamespace()

    def prepare(self, ref: SampleRef, **_: Any) -> PreparedSample:
        return PreparedSample(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "video"},
                        {"type": "text", "text": "Classify."},
                    ],
                }
            ],
            (_video(),),
            LABEL,
            "b" * 64,
            "c" * 64,
            "web_annotation",
            "separate",
            ("cam0",),
        )


def _raw() -> RawPrediction:
    return RawPrediction(
        dataset_sha256="6" * 64,
        candidate_id="row-1",
        source="web_annotation",
        reference=LABEL,
        label_disputed=False,
        model="M5",
        revision="b" * 40,
        model_files_sha256=WEIGHT,
        checkpoint=None,
        engine="vllm",
        input=WEB_SETTINGS,
        input_sha256="b" * 64,
        question_sha256="c" * 64,
        show_upstream_kind=False,
        generation=GenerationSettings(
            enable_thinking=True,
            do_sample=True,
            seed=0,
            answer_format="tool_call",
            sampling=SamplingSettings(temperature=1, top_p=0.95, top_k=20),
        ),
        text="Visible bounce.</think>" + TOOL,
        thinking_text="Visible bounce.",
        final_answer=TOOL,
        thinking_tokens=1,
        thinking_end_token_id=248049,
        finish_reason="stop",
        prompt_tokens=3,
        visual_tokens=1,
        generated_tokens=3,
        batch_size=1,
        prepare_seconds=0,
        inference_seconds=0,
        peak_vram_mib=None,
    )


@dataclass
class Fixture:
    client: TestClient
    lease: Path
    journal: Path
    upstream: list[dict[str, Any]]
    client_factory: Callable[[EngineLease], httpx.AsyncClient]

    def request(
        self, model: str = "m2-base", command: str = "/sample val row-1", **fields: Any
    ) -> httpx.Response:
        return self.client.post(
            "/v1/chat/completions",
            json={
                "model": model,
                "messages": [{"role": "user", "content": command}],
                **fields,
            },
        )

    def logs(self) -> list[dict[str, Any]]:
        return [json.loads(line) for line in self.journal.read_text().splitlines()]


@pytest.fixture
def gateway(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Fixture:
    monkeypatch.setattr(engine, "load_tokenizer", lambda *_: Tokenizer())
    lease = EngineLease(
        port=8001,
        api_key="local",
        weight_format="bf16",
        weights={"m2-base": WEIGHT, "m2-grpo-runA-e01": WEIGHT},
        base_sha256=WEIGHT,
        adapter_sha256={},
        profile_sha256="b" * 64,
        tokenizer=tmp_path,
        template_sha256="c" * 64,
        max_model_len=8192,
        queue_job="job",
        expires_at=time.time() + 60,
        startup_seconds=1,
        bytes_on_disk=0,
    )
    path = tmp_path / "engine.json"
    path.write_text(lease.model_dump_json())
    upstream: list[dict[str, Any]] = []
    arguments = LABEL.model_dump_json()
    calls = [
        {"index": 0, "function": {"name": "submit_contact", "arguments": arguments}}
    ]
    usage = {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}

    def vllm(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        upstream.append(payload)
        if request.url.path.endswith("/render"):
            if payload["messages"][-1]["content"][-1]["text"] == "oversized question":
                return httpx.Response(
                    400,
                    json={
                        "error": {
                            "message": "Input length (9421) exceeds model's maximum context length (8192)."
                        }
                    },
                )
            return httpx.Response(
                200,
                json={
                    "token_ids": IDS,
                    "sampling_params": {
                        "max_tokens": min(8189, payload["max_completion_tokens"])
                    },
                },
            )
        if payload.get("stream"):
            frames = [
                {
                    "prompt_token_ids": IDS,
                    "choices": [{"delta": {"role": "assistant"}}],
                },
                {
                    "choices": [
                        {
                            "delta": {"reasoning": "Visible bounce."},
                            "token_ids": [8, 248049],
                        }
                    ]
                },
                {
                    "choices": [
                        {
                            "delta": {"tool_calls": calls},
                            "token_ids": [7, EOF_SENTINEL],
                            "finish_reason": "tool_calls",
                        }
                    ]
                },
                {"choices": [], "usage": usage},
            ]
            sse = (
                "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames)
                + "data: [DONE]\n\n"
            )
            return httpx.Response(
                200, text=sse, headers={"Content-Type": "text/event-stream"}
            )
        tool = "tools" in payload
        return httpx.Response(
            200,
            json={
                "prompt_token_ids": IDS,
                "usage": usage,
                "choices": [
                    {
                        "token_ids": [7 if tool else 8, EOF_SENTINEL],
                        "finish_reason": "tool_calls" if tool else "stop",
                        "message": {"tool_calls": calls}
                        if tool
                        else {"content": "Visible bounce."},
                    }
                ],
            },
        )

    journal = tmp_path / "requests.jsonl"

    def client_factory(_: EngineLease) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url="http://127.0.0.1:8001", transport=httpx.MockTransport(vllm)
        )

    app = create_app(
        FixtureSamples({}),
        {
            "m2-base": LiveModel(
                "Base model evidence",
                {"bf16": (WeightPin(WEIGHT),), "lora": (WeightPin(WEIGHT),)},
            ),
            "m2-grpo-runA-e01": LiveModel(
                "RL Run A model evidence", {"bf16": (WeightPin(WEIGHT),)}
            ),
        },
        {"m5-replay": Replay("m5-run", "M5 saved evaluation", {"row-1": _raw()})},
        lease_path=path,
        journal_path=journal,
        preview_root=tmp_path / "mp4",
        url="http://127.0.0.1:8000",
        client_factory=client_factory,
    )
    return Fixture(TestClient(app), path, journal, upstream, client_factory)


@pytest.mark.parametrize("weight_format", ("bf16", "lora"))
def test_live_payload_preserves_evaluation_tool_and_logs_an_override(
    gateway: Fixture, weight_format: str
) -> None:
    lease = json.loads(gateway.lease.read_text())
    lease["weight_format"] = weight_format
    gateway.lease.write_text(json.dumps(lease))
    response = gateway.request(
        tennis_lab={"show_upstream_kind": True}, tennis_lab_trace=True
    )
    assert response.status_code == 200, response.text
    metadata = response.json()["tennis_lab"]
    assert metadata["weight_format"] == weight_format
    assert (
        f"形式 `{weight_format}`" in response.json()["choices"][0]["message"]["content"]
    )
    assert metadata["prediction"] == metadata["reference"] == LABEL.model_dump()
    assert metadata["correct"] is True
    assert metadata["condition"].startswith("custom-")
    assert metadata["trace"]["prompt_token_ids"] == IDS
    assert metadata["camera_ids"] == ["cam0"]
    outgoing = gateway.upstream[-1]
    assert (
        outgoing["tools"] == [CONTACT_TOOL] and outgoing["tool_choice"] == TOOL_CHOICE
    )
    assert outgoing["chat_template_kwargs"] == {
        "enable_thinking": False,
        "tools": [CONTACT_TOOL],
    }
    assert list(outgoing["chat_template_kwargs"]["tools"][0]["function"]) == [
        "name",
        "description",
        "strict",
        "parameters",
    ]
    assert outgoing["messages"][0]["content"][0] == video_part(_video())
    media = gateway.client.get(urlsplit(metadata["videos"][0]).path)
    assert media.status_code == 200 and media.headers["content-type"] == "video/mp4"
    entry = gateway.logs()[-1]
    assert entry["condition"] == metadata["condition"] and entry["sample_id"] == "row-1"
    assert entry["weight_format"] == entry["output"]["weight_format"] == weight_format
    assert entry["seconds"] > 0 and entry["output"]["raw"]["text"] == TOOL


@pytest.mark.parametrize(
    ("model", "command", "tokens", "status"),
    [
        ("m2-base", "/sample test row-1", 1024, 400),
        ("unknown", "/sample val row-1", 1024, 404),
        ("m2-base", "/sample val missing", 1024, 404),
        ("m2-base", "/sample val row-1", 8190, 400),
    ],
)
def test_invalid_sample_never_reaches_generation(
    gateway: Fixture, model: str, command: str, tokens: int, status: int
) -> None:
    response = gateway.request(model, command, max_completion_tokens=tokens)
    assert response.status_code == status, response.text
    assert len(gateway.upstream) == (1 if tokens == 8190 else 0)
    if tokens == 8190:
        assert response.json()["error"]["code"] == "context_length_exceeded"
    assert "error" in gateway.logs()[-1]


@pytest.fixture(scope="module")
def uploaded_media() -> bytes:
    frames: NDArray[np.uint8] = np.zeros((54, 32, 64, 3), np.uint8)
    frames[..., 0] = np.arange(54)[:, None, None] * 4
    encoded: bytes = encode_preview(VideoFrames(frames, 24, tuple(range(54))))
    return encoded


def test_uploaded_video_draft_and_edited_prompt(
    gateway: Fixture,
    uploaded_media: bytes,
) -> None:
    source = b64encode(uploaded_media).decode()
    digest = hashlib.sha256(uploaded_media).hexdigest()
    response = gateway.request(
        command="/video",
        tennis_lab_video={"data": source, "media_type": "video/mp4"},
    )
    assert response.status_code == 200 and not gateway.upstream
    page = urlsplit(response.json()["tennis_lab_video_settings"]).path
    assert (
        not page.endswith(digest)
        and "チャット入力欄に反映" in gateway.client.get(page).text
    )
    part = gateway.client.get(page + "/source", headers={"Range": "bytes=4-15"})
    assert part.status_code == 206 and part.content == uploaded_media[4:16]
    assert part.headers["Content-Type"] == "video/mp4"
    assert (
        gateway.client.get(page.rsplit("/", 1)[0] + f"/{digest}/source").status_code
        == 404
    )
    settings = {"target_s": 1.0, "width": 96, "height": 64}
    draft = gateway.client.post(page + "/draft", json=settings).json()
    assert draft["draft"].startswith(
        "Classify the contact in this tennis clip at 1.000000 s from the first displayed frame (sample 9 of 17)."
    )
    assert draft["frames"] == 17
    assert draft["visual_tokens_estimate"] == 54

    for use_draft in (True, False):
        text = draft["draft"] if use_draft else draft["draft"] + " Explain in English."
        response = gateway.request(
            command=text, tennis_lab_video={"data": source, "settings": settings}
        )
        assert response.status_code == 200, response.text
        result = response.json()
        metadata = result["tennis_lab"]
        assert metadata["prompt_type"] == ("training" if use_draft else "free")
        assert metadata["video_sha256"] == digest
        assert result["choices"][0]["message"]["content"] == (
            LABEL.model_dump_json() if use_draft else "Visible bounce."
        )
        request = gateway.upstream[-1]
        assert ("tools" in request) is use_draft
        assert (
            request["temperature"],
            request["top_p"],
            request["top_k"],
            request["presence_penalty"],
        ) == (0.7, 0.8, 20, 1.5)
        video, part = request["messages"][0]["content"]
        assert part["text"] == text
        pixels, times = PresampledVideoLoader.load_bytes(
            b64decode(video["video_url"]["url"].split(",")[1]),
            num_frames=-1,
        )
        assert pixels.shape == (17, 64, 96, 3)
        assert [timestamp / times["fps"] for timestamp in times["frames_indices"]] == [
            i / 8 for i in range(17)
        ]
        assert pixels[-1, 32, 45, 0] - pixels[0, 32, 45, 0] > 180
        preview = gateway.client.get(urlsplit(metadata["videos"][0]).path)
        with av.open(BytesIO(preview.content)) as player:
            assert [
                (frame.width, frame.height) for frame in player.decode(video=0)
            ] == [(96, 64)] * 17
        entry = gateway.logs()[-1]
        assert (
            entry["messages"][0]["content"][0]["sha256"]
            == hashlib.sha256(video["video_url"]["url"].encode()).hexdigest()
        )
        assert entry["settings"]["enable_thinking"] is False
        assert entry["output"]["provenance"]["description"] == "Base model evidence"


@pytest.mark.parametrize("budget_error", (False, True))
def test_video_chat_context_is_preserved_at_preflight(
    gateway: Fixture,
    uploaded_media: bytes,
    budget_error: bool,
) -> None:
    last = "oversized question" if budget_error else "Can you expand?"
    history = [
        {"role": "user", "content": "What happens?"},
        {"role": "assistant", "content": "The first answer"},
        {"role": "user", "content": last},
    ]
    upload = {
        "data": b64encode(uploaded_media).decode(),
        "settings": {
            "duration_s": 0.75,
            "start_s": 0.5,
            "fps": 4,
            "width": 80,
            "height": 48,
        },
    }
    response = gateway.request(messages=history, tennis_lab_video=upload)
    render = gateway.upstream[0]
    assert [message["content"][-1]["text"] for message in render["messages"]] == [
        message["content"] for message in history
    ]
    assert [len(message["content"]) for message in render["messages"]] == [2, 1, 1]
    assert "truncate_prompt_tokens" not in render
    if budget_error:
        assert response.status_code == 400 and len(gateway.upstream) == 1
        assert response.json()["error"]["code"] == "context_length_exceeded"
        assert "質問を短く" in response.json()["error"]["message"]
    else:
        assert response.status_code == 200, response.text
        settings = response.json()["tennis_lab"]["input_settings"]
        assert (settings["frames"], settings["first_s"], settings["last_s"]) == (
            4,
            0.5,
            1.25,
        )
        assert gateway.upstream[1]["messages"] == render["messages"]
    replay = gateway.request(
        model="m5-replay", messages=history, tennis_lab_video=upload
    )
    assert (
        replay.status_code == 400
        and "自由会話は未対応" in replay.json()["error"]["message"]
    )


@pytest.mark.parametrize(
    ("generation", "thinking", "preset", "expected_changes"),
    [
        (
            {},
            None,
            "qwen-thinking",
            {
                "temperature": {"registered": 0.7, "applied": 1.0},
                "top_p": {"registered": 0.8, "applied": 0.95},
                "presence_penalty": {"registered": 0, "applied": 1.5},
                "max_new_tokens": {"registered": 1024, "applied": 4096},
            },
        ),
        (
            {"tennis_lab": {"generation_preset": "evaluation"}},
            None,
            "evaluation",
            {},
        ),
        (
            {},
            False,
            "qwen-instruct",
            {
                "enable_thinking": {"registered": True, "applied": False},
                "presence_penalty": {"registered": 0, "applied": 1.5},
            },
        ),
    ],
    ids=["default-thinking", "registered-sampling", "default-instruct"],
)
def test_video_chat_reports_run_a_generation_and_changes(
    gateway: Fixture,
    uploaded_media: bytes,
    generation: dict[str, Any],
    thinking: bool | None,
    preset: str,
    expected_changes: dict[str, Any],
) -> None:
    response = gateway.request(
        model="m2-grpo-runA-e01",
        command="Describe the ball.",
        tennis_lab_video={
            "data": b64encode(uploaded_media).decode(),
            "settings": {"width": 96, "height": 64, "enable_thinking": thinking},
        },
        **generation,
    )
    assert response.status_code == 200, response.text
    report = response.json()["tennis_lab"]
    request = gateway.upstream[-1]
    assert (request["temperature"], request["top_p"], request["top_k"]) == (
        (1, 0.95, 20) if preset == "qwen-thinking" else (0.7, 0.8, 20)
    )
    assert report["generation_preset"] == preset
    assert report["condition_changes"] == expected_changes
    assert gateway.logs()[-1]["condition_changes"] == expected_changes
    summary, details = video_condition_text(report)
    assert "サンプリング" in summary
    if thinking is False:
        assert "思考 あり → なし" in details
    if not expected_changes:
        assert "登録値からの変更" not in details


@pytest.mark.parametrize("fault", [None, "changed-video", "oversized"])
def test_sample_chat_reuses_comparison_history_before_generation(
    gateway: Fixture, fault: str | None
) -> None:
    comparison = gateway.request(tennis_lab_trace=True).json()["tennis_lab"]
    initial = comparison["sample_history"]
    assert initial.pop("answer") == LABEL.model_dump_json()
    if fault == "changed-video":
        initial["video_payload_sha256"] = ["f" * 64]
    messages = [
        {"role": "assistant", "content": LABEL.model_dump_json()},
        {"role": "user", "content": "What color is the ball?"},
        {"role": "assistant", "content": "Bright yellow."},
        {
            "role": "user",
            "content": "oversized question"
            if fault == "oversized"
            else "Where did it land?",
        },
    ]
    previous_calls = len(gateway.upstream)
    response = gateway.request(messages=messages, tennis_lab_sample_chat=initial)
    if fault == "changed-video":
        assert response.status_code == 400
        assert (
            "同じ質問・入力映像を再現できません" in response.json()["error"]["message"]
        )
        assert len(gateway.upstream) == previous_calls
        return
    render = gateway.upstream[previous_calls]
    assert render["messages"][0] == gateway.upstream[0]["messages"][0]
    assert render["messages"][1:] == [
        {"role": item["role"], "content": [{"type": "text", "text": item["content"]}]}
        for item in messages
    ]
    assert "tools" not in render
    if fault == "oversized":
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "context_length_exceeded"
        assert len(gateway.upstream) == previous_calls + 1
    else:
        assert response.status_code == 200, response.text
        report = gateway.logs()[-1]
        assert report["route"] == "sample_chat"
        assert report["generation_preset"] == "qwen-instruct"
        assert report["video_payload_sha256"] == comparison["video_payload_sha256"]
        assert report["messages"][0] == comparison["trace"]["messages"][0]
        assert gateway.upstream[previous_calls + 1]["messages"] == render["messages"]


@pytest.mark.parametrize("route", ["video_chat", "sample_chat"])
@pytest.mark.parametrize(("limit", "status"), [(None, 200), (512, 200), (8190, 400)])
def test_chat_reserves_the_selected_completion_budget_before_generating(
    gateway: Fixture, uploaded_media: bytes, route: str, limit: int | None, status: int
) -> None:
    options = {} if limit is None else {"max_new_tokens": limit}
    fields: dict[str, Any]
    if route == "video_chat":
        fields = {
            "tennis_lab_video": {
                "data": b64encode(uploaded_media).decode(),
                "settings": {"generation": options, "enable_thinking": True},
            }
        }
        fields["messages"] = [{"role": "user", "content": "What happens?"}]
    else:
        comparison = gateway.request("m2-grpo-runA-e01").json()["tennis_lab"]
        initial = comparison["sample_history"]
        answer = initial.pop("answer")
        assert initial["enable_thinking"]
        assert comparison["settings"]["max_new_tokens"] == 1024
        fields = {
            "messages": [
                {"role": "assistant", "content": answer},
                {"role": "user", "content": "What happens?"},
            ],
            "tennis_lab_sample_chat": initial,
            "tennis_lab": options,
        }
    count = len(gateway.upstream)
    model = "m2-base" if route == "video_chat" else "m2-grpo-runA-e01"
    response = gateway.request(model, **fields)
    assert response.status_code == status, response.text
    actual = gateway.upstream[count:]
    assert [body["max_completion_tokens"] for body in actual] == [limit or 4096] * (
        2 if status == 200 else 1
    )
    if status == 400:
        error = response.json()["error"]
        assert error["code"] == "context_length_exceeded"
        assert "3 prompt + 8190 output" in error["message"]
    else:
        assert response.json()["tennis_lab"]["settings"]["max_new_tokens"] == (
            limit or 4096
        )


@pytest.mark.parametrize(
    ("route", "reason", "answer", "notice"),
    [
        (
            "sample",
            "length",
            None,
            "出力上限（1,024 token）に達しました。最終回答が生成されませんでした。",
        ),
        ("sample_chat", "stop", None, "モデルが最終回答を出さずに生成を終了しました。"),
        (
            "video_chat",
            "length",
            None,
            "出力上限（4,096 token）に達しました。最終回答が生成されませんでした。",
        ),
        (
            "video_chat",
            "length",
            "The ball",
            "出力上限（4,096 token）に達しました。回答が途中で終了しました。",
        ),
    ],
)
def test_stream_explains_output_termination_without_changing_model_history(
    gateway: Fixture,
    uploaded_media: bytes,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    reason: str,
    answer: str | None,
    notice: str,
) -> None:
    fields: dict[str, Any] = {}
    if route == "video_chat":
        fields = {
            "command": "What happens?",
            "tennis_lab_video": {
                "data": b64encode(uploaded_media).decode(),
                "settings": {"enable_thinking": True},
            },
        }
    elif route == "sample_chat":
        previous = gateway.request().json()["tennis_lab"]["sample_history"]
        fields = {
            "tennis_lab_sample_chat": previous,
            "messages": [
                {"role": "assistant", "content": previous.pop("answer")},
                {"role": "user", "content": "What happens?"},
            ],
        }
    decode = engine.decode_completion

    def terminated(*args: Any) -> Any:
        raw = decode(*args)
        return replace(
            raw,
            finish_reason=reason,
            final_answer=answer,
            text=answer or "",
            thinking_text="Internal reasoning",
        )

    monkeypatch.setattr(engine, "decode_completion", terminated)
    response = gateway.request(stream=True, **fields)
    chunks = [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: {")
    ]
    closing = next(chunk for chunk in chunks if "tennis_lab" in chunk)
    assert closing["tennis_lab"]["route"] == route
    assert closing["choices"][0]["finish_reason"] == reason
    assert gateway.logs()[-1]["output"]["output_notice"] == notice

    async def ignore(_: dict[str, Any]) -> None:
        pass

    model = {
        "id": "m2-base",
        "info": {
            "meta": {
                "event_vlm_gateway": "http://127.0.0.1:8000",
                "event_vlm_provenance": "Fixture provenance",
            }
        },
    }
    displayed = asyncio.run(Filter().stream(closing, model, ignore))
    content = displayed["choices"][0]["delta"]["content"]
    assert f"**{notice}**" in content
    if route == "sample":
        from src.tasks.event_vlm.serving.ui_plugins.chat_history import saved_state

        saved = saved_state({"content": content})
        assert saved is not None and saved["answer"] == ""
    else:
        footer = VIDEO_FOOTER if route == "video_chat" else SAMPLE_CHAT_FOOTER
        reply = {"content": ((answer or "") + content).lstrip("\n")}
        assert saved_answer(reply, footer) == (answer or "")


def test_rejects_the_wrong_weight_even_if_the_engine_serves_the_same_model(
    gateway: Fixture,
) -> None:
    lease = json.loads(gateway.lease.read_text())
    lease["weights"]["m2-base"] = "9" * 64
    gateway.lease.write_text(json.dumps(lease))
    response = gateway.request()
    assert response.status_code == 503
    assert "SHA-256 mismatch" in response.json()["error"]["message"]
    assert not gateway.upstream


@pytest.fixture
def standard_config(
    tmp_path: Path, gateway: Fixture, monkeypatch: pytest.MonkeyPatch
) -> serving_config.GatewayConfig:
    registry = Registry.load()
    registry_path = tmp_path / "mvp.json"
    registry.save(registry_path)
    a1_manifest = tmp_path / registry.resolve_dataset(A1_DATASET).manifest.path
    a1_manifest.parent.mkdir(parents=True)
    a1_manifest.touch()
    monkeypatch.setattr(A1Release, "records", lambda *_: {"row-1": SimpleNamespace()})
    monkeypatch.setattr(Samples, "prepare", FixtureSamples.prepare)
    monkeypatch.setattr(
        serving_config,
        "model_provenance",
        lambda _, model_id, **__: build_card(
            model_id, base={}, method="fixture", data={}, checkpoint={}
        ),
    )
    monkeypatch.setattr(
        Replay,
        "load",
        lambda *_, **__: Replay("pinned-run", "replay", {"row-1": _raw()}),
    )
    monkeypatch.setattr(
        serving_config,
        "create_app",
        lambda *args, **kwargs: create_app(
            *args, **kwargs, client_factory=gateway.client_factory
        ),
    )
    # The model's registered pin is authoritative for this app configuration.
    lease = EngineLease.model_validate_json(gateway.lease.read_bytes())
    pin = registry.resolve_model("m2-base").merged.sha256
    gateway.lease.write_text(
        lease.model_copy(
            update={"base_sha256": pin, "weights": {"m2-base": pin}}
        ).model_dump_json()
    )
    return serving_config.GatewayConfig(
        schema_version=1,
        registry=registry_path,
        data_root=tmp_path,
        a1_inputs=tmp_path,
        checkpoint_root=tmp_path,
        replay_root=tmp_path,
        lease=gateway.lease,
        journal=gateway.journal,
        previews=tmp_path / "mp4",
    )


@pytest.mark.parametrize("db_qa", ["omitted", "manifest-only", "missing-loader"])
def test_db_qa_unavailability_preserves_a1_and_replay(
    db_qa: str,
    gateway: Fixture,
    standard_config: serving_config.GatewayConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = standard_config
    if db_qa == "manifest-only":
        registry = Registry.load(config.registry)
        manifest = (
            config.data_root / registry.resolve_dataset(DB_QA_DATASET).manifest.path
        )
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.touch()
    if db_qa == "missing-loader":
        config = config.model_copy(
            update={
                "db_qa_bundles": {
                    "val": serving_config.QaBundle(root=config.data_root, sha256=WEIGHT)
                }
            }
        )

        def unavailable(name: str) -> Any:
            raise ModuleNotFoundError(name=name)

        monkeypatch.setattr(serving_config, "import_module", unavailable)

    gateway.client = TestClient(serving_config.load_app(config))
    assert gateway.request().status_code == 200
    assert gateway.request("m4-replay").status_code == 200
    assert gateway.request("m5-replay").status_code == 200
    calls = len(gateway.upstream)
    qa = gateway.request(command=f"/sample {DB_QA_DATASET} val row-1")
    assert qa.status_code == 503
    assert qa.json()["error"]["code"] == "dataset_unavailable"
    if db_qa == "missing-loader":
        assert "#4021" in qa.json()["error"]["message"]
    assert len(gateway.upstream) == calls


def test_db_qa_raw_mp4_is_labelled_in_response_and_journal(
    standard_config: serving_config.GatewayConfig,
    gateway: Fixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = standard_config.model_copy(
        update={"db_qa_raw_videos": standard_config.data_root}
    )
    monkeypatch.setattr(
        serving_config,
        "_qa_records",
        lambda *_: {
            "row-1": SimpleNamespace(answer=SimpleNamespace(answer_type="contact_a1"))
        },
    )
    gateway.client = TestClient(serving_config.load_app(config))
    result = gateway.request(command=f"/sample {DB_QA_DATASET} val row-1")
    assert result.status_code == 200, result.text
    for metadata in (result.json()["tennis_lab"], gateway.logs()[-1]):
        assert metadata["input_media"] == "raw-mp4"
        assert metadata["condition"].endswith("/db-qa-raw-mp4")


def test_registration_can_add_a_serving_profile_without_breaking_existing_models(
    standard_config: serving_config.GatewayConfig, gateway: Fixture
) -> None:
    registry = Registry.load(standard_config.registry)
    draft = registry.resolve_model("m2-a1-e03").model_copy(
        update={"model_id": "m2-run-b"}
    )
    registry.model_copy(update={"models": (*registry.models, draft)}).save(
        standard_config.registry
    )
    client = TestClient(serving_config.load_app(standard_config))
    assert {model["id"] for model in client.get("/v1/models").json()["data"]} == {
        *(model.model_id for model in registry.models),
        "m4-replay",
        "m5-replay",
    }
    run_b = draft.model_copy(
        update={
            "serving_profile": ModelProfile(
                a1_condition="run-b-approved",
                formats=("lora",),
                enable_thinking=True,
                temperature=0.5,
            )
        },
    )
    registry.model_copy(update={"models": (*registry.models, run_b)}).save(
        standard_config.registry
    )
    gateway.client = TestClient(serving_config.load_app(standard_config))
    assert gateway.request().status_code == 200
    assert "m2-run-b" in {
        model["id"] for model in gateway.client.get("/v1/models").json()["data"]
    }
    live = serving_config._live_models(
        standard_config, Registry.load(standard_config.registry)
    )
    name, settings, preset = resolve(
        "m2-run-b",
        qa=False,
        is_contact=True,
        overrides={},
        profile=live["m2-run-b"].profile,
    )
    assert (name, settings.enable_thinking, settings.temperature) == (
        "run-b-approved",
        True,
        0.5,
    )
    assert preset == "evaluation"


def test_stream_relays_reasoning_and_appends_scoring(gateway: Fixture) -> None:
    response = gateway.request(
        stream=True,
        stream_options={"include_usage": True},
        tennis_lab={"enable_thinking": True},
    )
    assert response.status_code == 200, response.text
    assert response.text.endswith("data: [DONE]\n\n")
    chunks = [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: {")
    ]
    assert chunks[1]["choices"][0]["delta"] == {"reasoning_content": "Visible bounce."}
    report = chunks[2]["tennis_lab"]
    assert report["weight_format"] == "bf16"
    assert "形式 `bf16`" in chunks[2]["choices"][0]["delta"]["content"]
    assert report["correct"] is True
    assert report["raw"]["thinking_text"] == "Visible bounce."
    assert report["raw"]["final_answer"] == TOOL
    assert chunks[3]["usage"]["prompt_tokens"] == 3


def test_replay_uses_fixed_run_and_works_without_an_engine(gateway: Fixture) -> None:
    gateway.lease.unlink()
    models = gateway.client.get("/v1/models").json()["data"]
    assert {row["id"]: row["description"] for row in models} == {
        "m2-base": "Base model evidence",
        "m2-grpo-runA-e01": "RL Run A model evidence",
        "m5-replay": "M5 saved evaluation",
    }
    result = gateway.request("m5-replay").json()
    assert result["choices"][0]["message"]["reasoning_content"] == "Visible bounce."
    assert result["tennis_lab"]["condition"] == "evaluation-replay/m5-run"
    assert result["tennis_lab"]["camera_ids"] == ["cam0"]
    content = result["choices"][0]["message"]["content"]
    assert "**カメラ順**" in content and "(cam0)" in content
    assert "カメラ番号は表示用です。" in content
    assert result["tennis_lab"]["correct"] is True
    assert (
        result["tennis_lab"]["weight_format"]
        == gateway.logs()[-1]["weight_format"]
        == "replay"
    )
    assert gateway.request("m5-replay", temperature=0.0).status_code == 400
    assert not gateway.upstream


def test_pin_raw_before_parsing(tmp_path: Path) -> None:
    path = tmp_path / "raw.jsonl"
    serialized = (_raw().model_dump_json() + "\n").encode()
    path.write_bytes(serialized)
    pin = hashlib.sha256(serialized).hexdigest()
    assert pinned_rows(path, pin)[0].final_answer == TOOL
    path.write_bytes(serialized + b"not JSONL")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        pinned_rows(path, pin)


def test_preview_preserves_nonuniform_timestamps_and_rgb_order() -> None:
    with av.open(BytesIO(encode_preview(_video()))) as video:
        frames = list(video.decode(video=0))
    assert [frame.time for frame in frames] == [0, 0.1, 0.35]
    assert [
        int(frame.to_ndarray(format="rgb24").mean(axis=(0, 1)).argmax())
        for frame in frames
    ] == [0, 1, 2]


def test_run_a_condition_contains_pinned_training_sampling() -> None:
    name, condition, preset = resolve(
        "m2-grpo-runA-e01", qa=False, is_contact=True, overrides={}
    )
    assert name == "rl-run-a-training-sampling"
    assert preset == "evaluation"
    assert (
        condition.enable_thinking,
        condition.temperature,
        condition.top_p,
        condition.top_k,
        condition.max_new_tokens,
    ) == (True, 0.7, 0.8, 20, 1024)
