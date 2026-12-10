"""Resolve the sample command and explicit serving overrides into a named condition."""

from __future__ import annotations

import hashlib
from typing import Annotated, Any, Literal

from pydantic import Field

from src.tasks.event_vlm.contact_tool import (
    CONTACT_TOOL,
    TOOL_CHOICE,
    thinking_template_options,
)
from src.tasks.event_vlm.evaluation.inference import candidate_seed
from src.tasks.event_vlm.evaluation.scoring import AnswerFormat
from src.tasks.event_vlm.schema import Nonempty, Record, Sha256

from ..engine.profile import PROFILES, ModelProfile
from ..generation import (
    PRESET_VALUES,
    SAMPLING_FIELDS,
    THINKING_CHAT_OUTPUT_TOKENS,
    OutputTokens,
    PresencePenalty,
    Preset,
    SamplingOptions,
    Seed,
    Temperature,
    TopK,
    TopP,
)
from .samples import A1_DATASET, SampleRef
from .video_input import Upload


class Options(SamplingOptions):
    enable_thinking: bool | None = None
    show_upstream_kind: bool | None = None
    answer_format: AnswerFormat | None = None


class SampleChat(Record):
    ref: SampleRef
    answer_format: AnswerFormat
    show_upstream_kind: bool
    enable_thinking: bool
    question_sha256: Sha256
    video_payload_sha256: Annotated[list[Sha256], Field(min_length=1)]


class ChatMessage(Record):
    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: str | list[dict[str, Any]] | None = None
    name: str | None = None

    def command(self) -> str:
        if self.role != "user":
            raise ValueError("The last message must be a user sample command")
        if isinstance(self.content, str):
            return self.content
        if isinstance(self.content, list) and len(self.content) == 1:
            (part,) = self.content
            if part.get("type") == "text" and isinstance(part.get("text"), str):
                return str(part["text"])
        raise ValueError("The user message must contain one text sample command")


class StreamOptions(Record):
    include_usage: bool = False


class ChatRequest(SamplingOptions):
    model: Nonempty
    messages: Annotated[list[ChatMessage], Field(min_length=1)]
    stream: bool = False
    stream_options: StreamOptions | None = None
    n: Literal[1] = 1
    tennis_lab: Options = Field(default_factory=Options)
    tennis_lab_trace: bool = False
    tennis_lab_video: Upload | None = None
    tennis_lab_sample_chat: SampleChat | None = None
    max_completion_tokens: OutputTokens | None = None
    max_tokens: OutputTokens | None = None
    user: str | None = None

    def sample(self) -> SampleRef:
        parts = self.messages[-1].command().split()
        if not parts or parts[0] != "/sample" or len(parts) not in (3, 4):
            raise ValueError("Expected /sample [dataset] <split> <sample_id>")
        dataset, split, sample_id = (
            [A1_DATASET, *parts[1:]] if len(parts) == 3 else parts[1:]
        )
        if split == "test":
            raise ValueError("The test split is excluded from serving")
        result: SampleRef = SampleRef.model_validate(
            {"dataset": dataset, "split": split, "sample_id": sample_id}
        )
        return result

    def overrides(self, generation: SamplingOptions | None = None) -> dict[str, Any]:
        overrides: dict[str, Any] = (
            generation.model_dump(exclude_none=True) if generation is not None else {}
        )
        top_level = self.model_dump(
            include={
                *SAMPLING_FIELDS,
                "generation_preset",
                "max_new_tokens",
                "max_tokens",
                "max_completion_tokens",
            },
            exclude_none=True,
        )
        inputs = (
            *self.tennis_lab.model_dump(exclude_none=True).items(),
            *top_level.items(),
        )
        for key, value in inputs:
            target = (
                "max_new_tokens"
                if key in {"max_tokens", "max_completion_tokens"}
                else key
            )
            if target in overrides and overrides[target] != value:
                raise ValueError(f"Conflicting {target} values")
            overrides[target] = value
        return overrides


class Condition(Record):
    enable_thinking: bool
    show_upstream_kind: bool = False
    answer_format: AnswerFormat
    max_new_tokens: OutputTokens
    temperature: Temperature
    top_p: TopP
    top_k: TopK
    presence_penalty: PresencePenalty | None = None
    seed: Seed | None = None

    def applied(self) -> dict[str, Any]:
        return {
            **self.model_dump(mode="json"),
            "presence_penalty": self.presence_penalty or 0,
        }

    def request_body(
        self, model_id: str, sample_id: str, messages: list[dict[str, Any]]
    ) -> dict[str, Any]:
        template = thinking_template_options(
            enable_thinking=self.enable_thinking, model="M2"
        )
        body = {
            "model": model_id,
            "messages": messages,
            "chat_template_kwargs": template,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "max_completion_tokens": self.max_new_tokens,
            "return_token_ids": True,
            "skip_special_tokens": not self.enable_thinking
            and self.answer_format != "tool_call",
        }
        if self.seed is not None:
            body["seed"] = candidate_seed(self.seed, sample_id)
        if self.presence_penalty is not None:
            body["presence_penalty"] = self.presence_penalty
        if self.answer_format == "tool_call":
            # vLLM reorders the tool fields during OpenAI validation. Qwen's
            # template serializes the tool dict directly, so pass the evaluator's
            # original order to the renderer while retaining the named-call schema.
            template["tools"] = [CONTACT_TOOL]
            body.update(
                tools=[CONTACT_TOOL], tool_choice=TOOL_CHOICE, parallel_tool_calls=False
            )
        return body


def _registered_condition(
    profile: ModelProfile, *, qa: bool, is_contact: bool
) -> Condition:
    # The DB QA evaluator offers the same tool definition for contact questions
    # and uses free text for enum, integer and duration answers.
    max_tokens = 256 if qa and not profile.enable_thinking else profile.max_new_tokens
    return Condition(
        enable_thinking=profile.enable_thinking,
        answer_format="tool_call" if is_contact else "free",
        max_new_tokens=max_tokens,
        temperature=profile.temperature,
        top_p=profile.top_p,
        top_k=profile.top_k,
        seed=0 if profile.temperature else None,
    )


def resolve(
    model_id: str,
    *,
    qa: bool,
    is_contact: bool,
    overrides: dict[str, Any],
    profile: ModelProfile | None = None,
    default_preset: Preset = "evaluation",
    default_thinking: bool | None = None,
) -> tuple[str, Condition, Preset]:
    profile = profile or PROFILES.models[model_id]
    default = _registered_condition(profile, qa=qa, is_contact=is_contact)
    overrides = dict(overrides)
    requested = overrides.pop("generation_preset", default_preset)
    preset = default_preset if requested == "custom" else requested
    thinking = overrides.get(
        "enable_thinking",
        default.enable_thinking
        if preset == "evaluation" or default_thinking is None
        else default_thinking,
    )
    if preset == "auto":
        preset = "qwen-thinking" if thinking else "qwen-instruct"
    recommendation = PRESET_VALUES.get(preset, {})
    if (
        "enable_thinking" in overrides
        and "enable_thinking" in recommendation
        and recommendation["enable_thinking"] != thinking
    ):
        raise ValueError("思考の指定と生成条件のプリセットが一致しません。")
    values = (
        default.model_dump()
        | {"enable_thinking": thinking}
        | recommendation
        | overrides
    )
    if (
        default_preset == "auto"
        and preset != "evaluation"
        and values["enable_thinking"]
        and "max_new_tokens" not in overrides
    ):
        values["max_new_tokens"] = max(
            default.max_new_tokens, THINKING_CHAT_OUTPUT_TOKENS
        )
    if values["temperature"] == 0:
        if "seed" in overrides:
            raise ValueError("A seed requires nonzero temperature")
        if overrides.get("top_p", 1) != 1 or overrides.get("top_k", 0) != 0:
            raise ValueError("temperature が 0 のときは top-p=1、top-k=0 を使います。")
        values.update(top_p=1.0, top_k=0, seed=None)
    elif values["seed"] is None:
        values["seed"] = 0
    condition = Condition.model_validate(values)
    if requested == "custom" or any(key in overrides for key in SAMPLING_FIELDS):
        preset = "custom"
    if condition.applied() != default.applied():
        # Preserve the previous condition IDs when presence_penalty is unspecified.
        fields = {"presence_penalty"} if condition.presence_penalty is None else set()
        digest = hashlib.sha256(
            condition.model_dump_json(exclude=fields).encode()
        ).hexdigest()[:12]
        name = f"custom-{digest}"
    elif qa and not profile.enable_thinking:
        name = "db-qa-constrained-greedy" if is_contact else "db-qa-evaluation-greedy"
    else:
        name = profile.a1_condition
    return name, condition, preset


def resolve_video(
    request: ChatRequest, *, training: bool, profile: ModelProfile | None = None
) -> tuple[str, Condition, Preset]:
    upload = request.tennis_lab_video
    assert upload is not None and upload.settings is not None
    overrides = request.overrides(upload.settings.generation)
    if overrides.keys() & {"answer_format", "show_upstream_kind", "enable_thinking"}:
        raise ValueError("プロンプトの種別と思考は動画の入力設定で指定してください。")
    if upload.settings.enable_thinking is not None:
        overrides["enable_thinking"] = upload.settings.enable_thinking
    profile = profile or PROFILES.models[request.model]
    return resolve(
        request.model,
        qa=False,
        is_contact=training,
        overrides=overrides,
        profile=profile,
        default_preset="auto",
    )


def changes_from_registration(
    condition: Condition, profile: ModelProfile, *, is_contact: bool
) -> dict[str, Any]:
    registered = _registered_condition(profile, qa=False, is_contact=is_contact)
    applied = condition.applied()
    changes = {
        key: {"registered": value, "applied": applied[key]}
        for key, value in registered.applied().items()
        if value != applied[key]
    }
    return changes
