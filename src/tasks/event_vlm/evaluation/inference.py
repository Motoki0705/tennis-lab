"""Generate A1 answers through the pinned multimodal backends."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol

import torch
from torch import Tensor
from torch.nn.functional import pad

from src.tasks.event_vlm.sft.adapters import EncodedChat, ModelAdapter, video_payloads
from src.tasks.event_vlm.sft.chat import Chat
from src.tasks.event_vlm.vlm_inputs import MODEL_SPECS, VideoFrames

from .scoring import (
    DEFAULT_MAX_NEW_TOKENS,
    FinishReason,
    GenerationSettings,
    SamplingSettings,
)
from .vllm_video import VIDEO_LOADER, PresampledVideoLoader, video_part

VLLM_MODELS = frozenset({"M2", "M3", "M4"})
_SEQUENCES = {"input_ids", "attention_mask", "mm_token_type_ids", "token_type_ids"}
_MEDIA = {
    "pixel_values",
    "pixel_values_videos",
    "image_grid_thw",
    "video_grid_thw",
    "patch_positions",
    "second_per_grid_ts",
}


@dataclass(frozen=True)
class Prompt:
    chat: Chat
    media_root: Path


@dataclass(frozen=True)
class Completion:
    text: str
    prompt_tokens: int
    visual_tokens: int
    generated_tokens: int
    finish_reason: FinishReason | None = None
    thinking_text: str | None = None
    final_answer: str | None = None
    thinking_tokens: int | None = None
    stop_token_id: int | None = None


@dataclass(frozen=True)
class BatchResult:
    completions: list[Completion]
    prepare_seconds: float
    inference_seconds: float


class Backend(Protocol):
    @property
    def runtime(self) -> dict[str, Any]: ...

    def generate(self, prompts: Sequence[Prompt]) -> BatchResult: ...


def collate_chats(chats: Sequence[EncodedChat], pad_id: int) -> dict[str, Tensor]:
    """Left pad text and concatenate media patches in chat and view order."""
    length = max(chat.length for chat in chats)
    keys = chats[0].batch.keys()
    if keys - (_SEQUENCES | _MEDIA) or any(chat.batch.keys() != keys for chat in chats):
        raise ValueError(f"Incompatible generation tensors: {sorted(keys)}")
    batch = {}
    for key in keys:
        values = [chat.batch[key] for chat in chats]
        if key in _SEQUENCES:
            values = [
                pad(
                    tensor,
                    (length - chat.length, 0),
                    value=pad_id if key == "input_ids" else 0,
                )
                for tensor, chat in zip(values, chats, strict=True)
            ]
        batch[key] = torch.cat(values)
    return batch


def _finish_completion(
    completion: Completion,
    tokenizer: Any,
    ids: Sequence[int],
    thinking_end_id: int | None,
) -> Completion:
    if thinking_end_id is None:
        return completion
    if thinking_end_id not in ids:
        return replace(
            completion, thinking_text=completion.text, thinking_tokens=len(ids)
        )
    boundary = ids.index(thinking_end_id)
    reasoning, marker, answer = completion.text.partition("</think>")
    if not marker:
        # The tokenizer can classify the delimiter as a special token.
        reasoning, answer = tokenizer.batch_decode(
            [ids[:boundary], ids[boundary + 1 :]],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
    return replace(
        completion,
        thinking_text=reasoning,
        final_answer=answer,
        thinking_tokens=boundary,
    )


def _stop_index(ids: Sequence[int], eos_ids: Sequence[int]) -> int:
    return next((i for i, token in enumerate(ids) if token in eos_ids), len(ids))


def _snapshot(cache: Path, model: str) -> Path:
    spec = MODEL_SPECS[model]
    repo_id: str = spec.repo_id
    revision: str = spec.revision
    path = cache / ("models--" + repo_id.replace("/", "--")) / "snapshots" / revision
    if not (path / "config.json").is_file():
        raise FileNotFoundError(f"Missing local {model} snapshot at {spec.revision}")
    return path


def _model_path(snapshot: Path, checkpoint: Path | None) -> Path:
    if checkpoint is None:
        return snapshot
    if not checkpoint.is_dir():
        raise ValueError(
            "Checkpoint must be a local Hugging Face model or PEFT adapter directory"
        )
    if (checkpoint / "adapter_config.json").is_file():
        return snapshot
    with (checkpoint / "config.json").open(encoding="utf-8") as handle:
        model_type = json.load(handle)["model_type"]
    with (snapshot / "config.json").open(encoding="utf-8") as handle:
        if model_type != json.load(handle)["model_type"]:
            raise ValueError("Checkpoint architecture differs from the selected model")
    return checkpoint


def _generation_config(path: Path) -> dict[str, Any]:
    source = path / "generation_config.json"
    if not source.exists():
        return {}
    value = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("generation_config.json must be a JSON object")
    return value


def generation_settings(
    model: str,
    cache: Path,
    *,
    enable_thinking: bool,
    max_new_tokens: int | None,
    max_length: int | None,
    seed: int | None,
) -> GenerationSettings:
    sampling = None
    if seed is not None and not enable_thinking:
        raise ValueError("A sampling seed requires M4 thinking")
    if enable_thinking:
        if model != "M4":
            raise ValueError("Thinking is enabled only for M4")
        configuration = _generation_config(_snapshot(cache, model))
        parameters = {
            key: configuration[key]
            for key in ("temperature", "top_p", "top_k")
            if key in configuration
        }
        if configuration.get("do_sample") is not True or len(parameters) != 3:
            raise ValueError(
                "The pinned M4 generation_config.json must declare sampling, temperature, top_p and top_k"
            )
        sampling = SamplingSettings.model_validate(parameters)
    return GenerationSettings(
        max_new_tokens=max_new_tokens
        if max_new_tokens is not None
        else (16384 if enable_thinking else DEFAULT_MAX_NEW_TOKENS),
        max_length=max_length
        if max_length is not None
        else (32768 if enable_thinking else 8192),
        do_sample=enable_thinking,
        enable_thinking=enable_thinking,
        sampling=sampling,
        seed=(0 if seed is None else seed) if enable_thinking else None,
    )


def _stop_sources(source: Path, adapter: ModelAdapter) -> dict[str, tuple[int, ...]]:
    declared = _generation_config(source).get("eos_token_id")
    if declared is None:
        declared = []
    if type(declared) is int:
        declared = [declared]
    tokenizer_id = adapter.inputs.tokenizer.eos_token_id
    if not isinstance(declared, list) or any(
        type(value) is not int or value < 0 for value in [*declared, tokenizer_id]
    ):
        raise ValueError(
            "The generation config and tokenizer must declare valid EOS token IDs"
        )
    return {
        "generation_config": tuple(declared),
        "tokenizer_eos": (tokenizer_id,),
        "chat_template_turn_end": (adapter.inputs.turn_end_token_id(),),
    }


def _thinking_end_token_id(tokenizer: Any) -> int:
    marker = "</think>"
    token_id = tokenizer.convert_tokens_to_ids(marker)
    if (
        not isinstance(token_id, int)
        or tokenizer.convert_ids_to_tokens(token_id) != marker
    ):
        raise ValueError("The M4 tokenizer must define the thinking delimiter")
    return token_id


class TransformersBackend:
    def __init__(
        self,
        model: str,
        cache: Path,
        checkpoint: Path | None,
        settings: GenerationSettings,
    ):
        if model == "M3":
            raise ValueError(
                "M3 Transformers inference is unverified; use the vLLM backend"
            )
        from transformers import AutoModelForImageTextToText, GenerationConfig

        self.adapter = ModelAdapter.load(model, cache)
        self.settings = settings
        snapshot = _snapshot(cache, model)
        source = _model_path(snapshot, checkpoint)
        self.model = AutoModelForImageTextToText.from_pretrained(
            source,
            trust_remote_code=MODEL_SPECS[model].trust_remote_code,
            dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            local_files_only=True,
            use_safetensors=True,
        )
        if checkpoint is not None and source == snapshot:
            from peft import PeftModel  # type: ignore[import-not-found]

            self.model = PeftModel.from_pretrained(
                self.model, checkpoint, is_trainable=False, local_files_only=True
            )
        self.model.eval()
        tokenizer = self.adapter.inputs.tokenizer
        self.stop_sources = _stop_sources(source, self.adapter)
        self.eos_ids = tuple(
            dict.fromkeys(token for ids in self.stop_sources.values() for token in ids)
        )
        self.thinking_end_id = (
            _thinking_end_token_id(tokenizer) if settings.enable_thinking else None
        )
        self.pad_id = tokenizer.pad_token_id
        if self.pad_id is None:
            self.pad_id = self.eos_ids[0]
        self.config = GenerationConfig(
            do_sample=settings.do_sample,
            num_beams=1,
            max_new_tokens=settings.max_new_tokens,
            pad_token_id=self.pad_id,
            eos_token_id=list(self.eos_ids),
            use_cache=True,
            **(settings.sampling.model_dump() if settings.sampling is not None else {}),
        )
        if settings.seed is not None:
            torch.manual_seed(settings.seed)

    @property
    def runtime(self) -> dict[str, Any]:
        return {
            "torch": version("torch"),
            "transformers": version("transformers"),
            "eos_token_ids": self.eos_ids,
            "eos_tokens": self.adapter.inputs.tokenizer.convert_ids_to_tokens(
                list(self.eos_ids)
            ),
            "stop_token_sources": self.stop_sources,
            "generation_config": self.config.to_dict(),
            "dtype": "bfloat16",
        }

    def generate(self, prompts: Sequence[Prompt]) -> BatchResult:
        start = perf_counter()
        budget = (
            min(self.settings.max_length, self.adapter.inputs.context_length)
            - self.settings.max_new_tokens
        )
        chats = [
            self.adapter.encode(
                p.chat,
                p.media_root,
                max_length=budget,
                enable_thinking=self.settings.enable_thinking,
            )
            for p in prompts
        ]
        batch = collate_chats(chats, self.pad_id)
        prepared = perf_counter()
        with torch.inference_mode():
            result = self.model.generate(
                **{key: value.to("cuda:0") for key, value in batch.items()},
                generation_config=self.config,
            )
            ids = result[:, batch["input_ids"].size(1) :].tolist()
        # Finished rows are padded to the longest continuation in the batch.
        ends = [_stop_index(tokens, self.eos_ids) for tokens in ids]
        continuations = [tokens[:end] for tokens, end in zip(ids, ends, strict=True)]
        inputs = self.adapter.inputs
        texts = inputs.processor.batch_decode(
            continuations, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        completions = []
        for chat, tokens, end, continuation, answer in zip(
            chats, ids, ends, continuations, texts, strict=True
        ):
            stopped = end < len(tokens)
            completion = Completion(
                answer,
                chat.length,
                chat.tokens.image + chat.tokens.video,
                end + int(stopped),
                "stop" if stopped else "length",
                stop_token_id=tokens[end] if stopped else None,
            )
            completions.append(
                _finish_completion(
                    completion, inputs.tokenizer, continuation, self.thinking_end_id
                )
            )
        return BatchResult(completions, prepared - start, perf_counter() - prepared)


def _video_chat(chat: Chat, videos: Sequence[VideoFrames]) -> list[dict[str, Any]]:
    if len(chat.plan.views) != len(videos):
        raise ValueError("Expected one video for each planned view")
    return [
        {
            "role": "user",
            "content": [
                *(video_part(video) for video in videos),
                {"type": "text", "text": chat.question},
            ],
        }
    ]


class VllmBackend:
    def __init__(
        self,
        model: str,
        cache: Path,
        checkpoint: Path | None,
        settings: GenerationSettings,
        *,
        concurrency: int,
        views: int,
    ):
        if model not in VLLM_MODELS:
            raise ValueError(f"The pinned vLLM video backend does not support {model}")
        from vllm import LLM, SamplingParams  # type: ignore[import-not-found]
        from vllm.multimodal.video import (  # type: ignore[import-not-found]
            VIDEO_LOADER_REGISTRY,
        )

        self.adapter = ModelAdapter.load(model, cache)
        self.settings = settings
        snapshot = _snapshot(cache, model)
        source = _model_path(snapshot, checkpoint)
        if checkpoint is not None and source == snapshot:
            raise ValueError(
                "PEFT adapters require the Transformers backend or a merged checkpoint"
            )
        VIDEO_LOADER_REGISTRY.register(VIDEO_LOADER)(PresampledVideoLoader)
        self.model = LLM(
            model=str(source),
            tokenizer=str(snapshot),
            trust_remote_code=MODEL_SPECS[model].trust_remote_code,
            dtype="bfloat16",
            max_model_len=settings.max_length,
            max_num_seqs=concurrency,
            limit_mm_per_prompt={"image": 0, "video": views},
            enable_prefix_caching=False,
            media_io_kwargs={
                "video": {"video_backend": VIDEO_LOADER, "num_frames": -1}
            },
        )
        self.tokenizer = self.model.get_tokenizer()
        self.thinking_end_id = (
            _thinking_end_token_id(self.tokenizer) if settings.enable_thinking else None
        )
        sampling = self.model.model_config.get_diff_sampling_param()
        if settings.sampling is None:
            sampling["temperature"] = 0.0
        else:
            sampling.update(settings.sampling.model_dump(), seed=settings.seed)
        sampling["max_tokens"] = settings.max_new_tokens
        self.config = SamplingParams.from_optional(**sampling)
        self.sampling_params = self._effective_sampling_params()
        self.eos_ids = sorted(self.sampling_params["_all_stop_token_ids"])
        if not self.eos_ids:
            raise ValueError("The vLLM model must declare a stop token")

    def _effective_sampling_params(self) -> dict[str, Any]:
        from msgspec import structs, to_builtins  # type: ignore[import-not-found]

        # Record the values resolved by vLLM's input processor on a copy.
        # LLM.chat receives the original parameters and applies its own defaults.
        processor = self.model.input_processor
        effective = self.config.clone()
        processor.apply_watermarking(
            effective, processor.resolve_watermarking(effective)
        )
        effective.update_from_generation_config(
            processor.generation_config_fields, processor.renderer.get_eos_token_id()
        )
        effective.update_from_tokenizer(self.tokenizer)
        result: dict[str, Any] = to_builtins(structs.asdict(effective))
        return result

    @property
    def runtime(self) -> dict[str, Any]:
        return {
            "torch": version("torch"),
            "transformers": version("transformers"),
            "vllm": version("vllm"),
            "eos_token_ids": self.eos_ids,
            "eos_tokens": self.tokenizer.convert_ids_to_tokens(self.eos_ids),
            "sampling_params": self.sampling_params,
            "chat_template_kwargs": {"enable_thinking": self.settings.enable_thinking},
            "video_loader": VIDEO_LOADER,
            "do_sample_frames": False,
            "dtype": "bfloat16",
        }

    def generate(self, prompts: Sequence[Prompt]) -> BatchResult:
        inputs = self.adapter.inputs
        start = perf_counter()
        requests = [
            _video_chat(p.chat, video_payloads(p.chat, p.media_root)) for p in prompts
        ]
        prepared = perf_counter()
        generated = self.model.chat(
            requests,
            self.config,
            use_tqdm=False,
            chat_template_kwargs={"enable_thinking": self.settings.enable_thinking},
        )
        completions = []
        for request in generated:
            ids = request.prompt_token_ids
            if ids is None:
                raise ValueError("vLLM did not return the expanded prompt token IDs")
            visual = ids.count(inputs.video_token_id) + ids.count(inputs.image_token_id)
            if not visual:
                raise ValueError("vLLM returned a prompt without any visual tokens")
            (output,) = request.outputs
            finish_reason = output.finish_reason
            if finish_reason not in ("stop", "length"):
                raise ValueError(f"Unexpected vLLM finish reason: {finish_reason}")
            tokens = output.token_ids
            end = _stop_index(tokens, self.eos_ids)
            stop_token_id = (
                tokens[end] if finish_reason == "stop" and end < len(tokens) else None
            )
            completion = Completion(
                output.text,
                len(ids),
                visual,
                len(tokens),
                finish_reason,
                stop_token_id=stop_token_id,
            )
            completions.append(
                _finish_completion(
                    completion, self.tokenizer, tokens[:end], self.thinking_end_id
                )
            )
        return BatchResult(completions, prepared - start, perf_counter() - prepared)
