"""Generate A1 answers through the pinned multimodal backends."""

from __future__ import annotations

import hashlib
import json
import os
from collections import deque
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import cached_property
from importlib.metadata import version
from itertools import islice
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Any, Protocol

import torch
from torch import Tensor
from torch.nn.functional import pad

from src.tasks.event_vlm.contact_tool import (
    THINK_END,
    TOOL_OPEN,
    contact_template_options,
)
from src.tasks.event_vlm.sft.adapters import EncodedChat, ModelAdapter, video_payloads
from src.tasks.event_vlm.sft.chat import Chat
from src.tasks.event_vlm.vlm_inputs import EVALUATION_MODEL_SPECS, VideoFrames

from .model_files import model_snapshot, model_source
from .scoring import (
    DEFAULT_MAX_NEW_TOKENS,
    AnswerFormat,
    FinishReason,
    GenerationSettings,
    SamplingSettings,
)
from .tool_generation import (
    QWEN4_PARSER,
    OneVisionContactTool,
    VllmContactTool,
    structured_output_config,
)
from .vllm_video import VIDEO_LOADER, PresampledVideoLoader, video_part

VLLM_MODELS = frozenset({"M2", "M3", "M4", "M5"})
THINKING_MAX_NEW_TOKENS = 65536
THINKING_CONTEXT = {"M2": 73728, "M4": 73728, "M5": 69632}
THINKING_MODELS = frozenset(THINKING_CONTEXT)
_M2_THINKING_SAMPLING = SamplingSettings(
    temperature=1.0,
    top_p=0.95,
    top_k=20,
    presence_penalty=1.5,
    min_p=0.0,
    repetition_penalty=1.0,
)
_M2_THINKING_SAMPLING_SOURCE = (
    "https://huggingface.co/Qwen/Qwen3.5-4B/blob/"
    "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/README.md"
)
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

    @property
    def candidate_id(self) -> str:
        candidate_id: str = self.chat.plan.window.candidate_id
        return candidate_id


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
    tool_parser_mismatch: bool = False
    thinking_end_token_id: int | None = None


@dataclass(frozen=True)
class PreparedBatch:
    prompts: list[Prompt]
    chats: list[EncodedChat]
    tensors: dict[str, Tensor]
    work_seconds: float


@dataclass(frozen=True)
class BatchResult:
    completions: list[Completion]
    prepare_wait_seconds: float
    inference_seconds: float


@dataclass(frozen=True)
class CompletedPrompt:
    prompt: Prompt
    completion: Completion
    prepare_seconds: float
    inference_seconds: float
    batch_size: int
    prepare_work_seconds: float | None = None
    request_seed: int | None = None


class Backend(Protocol):
    @property
    def runtime(self) -> dict[str, Any]: ...

    def generate(self, prompts: Iterable[Prompt]) -> Iterator[CompletedPrompt]: ...


def candidate_seed(seed: int, candidate_id: str) -> int:
    """Use the first 63 bits of SHA-256 over the base seed and candidate ID."""
    digest = hashlib.sha256(f"{seed}\0{candidate_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") >> 1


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
    *,
    native_chat_tokens: bool = False,
) -> Completion:
    if thinking_end_id is None:
        return completion
    if thinking_end_id not in ids:
        return replace(
            completion, thinking_text=completion.text, thinking_tokens=len(ids)
        )
    boundary = ids.index(thinking_end_id)
    if native_chat_tokens:
        reasoning = tokenizer.decode(list(ids[:boundary]))
        answer = tokenizer.decode(list(ids[boundary + 1 :]))
    else:
        reasoning, answer = tokenizer.batch_decode(
            [ids[:boundary], ids[boundary + 1 :]],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
    return replace(
        completion,
        thinking_text=reasoning,
        final_answer=answer,
        thinking_tokens=boundary,
        thinking_end_token_id=thinking_end_id,
    )


def _stop_index(ids: Sequence[int], eos_ids: Sequence[int]) -> int:
    return next((i for i, token in enumerate(ids) if token in eos_ids), len(ids))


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
    answer_format: AnswerFormat = "free",
) -> GenerationSettings:
    sampling = None
    sampling_source = None
    if seed is not None and not enable_thinking:
        raise ValueError("A sampling seed requires thinking mode")
    if enable_thinking:
        if model not in THINKING_MODELS:
            raise ValueError("Thinking is enabled only for M2, M4 and M5")
        if (
            model in ("M2", "M5")
            and max_new_tokens is not None
            and max_new_tokens < THINKING_MAX_NEW_TOKENS
        ):
            raise ValueError(
                f"{model} thinking requires --max-new-tokens of at least {THINKING_MAX_NEW_TOKENS}"
            )
        snapshot = model_snapshot(cache, model)
        if model == "M2":
            sampling = _M2_THINKING_SAMPLING
            sampling_source = _M2_THINKING_SAMPLING_SOURCE
        else:
            if not (snapshot / "generation_config.json").is_file():
                raise ValueError(
                    f"The pinned {model} snapshot has no generation_config.json for thinking"
                )
            configuration = _generation_config(snapshot)
            parameters = {
                key: configuration[key]
                for key in ("temperature", "top_p", "top_k")
                if key in configuration
            }
            if configuration.get("do_sample") is not True or len(parameters) != 3:
                raise ValueError(
                    f"The pinned {model} generation_config.json must declare sampling, "
                    "temperature, top_p and top_k"
                )
            sampling = SamplingSettings.model_validate(parameters)
    default_tokens, default_context = (
        (THINKING_MAX_NEW_TOKENS, THINKING_CONTEXT[model])
        if enable_thinking
        else (DEFAULT_MAX_NEW_TOKENS, 8192)
    )
    return GenerationSettings(
        max_new_tokens=max_new_tokens if max_new_tokens is not None else default_tokens,
        max_length=max_length if max_length is not None else default_context,
        do_sample=enable_thinking,
        enable_thinking=enable_thinking,
        sampling=sampling,
        sampling_source=sampling_source,
        seed=(0 if seed is None else seed) if enable_thinking else None,
        answer_format=answer_format,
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


def _thinking_end_token_id(
    tokenizer: Any, model: str, chat_template_kwargs: dict[str, Any]
) -> int:
    parser = None
    if model == "M5":
        from vllm.reasoning import (  # type: ignore[import-not-found]
            ReasoningParserManager,
        )

        parser = ReasoningParserManager.get_reasoning_parser(QWEN4_PARSER)(
            tokenizer, chat_template_kwargs=chat_template_kwargs
        )
        if parser.reasoning_end_str != THINK_END:
            raise ValueError(
                f"The qwen4 reasoning parser must declare a thinking delimiter of {THINK_END}"
            )
    token_id = tokenizer.convert_tokens_to_ids(THINK_END)
    if (
        type(token_id) is not int
        or token_id < 0
        or tokenizer.convert_ids_to_tokens(token_id) != THINK_END
    ):
        raise ValueError(
            f"The thinking tokenizer must define the {THINK_END} delimiter"
        )
    if model == "M2" and (
        tokenizer.encode("<think>", add_special_tokens=False) != [248068]
        or tokenizer.encode(f"{THINK_END}\n\n{TOOL_OPEN}", add_special_tokens=False)
        != [248069, 271, 248058]
    ):
        raise ValueError(
            "The M2 tokenizer differs from the pinned thinking and tool delimiters"
        )
    if parser is not None and (
        parser.reasoning_end_token_ids - parser.implicit_reasoning_end_token_ids
        != {token_id}
    ):
        raise ValueError(
            "The qwen4 explicit thinking end ID differs from the tokenizer"
        )
    return token_id


class TransformersBackend:
    def __init__(
        self,
        model: str,
        cache: Path,
        checkpoint: Path | None,
        settings: GenerationSettings,
        *,
        batch_size: int = 1,
    ):
        if settings.do_sample:
            raise ValueError("Thinking requires vLLM for candidate-specific seeds")
        if model in ("M3", "M5"):
            raise ValueError(
                f"{model} Transformers inference is unverified; use the vLLM backend"
            )
        snapshot = model_snapshot(cache, model)
        source = model_source(snapshot, checkpoint, model=model)
        from transformers import AutoModelForImageTextToText, GenerationConfig

        contact_tool = settings.answer_format == "tool_call"
        if contact_tool and model != "M1":
            raise ValueError("M2–M4 contact tool evaluations require vLLM")
        self.adapter = ModelAdapter.load(model, cache, contact_tool=contact_tool)
        self.contact_tool = (
            OneVisionContactTool(self.adapter.inputs.tokenizer)
            if contact_tool
            else None
        )
        self.settings = settings
        self.batch_size = batch_size
        self._processor_lock = Lock()
        self.model = AutoModelForImageTextToText.from_pretrained(
            source,
            trust_remote_code=EVALUATION_MODEL_SPECS[model].trust_remote_code,
            dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            local_files_only=True,
            use_safetensors=True,
        )
        self.model.eval()
        tokenizer = self.adapter.inputs.tokenizer
        self.stop_sources = _stop_sources(source, self.adapter)
        self.eos_ids = tuple(
            dict.fromkeys(token for ids in self.stop_sources.values() for token in ids)
        )
        self.pad_id = tokenizer.pad_token_id
        if self.pad_id is None:
            self.pad_id = self.eos_ids[0]
        self.config = GenerationConfig(
            do_sample=False,
            num_beams=1,
            max_new_tokens=settings.max_new_tokens,
            pad_token_id=self.pad_id,
            eos_token_id=list(self.eos_ids),
            use_cache=True,
        )

    @property
    def runtime(self) -> dict[str, Any]:
        runtime = {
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
        if self.contact_tool is not None:
            runtime.update(self.contact_tool.runtime)
            runtime["tool_template_revision"] = EVALUATION_MODEL_SPECS["M2"].revision
        return runtime

    def generate(self, prompts: Iterable[Prompt]) -> Iterator[CompletedPrompt]:
        remaining = iter(prompts)
        prompts_batch = list(islice(remaining, self.batch_size))
        with ThreadPoolExecutor(max_workers=1) as preparation:
            pending = (
                preparation.submit(self._prepare_batch, prompts_batch)
                if prompts_batch
                else None
            )
            while pending is not None:
                start = perf_counter()
                prepared = pending.result()
                waited = perf_counter() - start
                prompts_batch = list(islice(remaining, self.batch_size))
                pending = (
                    preparation.submit(self._prepare_batch, prompts_batch)
                    if prompts_batch
                    else None
                )
                result = self._generate_batch(prepared)
                size = len(prepared.prompts)
                for prompt, completion in zip(
                    prepared.prompts, result.completions, strict=True
                ):
                    yield CompletedPrompt(
                        prompt,
                        completion,
                        (waited + result.prepare_wait_seconds) / size,
                        result.inference_seconds / size,
                        size,
                        prepare_work_seconds=prepared.work_seconds / size,
                    )

    def _prepare_batch(self, prompts: list[Prompt]) -> PreparedBatch:
        start = perf_counter()
        budget = (
            min(self.settings.max_length, self.adapter.inputs.context_length)
            - self.settings.max_new_tokens
        )
        chats = []
        for prompt in prompts:
            videos = video_payloads(prompt.chat, prompt.media_root)
            with self._processor_lock:
                chats.append(
                    self.adapter.encode_payloads(
                        prompt.chat,
                        videos,
                        max_length=budget,
                        contact_tool=self.contact_tool is not None,
                    )
                )
        batch = collate_chats(chats, self.pad_id)
        return PreparedBatch(prompts, chats, batch, perf_counter() - start)

    def _generate_batch(self, prepared: PreparedBatch) -> BatchResult:
        start = perf_counter()
        batch = prepared.tensors
        constraint = (
            {"logits_processor": [self.contact_tool.logits_processor()]}
            if self.contact_tool is not None
            else {}
        )
        with torch.inference_mode():
            result = self.model.generate(
                **{key: value.to("cuda:0") for key, value in batch.items()},
                generation_config=self.config,
                **constraint,
            )
            ids = result[:, batch["input_ids"].size(1) :].tolist()
        # Finished rows are padded to the longest continuation in the batch.
        ends = [_stop_index(tokens, self.eos_ids) for tokens in ids]
        continuations = [tokens[:end] for tokens, end in zip(ids, ends, strict=True)]
        generated = perf_counter()
        # Input encoding and output decoding share the model processor.
        with self._processor_lock:
            decoding = perf_counter()
            texts = self.adapter.inputs.processor.batch_decode(
                continuations,
                skip_special_tokens=self.contact_tool is None,
                clean_up_tokenization_spaces=False,
            )
        completions = []
        for chat, tokens, end, answer in zip(
            prepared.chats, ids, ends, texts, strict=True
        ):
            stopped = end < len(tokens)
            completions.append(
                Completion(
                    answer,
                    chat.length,
                    chat.tokens.image + chat.tokens.video,
                    end + int(stopped),
                    "stop" if stopped else "length",
                    stop_token_id=tokens[end] if stopped else None,
                )
            )
        return BatchResult(
            completions,
            decoding - generated,
            (generated - start) + (perf_counter() - decoding),
        )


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


@dataclass(frozen=True)
class PreparedPrompt:
    prompt: Prompt
    engine_input: Any
    work_seconds: float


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
        max_num_batched_tokens: int | None = None,
        mtp_tokens: int | None = None,
    ):
        if model not in VLLM_MODELS:
            raise ValueError(f"The pinned vLLM video backend does not support {model}")
        snapshot = model_snapshot(cache, model)
        source = model_source(snapshot, checkpoint, model=model)
        from vllm import LLM, SamplingParams  # type: ignore[import-not-found]
        from vllm.multimodal.video import (  # type: ignore[import-not-found]
            VIDEO_LOADER_REGISTRY,
        )
        from vllm.sampling_params import (  # type: ignore[import-not-found]
            RequestOutputKind,
        )

        self.model_id = model
        self.native_qwen4 = model == "M5"
        if self.native_qwen4:
            from vllm.renderers import qwen4  # type: ignore[import-not-found]

        self.adapter = ModelAdapter.load(model, cache)
        self.settings = settings
        options = contact_template_options(
            enable_thinking=settings.enable_thinking, model=model
        )
        tools = options.pop("tools")
        self.tools: list[dict[str, Any]] | None = (
            tools if settings.answer_format == "tool_call" else None
        )
        self.chat_template_kwargs = options
        self.contact_tool = (
            VllmContactTool(
                self.adapter.inputs.tokenizer,
                model,
                enable_thinking=settings.enable_thinking,
            )
            if self.tools is not None
            else None
        )
        structured_config = (
            structured_output_config(settings.enable_thinking, model=model)
            if self.contact_tool is not None
            else None
        )
        self.tool_chat_template = (
            self.adapter.inputs.processor.chat_template
            if self.contact_tool is not None and not self.native_qwen4
            else None
        )
        if (
            self.contact_tool is not None
            and not self.native_qwen4
            and not isinstance(self.tool_chat_template, str)
        ):
            raise ValueError("The model has no pinned tool chat template")
        self.concurrency = concurrency
        self.available_cpus = len(os.sched_getaffinity(0))
        self.decode_workers = min(concurrency, max(1, self.available_cpus - 2))
        VIDEO_LOADER_REGISTRY.register(VIDEO_LOADER)(PresampledVideoLoader)
        speculative_config = (
            {"method": "mtp", "num_speculative_tokens": mtp_tokens}
            if mtp_tokens is not None
            else None
        )
        self.mtp_tokens = mtp_tokens
        model_options = {}
        if self.native_qwen4:
            model_options = {
                "tokenizer_mode": "qwen4",
                "engram_config": {"cpu_offload": True},
                "kv_cache_dtype": "bfloat16",
            }
        self.model = LLM(
            model=str(source),
            tokenizer=str(snapshot),
            trust_remote_code=EVALUATION_MODEL_SPECS[model].trust_remote_code,
            dtype="bfloat16",
            max_model_len=settings.max_length,
            max_num_seqs=concurrency,
            max_num_batched_tokens=max_num_batched_tokens,
            limit_mm_per_prompt={"image": 0, "video": views},
            enable_prefix_caching=True,
            enable_chunked_prefill=True,
            speculative_config=speculative_config,
            structured_outputs_config=structured_config,
            # The renderer thread and the engine step can run concurrently.
            # The multimodal user-space cache is mutable on both paths.
            mm_processor_cache_gb=0,
            media_io_kwargs={
                "video": {"video_backend": VIDEO_LOADER, "num_frames": -1}
            },
            **model_options,
        )
        if self.native_qwen4 and not isinstance(
            self.model.renderer, qwen4.Qwen4Renderer
        ):
            raise RuntimeError("M5 requires the native Qwen4 chat renderer")
        self.tokenizer = self.model.get_tokenizer()
        self.thinking_end_id = (
            _thinking_end_token_id(self.tokenizer, model, self.chat_template_kwargs)
            if settings.enable_thinking
            else None
        )
        sampling = self.model.model_config.get_diff_sampling_param()
        if settings.sampling is None:
            sampling["temperature"] = 0.0
        else:
            sampling.update(settings.sampling.model_dump(), seed=settings.seed)
        sampling["max_tokens"] = settings.max_new_tokens
        if self.native_qwen4:
            sampling["spaces_between_special_tokens"] = False
        if self.contact_tool is not None:
            sampling.update(
                structured_outputs=self.contact_tool.params, skip_special_tokens=False
            )
        self.config = SamplingParams.from_optional(**sampling)
        if settings.enable_thinking:
            self.model._adjust_params_for_parsing([self.config])
        self.config.output_kind = RequestOutputKind.FINAL_ONLY
        self.sampling_params = self._effective_sampling_params()
        self.eos_ids = sorted(self.sampling_params["_all_stop_token_ids"])
        if not self.eos_ids:
            raise ValueError("The vLLM model must declare a stop token")
        if self.native_qwen4:
            expected = sorted(_generation_config(snapshot)["eos_token_id"])
            if self.eos_ids != expected:
                raise ValueError(
                    f"M5 effective stop IDs {self.eos_ids} differ from {expected}"
                )

    def _effective_sampling_params(self) -> dict[str, Any]:
        from msgspec import structs, to_builtins  # type: ignore[import-not-found]

        # Record the values resolved by vLLM's input processor on a copy.
        # The engine receives the original parameters and applies its defaults.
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

    @cached_property
    def kv_cache_budget(self) -> dict[str, int] | None:
        if not (
            self.native_qwen4
            or (self.model_id == "M2" and self.settings.enable_thinking)
        ):
            return None
        engine_config = self.model.llm_engine.vllm_config
        # vLLM reports the capacity across the initialized KV cache groups.
        capacity = getattr(engine_config.cache_config, "kv_cache_size_tokens", None)
        if type(capacity) is not int or capacity < 0:
            raise RuntimeError(
                "vLLM did not report the allocated GPU KV token capacity"
            )
        return {
            "capacity_tokens": capacity,
            "required_tokens": self.concurrency * self.settings.max_length,
        }

    @property
    def runtime(self) -> dict[str, Any]:
        engine_config = self.model.llm_engine.vllm_config
        scheduler = engine_config.scheduler_config
        runtime = {
            "torch": version("torch"),
            "transformers": version("transformers"),
            "vllm": version("vllm"),
            "eos_token_ids": self.eos_ids,
            "thinking_end_token_id": self.thinking_end_id,
            "eos_tokens": self.tokenizer.convert_ids_to_tokens(self.eos_ids),
            "sampling_params": self.sampling_params,
            "chat_template_kwargs": self.chat_template_kwargs,
            "video_loader": VIDEO_LOADER,
            "do_sample_frames": False,
            "dtype": "bfloat16",
            "max_num_seqs": scheduler.max_num_seqs,
            "max_num_batched_tokens": scheduler.max_num_batched_tokens,
            "prefix_caching": engine_config.cache_config.enable_prefix_caching,
            "chunked_prefill": scheduler.enable_chunked_prefill,
            "cuda_graph_mode": str(engine_config.compilation_config.cudagraph_mode),
            "visible_cpus": self.available_cpus,
            "frame_decode_workers": self.decode_workers,
            "mtp_tokens": self.mtp_tokens,
            "request_seed": (
                "first 63 bits of SHA-256 of UTF-8 base seed, NUL, candidate_id"
                if self.settings.seed is not None
                else None
            ),
        }
        if self.kv_cache_budget is not None:
            runtime["kv_cache_budget"] = self.kv_cache_budget
        if self.native_qwen4:
            runtime.update(
                tokenizer_mode=self.model.model_config.tokenizer_mode,
                tokenizer=type(self.adapter.inputs.tokenizer).__name__,
                trust_remote_code=self.model.model_config.trust_remote_code,
                kv_cache_dtype=engine_config.cache_config.cache_dtype,
                engram_cpu_offload=engine_config.engram_config.cpu_offload,
                cuda=torch.version.cuda,
            )
        if self.contact_tool is not None:
            config = engine_config.structured_outputs_config
            runtime.update(self.contact_tool.runtime)
            runtime["structured_outputs_config"] = {
                "backend": config.backend,
                "enable_in_reasoning": config.enable_in_reasoning,
                "reasoning_parser": config.reasoning_parser,
                "reasoning_end_token_id": self.thinking_end_id,
                "reasoning_parser_plugin": (
                    Path(config.reasoning_parser_plugin).name
                    if config.reasoning_parser_plugin
                    else None
                ),
            }
        return runtime

    @staticmethod
    def _decode_video(prompt: Prompt) -> tuple[list[dict[str, Any]], float]:
        started = perf_counter()
        messages = _video_chat(
            prompt.chat, video_payloads(prompt.chat, prompt.media_root)
        )
        return messages, perf_counter() - started

    def _render_chat(
        self, prompt: Prompt, decoded: Future[tuple[list[dict[str, Any]], float]]
    ) -> PreparedPrompt:
        messages, decode_seconds = decoded.result()
        started = perf_counter()
        # Use the same template, tokenizer and multimodal processor as LLM.chat.
        engine_input = self.model._preprocess_chat_one(
            messages,
            chat_template=self.tool_chat_template,
            chat_template_kwargs=self.chat_template_kwargs,
            tools=self.tools,
        )
        if self.settings.enable_thinking:
            prompt_ids = engine_input.get("prompt_token_ids")
            if prompt_ids is None:
                raise ValueError("Cannot validate the expanded vLLM thinking prompt")
            required = len(prompt_ids) + self.settings.max_new_tokens
            if required > self.settings.max_length:
                raise ValueError(
                    f"Candidate {prompt.candidate_id} requires {required} context tokens "
                    f"({len(prompt_ids)} prompt + {self.settings.max_new_tokens} generation), "
                    f"exceeding --max-length {self.settings.max_length}"
                )
        return PreparedPrompt(
            prompt, engine_input, decode_seconds + perf_counter() - started
        )

    def _completion(self, request: Any) -> Completion:
        inputs = self.adapter.inputs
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
        text = output.text
        if self.native_qwen4:
            text = self.tokenizer.decode(list(tokens[:end]))
        elif self.thinking_end_id is not None or self.contact_tool is not None:
            text = self.tokenizer.decode(
                tokens[:end],
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
        completion = Completion(
            text,
            len(ids),
            visual,
            len(tokens),
            finish_reason,
            stop_token_id=stop_token_id,
        )
        completion = _finish_completion(
            completion,
            self.tokenizer,
            tokens[:end],
            self.thinking_end_id,
            native_chat_tokens=self.native_qwen4,
        )
        if self.contact_tool is not None:
            answer = completion.final_answer if self.settings.enable_thinking else text
            if answer is not None and not self.contact_tool.agrees_with_protocol(
                answer
            ):
                completion = replace(completion, tool_parser_mismatch=True)
        return completion

    def generate(self, prompts: Iterable[Prompt]) -> Iterator[CompletedPrompt]:
        if (budget := self.kv_cache_budget) is not None:
            capacity, required = budget["capacity_tokens"], budget["required_tokens"]
            if capacity < required:
                raise ValueError(
                    f"vLLM GPU KV cache has {capacity} tokens, requires {required} "
                    f"for --batch-size {self.concurrency} and "
                    f"--max-length {self.settings.max_length}"
                )
        engine = self.model.llm_engine
        remaining = iter(prompts)
        prepared: deque[Future[PreparedPrompt]] = deque()
        active: dict[str, tuple[PreparedPrompt, float, float, int | None]] = {}
        engine_clock = 0.0
        with (
            ThreadPoolExecutor(max_workers=self.decode_workers) as decode,
            ThreadPoolExecutor(max_workers=1) as render,
        ):

            def prefetch(prompt: Prompt) -> None:
                frames = decode.submit(self._decode_video, prompt)
                prepared.append(render.submit(self._render_chat, prompt, frames))

            for prompt in islice(remaining, self.concurrency):
                prefetch(prompt)
            while prepared or active:
                while (
                    prepared
                    and len(active) < self.concurrency
                    and (prepared[0].done() or not active)
                ):
                    wait_started = perf_counter()
                    item = prepared.popleft().result()
                    waited = perf_counter() - wait_started
                    if (next_prompt := next(remaining, None)) is not None:
                        prefetch(next_prompt)
                    params = self.config.clone()
                    seed = self.settings.seed
                    if seed is not None:
                        seed = candidate_seed(seed, item.prompt.candidate_id)
                        params.seed = seed
                    request_id = item.prompt.candidate_id
                    engine.add_request(request_id, item.engine_input, params)
                    active[request_id] = (item, engine_clock, waited, seed)
                started = perf_counter()
                outputs = engine.step()
                engine_clock += (perf_counter() - started) / len(active)
                for output in outputs:
                    if output.finished:
                        item, entered, waited, seed = active.pop(output.request_id)
                        yield CompletedPrompt(
                            item.prompt,
                            self._completion(output),
                            waited,
                            engine_clock - entered,
                            self.concurrency,
                            item.work_seconds,
                            seed,
                        )
