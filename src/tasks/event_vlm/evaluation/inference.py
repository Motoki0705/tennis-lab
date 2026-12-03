"""Generate greedy A1 answers through the pinned multimodal backends."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol

import torch
from torch import Tensor
from torch.nn.functional import pad

from src.tasks.event_vlm.sft.adapters import EncodedChat, ModelAdapter, video_payloads
from src.tasks.event_vlm.sft.chat import Chat
from src.tasks.event_vlm.vlm_inputs import MODEL_SPECS

from .scoring import GenerationSettings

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


def _decode(
    tokenizer: Any,
    ids: Sequence[int],
    eos_ids: tuple[int, ...],
    prompt_tokens: int,
    visual_tokens: int,
) -> Completion:
    # HF pads finished requests up to the longest completion in the batch.
    # The first stop token counts toward generation, but is a protocol delimiter.
    end = next((i for i, token in enumerate(ids) if token in eos_ids), len(ids))
    text = tokenizer.decode(
        ids[:end], skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    return Completion(text, prompt_tokens, visual_tokens, min(end + 1, len(ids)))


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


def _stop_ids(value: int | Sequence[int] | None, tokenizer: Any) -> tuple[int, ...]:
    if value is None:
        value = tokenizer.eos_token_id
    if isinstance(value, int):
        return (value,)
    if value:
        return tuple(value)
    raise ValueError("The model must define an end-of-turn token")


class TransformersBackend:
    def __init__(
        self,
        model: str,
        cache: Path,
        checkpoint: Path | None,
        settings: GenerationSettings,
    ):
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
        self.eos_ids = _stop_ids(self.model.generation_config.eos_token_id, tokenizer)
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
        return {
            "torch": version("torch"),
            "transformers": version("transformers"),
            "eos_token_ids": self.eos_ids,
            "dtype": "bfloat16",
        }

    def generate(self, prompts: Sequence[Prompt]) -> BatchResult:
        start = perf_counter()
        budget = (
            min(self.settings.max_length, self.adapter.inputs.context_length)
            - self.settings.max_new_tokens
        )
        chats = [
            self.adapter.encode(p.chat, p.media_root, max_length=budget)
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
        completions = [
            _decode(
                self.adapter.inputs.tokenizer,
                tokens,
                self.eos_ids,
                chat.length,
                chat.tokens.image + chat.tokens.video,
            )
            for tokens, chat in zip(ids, chats, strict=True)
        ]
        return BatchResult(completions, prepared - start, perf_counter() - prepared)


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

        self.adapter = ModelAdapter.load(model, cache)
        snapshot = _snapshot(cache, model)
        source = _model_path(snapshot, checkpoint)
        if checkpoint is not None and source == snapshot:
            raise ValueError(
                "PEFT adapters require the Transformers backend or a merged checkpoint"
            )
        generation = source / "generation_config.json"
        eos = (
            json.loads(generation.read_text(encoding="utf-8")).get("eos_token_id")
            if generation.is_file()
            else None
        )
        self.eos_ids = _stop_ids(eos, self.adapter.inputs.tokenizer)
        self.model = LLM(
            model=str(source),
            tokenizer=str(snapshot),
            trust_remote_code=MODEL_SPECS[model].trust_remote_code,
            dtype="bfloat16",
            max_model_len=settings.max_length,
            max_num_seqs=concurrency,
            limit_mm_per_prompt={"image": 0, "video": views},
            generation_config="vllm",
            enable_prefix_caching=False,
        )
        self.config = SamplingParams(
            temperature=0.0,
            max_tokens=settings.max_new_tokens,
            stop_token_ids=list(self.eos_ids),
            skip_special_tokens=False,
        )

    @property
    def runtime(self) -> dict[str, Any]:
        return {
            "torch": version("torch"),
            "transformers": version("transformers"),
            "vllm": version("vllm"),
            "eos_token_ids": self.eos_ids,
            "dtype": "bfloat16",
        }

    def generate(self, prompts: Sequence[Prompt]) -> BatchResult:
        inputs = self.adapter.inputs
        start = perf_counter()
        requests = []
        for p in prompts:
            videos = [
                (
                    video.frames,
                    {
                        "fps": video.fps,
                        "total_num_frames": video.indices[-1] + 1,
                        "frames_indices": list(video.indices),
                        "duration": (video.indices[-1] + 1) / video.fps,
                        "video_backend": "pyav",
                        "do_sample_frames": False,
                    },
                )
                for video in video_payloads(p.chat, p.media_root)
            ]
            requests.append(
                {
                    "prompt": inputs.render_generation_prompt(p.chat.messages()),
                    "multi_modal_data": {"video": videos},
                }
            )
        prepared = perf_counter()
        generated = self.model.generate(requests, self.config, use_tqdm=False)
        completions = []
        for request in generated:
            ids = request.prompt_token_ids
            if ids is None:
                raise ValueError("vLLM did not return the expanded prompt token IDs")
            visual = ids.count(inputs.video_token_id) + ids.count(inputs.image_token_id)
            if not visual:
                raise ValueError("vLLM returned a prompt without any visual tokens")
            completions.append(
                _decode(
                    inputs.tokenizer,
                    request.outputs[0].token_ids,
                    self.eos_ids,
                    len(ids),
                    visual,
                )
            )
        return BatchResult(completions, prepared - start, perf_counter() - prepared)
