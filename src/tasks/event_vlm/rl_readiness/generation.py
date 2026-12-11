"""Run fixed val generation with the rollout policy's vLLM inputs."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from time import monotonic
from typing import Any

from src.tasks.event_vlm.evaluation.model_files import (
    model_file_digests,
    model_identity_sha256,
    model_snapshot,
    model_source,
)
from src.tasks.event_vlm.evaluation.runner import GpuMemory
from src.tasks.event_vlm.evaluation.vllm_video import (
    VIDEO_LOADER,
    PresampledVideoLoader,
)
from src.tasks.event_vlm.rl.rollout_generation import (
    ROLLOUT_CHAT_KWARGS,
    rollout_completion,
    rollout_llm_kwargs,
    rollout_messages,
    rollout_template_options,
    uses_contact_tool,
)
from src.tasks.event_vlm.sft.adapters import ModelAdapter
from src.tasks.event_vlm.vlm_inputs import EVALUATION_MODEL_SPECS

from .generation_run import save_generation_run
from .manifest import Question, Subset, ValInputs, json_digest, load_val_inputs
from .profile import (
    A1_CAMERA_SEED,
    A1_MAX_CAMERAS,
    A1_MIN_CAMERAS,
    DEFAULT_SEED,
    ENABLE_THINKING,
    MAX_LENGTH,
    MAX_NUM_BATCHED_TOKENS,
    MAX_NUM_SEQS,
    MODEL,
    SAMPLING,
)
from .records import (
    DEFAULT_N_SAMPLES,
    GENERATION_PROFILE_V1,
    GROUP_SIZE,
    CompletionRecord,
    RunRequest,
    token_ids_sha256,
)


def _cache_budget(llm: Any) -> dict[str, Any]:
    # vLLM's engine startup handshake publishes the profiled cache capacity.
    cache = llm.llm_engine.vllm_config.cache_config
    blocks = cache.num_gpu_blocks
    tokens = cache.kv_cache_size_tokens
    if (
        not isinstance(blocks, int)
        or blocks < 1
        or not isinstance(tokens, int)
        or tokens < 1
    ):
        raise ValueError("vLLM did not report a positive GPU KV cache capacity")
    return {
        "num_gpu_blocks": blocks,
        "kv_cache_size_tokens": tokens,
        "block_size": cache.block_size,
        "gpu_memory_utilization": cache.resolved_gpu_memory_utilization,
    }


def _records(
    question: Question, request_output: Any, *, n: int
) -> list[CompletionRecord]:
    if not request_output.finished or not request_output.prompt_token_ids:
        raise ValueError(
            f"Missing final output or prompt tokens for {question.question_id}"
        )
    outputs = sorted(request_output.outputs, key=lambda output: output.index)
    if [output.index for output in outputs] != list(range(n)):
        raise ValueError(
            f"Missing or duplicate vLLM sample indices for {question.question_id}"
        )
    ids = [int(token) for token in request_output.prompt_token_ids]
    prompt_sha = token_ids_sha256(ids)
    return [
        CompletionRecord.model_validate(
            {
                "question_id": question.question_id,
                "task": question.task,
                "split": "val",
                "sample_index": index,
                "group_index": index // GROUP_SIZE,
                "prompt_token_ids_sha256": prompt_sha,
                "prompt_token_count": len(ids),
                **rollout_completion(output),
            }
        )
        for index, output in enumerate(outputs)
    ]


@dataclass
class VllmBackend:
    inputs: ValInputs
    llm: Any
    sampling_params: Any
    contact_template: str
    memory: GpuMemory
    started_at: float
    init_seconds: float
    kv_cache: dict[str, Any]
    generation_seconds: float = 0.0

    def generate(
        self, question: Question, *, n: int, seed: int
    ) -> list[CompletionRecord]:
        content, videos = self.inputs.prompt(question)
        messages = rollout_messages(content, videos)
        options = rollout_template_options(
            model=MODEL,
            enable_thinking=ENABLE_THINKING,
            use_tool=uses_contact_tool(content),
            contact_template=self.contact_template,
        )
        params = self.sampling_params(**SAMPLING.kwargs(n=n, seed=seed))
        started = monotonic()
        (output,) = self.llm.chat(
            [messages],
            sampling_params=params,
            **ROLLOUT_CHAT_KWARGS,
            **options,
        )
        self.generation_seconds += monotonic() - started
        return _records(question, output, n=n)

    def measurements(self) -> dict[str, Any]:
        peak, unavailable = self.memory.observed_peak()
        return {
            "init_seconds": round(self.init_seconds, 3),
            "generation_seconds": round(self.generation_seconds, 3),
            "elapsed_seconds": round(monotonic() - self.started_at, 3),
            "peak_vram_mib": peak,
            "peak_vram_unavailable": unavailable,
            "kv_cache": self.kv_cache,
        }


@contextmanager
def _open_backend(
    inputs: ValInputs, llm_kwargs: dict[str, Any], contact_template: str
) -> Iterator[VllmBackend]:
    from vllm import LLM, SamplingParams  # type: ignore[import-not-found]
    from vllm.multimodal.video import (  # type: ignore[import-not-found]
        VIDEO_LOADER_REGISTRY,
    )

    VIDEO_LOADER_REGISTRY.register(VIDEO_LOADER)(PresampledVideoLoader)
    started = monotonic()
    with GpuMemory() as memory:
        llm = LLM(**llm_kwargs)
        yield VllmBackend(
            inputs,
            llm,
            SamplingParams,
            contact_template,
            memory,
            started,
            monotonic() - started,
            _cache_budget(llm),
        )


def generate(
    *,
    dataset: Path,
    inputs_root: Path,
    db_qa_jsonl: Path,
    db_qa_bundle: Path,
    cache: Path,
    output: Path,
    subset: Subset,
    split: str = "val",
    seed: int = DEFAULT_SEED,
    checkpoint: Path | None = None,
    expected_model_files_sha256: str | None = None,
) -> dict[str, Any]:
    if type(seed) is not int or seed < 0:
        raise ValueError("The base seed must be a non-negative integer")
    if subset == "smoke" and checkpoint is not None:
        raise ValueError("The v1 smoke uses the untrained M2 snapshot")
    inputs = load_val_inputs(
        dataset=dataset,
        inputs_root=inputs_root,
        db_qa_jsonl=db_qa_jsonl,
        db_qa_bundle=db_qa_bundle,
        subset=subset,
        split=split,
    )
    n = GROUP_SIZE if subset == "smoke" else DEFAULT_N_SAMPLES
    snapshot = model_snapshot(cache, MODEL)
    source = model_source(
        snapshot,
        checkpoint,
        model=MODEL,
        expected_model_files_sha256=expected_model_files_sha256,
    )
    model_sha = model_identity_sha256(
        model_file_digests(
            snapshot, hub_blobs=(snapshot.parents[1] / "blobs").resolve()
        ),
        model_file_digests(source) if checkpoint is not None else None,
    )

    processor = ModelAdapter.load(MODEL, cache, contact_tool=True).inputs.processor
    template = processor.chat_template
    if not isinstance(template, str) or not template:
        raise ValueError("Missing the pinned M2 contact tool chat template")
    tool_options = rollout_template_options(
        model=MODEL,
        enable_thinking=ENABLE_THINKING,
        use_tool=True,
        contact_template=template,
    )
    llm_kwargs = rollout_llm_kwargs(
        MODEL,
        source,
        snapshot,
        max_length=MAX_LENGTH,
        max_num_seqs=MAX_NUM_SEQS,
        max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS,
    )
    sampling = SAMPLING.kwargs(n=n, seed=seed)
    del sampling["seed"]
    request = {
        "schema_version": "event_vlm.rl_readiness.run_request.v1",
        "generation_profile_version": GENERATION_PROFILE_V1,
        "split": split,
        "subset": subset,
        "manifest_sha256": inputs.manifest_sha256,
        "question_ids_sha256": inputs.question_ids_sha256,
        "question_count": len(inputs.questions),
        "model": MODEL,
        "model_revision": EVALUATION_MODEL_SPECS[MODEL].revision,
        "model_files_sha256": model_sha,
        "seed": seed,
        "samples_per_question": n,
        "group_size": GROUP_SIZE,
        "sampling": sampling,
        "enable_thinking": ENABLE_THINKING,
        "contact_template_sha256": hashlib.sha256(template.encode("utf-8")).hexdigest(),
        "contact_tools_sha256": json_digest(tool_options["tools"]),
        "plain_template": "pinned_snapshot",
        "chat_kwargs": ROLLOUT_CHAT_KWARGS,
        "a1_camera_sampling": {
            "seed": A1_CAMERA_SEED,
            "min_cameras": A1_MIN_CAMERAS,
            "max_cameras": A1_MAX_CAMERAS,
        },
        "vllm_version": version("vllm"),
        "transformers_version": version("transformers"),
        "torch_version": version("torch"),
        "engine": {
            key: value
            for key, value in llm_kwargs.items()
            if key not in {"model", "tokenizer"}
        },
    }
    stats: dict[str, Any] = save_generation_run(
        output=output,
        questions=inputs.questions,
        request=RunRequest.model_validate(request),
        backend=lambda: _open_backend(inputs, llm_kwargs, template),
    )
    return stats
