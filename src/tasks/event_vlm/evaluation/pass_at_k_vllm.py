"""Generate A1 validation samples with the #4018 thinking evaluation path."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.tasks.ball_refiner_3d.post_training.dataset import sha256_file
from src.tasks.event_vlm.contact_tool import contact_template_options
from src.tasks.event_vlm.rl.rollout_generation import rollout_llm_kwargs
from src.tasks.event_vlm.sft.adapters import ModelAdapter, video_payloads
from src.tasks.event_vlm.sft.chat import Example
from src.tasks.event_vlm.sft.release import Release
from src.tasks.event_vlm.vlm_inputs import EVALUATION_MODEL_SPECS
from src.utils.io import write_json_atomic, write_jsonl

from .model_files import model_snapshot, resolve_model_identity
from .pass_at_k import score_pass_at_k_rows
from .runner import EvaluationInputs, prepare_eval_prompt, validation_rows
from .sampled_generation import ValSampling, sampled_diagnostics, unpack_samples
from .vllm_video import VIDEO_LOADER, PresampledVideoLoader, user_video_messages


def a1_val_messages(
    release: Release, row: Example, inputs: EvaluationInputs
) -> list[dict[str, Any]]:
    prompt = prepare_eval_prompt(release, row, inputs, "tool_call")
    videos = video_payloads(prompt.chat, prompt.media_root)
    messages: list[dict[str, Any]] = user_video_messages(prompt.chat.question, videos)
    return messages


def evaluate_pass_at_k_vllm(
    *,
    dataset: Path,
    inputs_root: Path,
    dataset_sha256: str,
    cache: Path,
    checkpoint: Path | None,
    expected_model_files_sha256: str | None,
    output_dir: Path,
    sampling: ValSampling,
    batch_size: int,
    max_length: int,
    max_new_tokens: int,
    max_num_batched_tokens: int,
) -> dict[str, Any]:
    if (
        min(batch_size, max_new_tokens, max_num_batched_tokens) < 1
        or max_length <= max_new_tokens
    ):
        raise ValueError(
            "Require positive batch limits and context for prompt and generation"
        )
    model = "M2"
    release = Release.load(dataset, inputs_root, dataset_sha256)
    rows = validation_rows(release, "val", limit=None)
    inputs = EvaluationInputs()
    snapshot = model_snapshot(cache, model)
    source, model_digest = resolve_model_identity(
        snapshot,
        checkpoint,
        model=model,
        expected_model_files_sha256=expected_model_files_sha256,
    )
    output_dir.mkdir(parents=True, exist_ok=False)

    from vllm import LLM, SamplingParams  # type: ignore[import-not-found]
    from vllm.multimodal.video import (  # type: ignore[import-not-found]
        VIDEO_LOADER_REGISTRY,
    )

    adapter = ModelAdapter.load(model, cache, contact_tool=True)
    options = contact_template_options(enable_thinking=True, model=model)
    tools = options.pop("tools")
    engine = rollout_llm_kwargs(
        model,
        source,
        snapshot,
        max_length=max_length,
        max_num_seqs=max(batch_size * sampling.n, 256),
        max_num_batched_tokens=max_num_batched_tokens,
    )
    VIDEO_LOADER_REGISTRY.register(VIDEO_LOADER)(PresampledVideoLoader)
    llm = LLM(**engine)
    parameters = SamplingParams(
        **sampling.kwargs(max_tokens=max_new_tokens, skip_special_tokens=False)
    )

    sample_rows: list[dict[str, Any]] = []
    diagnostics = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        messages = [a1_val_messages(release, row, inputs) for row in chunk]
        outputs = llm.chat(
            messages,
            sampling_params=parameters,
            tools=tools,
            chat_template=adapter.inputs.processor.chat_template,
            chat_template_kwargs=options,
            use_tqdm=False,
        )
        for row, output in zip(chunk, outputs, strict=True):
            candidate_id = row.candidate.candidate_id
            prompt_tokens, samples = unpack_samples(
                output, n=sampling.n, question_id=candidate_id
            )
            diagnostics.append((prompt_tokens, samples))
            sample_rows.append(
                {
                    "candidate_id": candidate_id,
                    "source": row.candidate.source,
                    "gt_status": row.label.status,
                    "gt_kind": row.label.kind,
                    "gt_subtype": row.label.subtype,
                    "prompt_tokens": prompt_tokens,
                    "samples": [sample["text"] for sample in samples],
                    "generated_tokens": [
                        sample["generated_tokens"] for sample in samples
                    ],
                    "finish_reasons": [sample["finish_reason"] for sample in samples],
                }
            )
        print(f"A1 val: {len(sample_rows)}/{len(rows)} questions", flush=True)

    ks = tuple(k for k in (1, 2, 4, 8, 16) if k <= sampling.n)
    summary: dict[str, Any] = score_pass_at_k_rows(
        sample_rows, ks=ks, enable_thinking=True
    )
    raw_path = write_jsonl(output_dir / "samples.jsonl", sample_rows)
    summary.update(
        model=model,
        base_revision=EVALUATION_MODEL_SPECS[model].revision,
        model_files_sha256=model_digest,
        checkpoint=checkpoint.name if checkpoint is not None else "base",
        dataset_sha256=dataset_sha256,
        split="val",
        enable_thinking=True,
        inputs=inputs.model_dump(mode="json"),
        sampling=sampling.record(max_tokens=max_new_tokens),
        batch_size=batch_size,
        engine={k: v for k, v in engine.items() if k not in {"model", "tokenizer"}},
        samples_sha256=sha256_file(raw_path),
        generation_diagnostics=sampled_diagnostics(
            diagnostics, max_length=max_length, max_new_tokens=max_new_tokens
        ),
    )
    write_json_atomic(output_dir / "summary.json", summary)
    return summary
