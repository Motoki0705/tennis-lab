"""Render and measure pinned val prompts without starting a model engine."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, TypedDict

from src.tasks.event_vlm.evaluation.model_files import (
    model_snapshot,
    resolve_model_identity,
)
from src.tasks.event_vlm.evaluation.pass_at_k_vllm import a1_val_messages
from src.tasks.event_vlm.evaluation.runner import EvaluationInputs
from src.tasks.event_vlm.evaluation.vllm_video import (
    VIDEO_LOADER,
    PresampledVideoLoader,
)
from src.tasks.event_vlm.rl.rollout_generation import (
    rollout_llm_kwargs,
    rollout_messages,
    rollout_template_options,
    uses_contact_tool,
)
from src.tasks.event_vlm.sft.adapters import ModelAdapter
from src.tasks.event_vlm.sft.chat import Example
from src.tasks.event_vlm.vlm_inputs import EVALUATION_MODEL_SPECS
from src.utils.io import write_json_atomic

from .manifest import Subset, ValInputs, load_val_inputs
from .profile import (
    ENABLE_THINKING,
    MAX_NUM_BATCHED_TOKENS,
    MAX_NUM_SEQS,
    MODEL,
    get_generation_profile,
)
from .records import GENERATION_PROFILE_V2, Task, token_ids_sha256

Scope = Literal["val"] | Subset


class PromptBudgetRow(TypedDict):
    scope: Scope
    task: Task
    question_id: str
    prompt_tokens: int
    prompt_token_ids_sha256: str


def summarize_prompt_budget(
    rows: Sequence[PromptBudgetRow], *, max_length: int, max_new_tokens: int
) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    maxima: dict[str, int] = {}
    over_budget = []
    for row in rows:
        key = f"{row['scope']}/{row['task']}"
        counts[key] += 1
        tokens = row["prompt_tokens"]
        maxima[key] = max(maxima.get(key, 0), tokens)
        if tokens + max_new_tokens > max_length:
            over_budget.append(row)
    return {
        "max_length": max_length,
        "max_new_tokens": max_new_tokens,
        "question_counts": dict(counts),
        "max_prompt_tokens": maxima,
        "over_budget": over_budget,
    }


def _cpu_renderer(
    engine: dict[str, Any],
) -> Callable[[list[dict[str, Any]], dict[str, Any]], Sequence[int]]:
    from vllm.config import DeviceConfig, VllmConfig  # type: ignore[import-not-found]
    from vllm.engine.arg_utils import EngineArgs  # type: ignore[import-not-found]
    from vllm.entrypoints.common.offline import (  # type: ignore[import-not-found]
        OfflineInferenceMixin,
    )
    from vllm.multimodal.video import (  # type: ignore[import-not-found]
        VIDEO_LOADER_REGISTRY,
    )
    from vllm.renderers.registry import (  # type: ignore[import-not-found]
        renderer_from_config,
    )

    VIDEO_LOADER_REGISTRY.register(VIDEO_LOADER)(PresampledVideoLoader)
    model_config = EngineArgs(**engine).create_model_config()
    renderer = renderer_from_config(
        VllmConfig(model_config=model_config, device_config=DeviceConfig(device="cpu"))
    )
    # LLM.chat delegates to this preprocessor. It needs only the renderer and
    # configuration here, so there is no LLM engine or model load.
    frontend = SimpleNamespace(
        renderer=renderer, chat_template=None, model_config=model_config
    )

    def render(
        messages: list[dict[str, Any]], options: dict[str, Any]
    ) -> Sequence[int]:
        (prompt,) = OfflineInferenceMixin._preprocess_chat(
            frontend, [messages], **options
        )
        ids: Sequence[int] = prompt.get("prompt_token_ids", ())
        return ids

    return render


def check_prompt_budget(
    *,
    dataset: Path,
    inputs_root: Path,
    db_qa_jsonl: Path,
    db_qa_bundle: Path,
    cache: Path,
    checkpoint: Path | None,
    expected_model_files_sha256: str | None,
    output_file: Path,
    subset: Subset | None = None,
    generation_profile: str = GENERATION_PROFILE_V2,
) -> dict[str, Any]:
    profile = get_generation_profile(generation_profile)

    def load(name: Subset, expected: str | None = None) -> ValInputs:
        return load_val_inputs(
            dataset=dataset,
            inputs_root=inputs_root,
            db_qa_jsonl=db_qa_jsonl,
            db_qa_bundle=db_qa_bundle,
            subset=name,
            expected_manifest_sha256=expected,
        )

    # Only the original val comparison uses the separate A1 evaluation path.
    cohorts: dict[Scope, ValInputs]
    if subset is None:
        full = load("full")
        cohorts = {"val": full, "pilot": load("pilot", full.manifest_sha256)}
    else:
        cohorts = {subset: load(subset)}
    snapshot = model_snapshot(cache, MODEL)
    source, model_sha = resolve_model_identity(
        snapshot,
        checkpoint,
        model=MODEL,
        expected_model_files_sha256=expected_model_files_sha256,
    )
    template = ModelAdapter.load(
        MODEL, cache, contact_tool=True
    ).inputs.processor.chat_template
    if not isinstance(template, str) or not template:
        raise ValueError("Missing the pinned M2 contact tool chat template")
    engine = rollout_llm_kwargs(
        MODEL,
        source,
        snapshot,
        max_length=profile.max_length,
        max_num_seqs=MAX_NUM_SEQS,
        max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS,
    )
    render = _cpu_renderer(engine)
    val_settings = EvaluationInputs()
    rows: list[PromptBudgetRow] = []
    for scope, inputs in cohorts.items():
        for question in inputs.questions:
            if scope == "val" and isinstance(question.row, Example):
                messages = a1_val_messages(inputs.release, question.row, val_settings)
                use_tool = True
            else:
                content, videos = inputs.prompt(question)
                messages = rollout_messages(content, videos)
                use_tool = uses_contact_tool(content)
            options = rollout_template_options(
                model=MODEL,
                enable_thinking=ENABLE_THINKING,
                use_tool=use_tool,
                contact_template=template,
            )
            ids = render(messages, options)
            if not ids:
                raise ValueError(
                    f"Missing expanded prompt tokens for {scope}/{question.question_id}"
                )
            rows.append(
                {
                    "scope": scope,
                    "task": question.task,
                    "question_id": question.question_id,
                    "prompt_tokens": len(ids),
                    "prompt_token_ids_sha256": token_ids_sha256(ids),
                }
            )
        print(f"Rendered {len(inputs.questions)} {scope} prompts", flush=True)

    summary = {
        "schema_version": "event_vlm.rl_readiness.prompt_budget.v1",
        "generation_profile_version": generation_profile,
        "vllm_version": version("vllm"),
        "transformers_version": version("transformers"),
        "model_revision": EVALUATION_MODEL_SPECS[MODEL].revision,
        "model_files_sha256": model_sha,
        "manifest_sha256": next(iter(cohorts.values())).manifest_sha256,
        "question_ids_sha256": {
            scope: inputs.question_ids_sha256 for scope, inputs in cohorts.items()
        },
        **summarize_prompt_budget(
            rows,
            max_length=profile.max_length,
            max_new_tokens=profile.sampling.max_tokens,
        ),
    }
    write_json_atomic(output_file, {**summary, "prompts": rows})
    return summary
