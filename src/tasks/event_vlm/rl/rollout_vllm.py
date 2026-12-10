"""High-throughput chunked vLLM rollout generator for thinking-mode GRPO."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Any

from src.tasks.ball_refiner_3d.post_training.dataset import sha256_file
from src.tasks.event_vlm.contact_tool import contact_template_options
from src.tasks.event_vlm.db_qa.bundle import (
    load_bundled_video_payloads,
    validate_bundle_records,
)
from src.tasks.event_vlm.db_qa.eval_vllm import build_vllm_qa_messages
from src.tasks.event_vlm.evaluation.model_files import model_snapshot
from src.tasks.event_vlm.evaluation.vllm_video import (
    VIDEO_LOADER,
    PresampledVideoLoader,
    video_part,
)
from src.tasks.event_vlm.sft.adapters import ModelAdapter, video_payloads
from src.tasks.event_vlm.sft.chat import Chat
from src.tasks.event_vlm.vlm_inputs import EVALUATION_MODEL_SPECS, VideoFrames
from src.utils.inference_benchmark_inputs import read_pinned_json
from src.utils.io import write_json_atomic

from .config import GrpoConfig
from .dataset import MixedPromptSources, load_mixed_prompt_sources
from .provenance import (
    ROLLOUTS_MANIFEST,
    RoundPrompt,
    path_identity,
    policy_provenance,
    prepared_camera_seed,
    read_round_plan,
    require_matches,
    round_lock,
    round_prompts,
)

# The published #3696 cache predates the bundle schema field in mixed manifests.
_LEGACY_3696_PREPARED_SHA256 = (
    "ec7bc09fc75d7ee96f03f268b5e561e8e111ca40895f5093214e23c25c72a20b"
)


def _build_vllm_a1_messages(
    chat: Chat, videos: Sequence[VideoFrames]
) -> list[dict[str, Any]]:
    return [
        {
            "role": "user",
            "content": [
                *(video_part(v) for v in videos),
                {"type": "text", "text": chat.question},
            ],
        }
    ]


def _load_prompt_sources(
    *,
    prepared_root: Path,
    prepared_sha256: str,
    a1_data_root: Path,
    a1_manifest_sha256: str,
    db_qa_jsonl: Path,
    db_qa_bundle_dir: Path,
    db_qa_bundle_sha256: str,
    allow_repacked_v2_bundle: bool = False,
) -> tuple[dict[str, Any], MixedPromptSources, dict[str, Any]]:
    manifest: dict[str, Any] = read_pinned_json(
        prepared_root / "tool_call" / "manifest.json", prepared_sha256
    )
    pinned_bundle_sha = manifest.get("db_qa_bundle_sha256")
    if not isinstance(pinned_bundle_sha, str):
        raise ValueError("Prepared mixed manifest is missing db_qa_bundle_sha256")
    if pinned_bundle_sha != db_qa_bundle_sha256:
        legacy = (
            prepared_sha256 == _LEGACY_3696_PREPARED_SHA256
            or manifest.get("db_qa_bundle_schema_version")
            == "event_vlm.db_qa_media_bundle.v1"
        )
        if not allow_repacked_v2_bundle or not legacy:
            raise ValueError(
                "DB QA bundle SHA mismatch against prepared mixed manifest. "
                "--allow-repacked-v2-bundle requires a prepared cache pinned to v1."
            )

    sources = load_mixed_prompt_sources(
        manifest=manifest,
        a1_data_root=a1_data_root,
        a1_manifest_sha256=a1_manifest_sha256,
        db_qa_jsonl=db_qa_jsonl,
    )
    bundle_manifest: dict[str, Any] = read_pinned_json(
        db_qa_bundle_dir / "manifest.json", db_qa_bundle_sha256
    )
    validate_bundle_records(list(sources.db_qa_by_id.values()), bundle_manifest)
    return manifest, sources, bundle_manifest


def generate_round_rollouts_vllm(
    *,
    cfg: GrpoConfig,
    prepared_root: Path,
    prepared_sha256: str,
    a1_data_root: Path,
    a1_manifest_sha256: str,
    db_qa_jsonl: Path,
    db_qa_bundle_dir: Path,
    db_qa_bundle_sha256: str,
    cache: Path,
    output_dir: Path,
    plan_file: Path | None = None,
    base_checkpoint: Path | None = None,
    adapter_dir: Path | None = None,
    indices: list[int] | None = None,
    round_seed: int | None = None,
    round_index: int | None = None,
    camera_seed: int | None = None,
    allow_repacked_v2_bundle: bool = False,
    batch_size: int = 32,
    max_num_batched_tokens: int = 32768,
) -> dict[str, Any]:
    """Generate G thinking rollouts per prompt for one round using vLLM."""
    started = monotonic()
    rollouts_path = output_dir.resolve() / "rollouts.jsonl"
    plan = None
    plan_sha = None
    if plan_file is not None:
        plan, plan_sha = read_round_plan(plan_file)
        overrides = {
            "base_checkpoint": path_identity(base_checkpoint),
            "adapter_dir": path_identity(adapter_dir),
            "indices": indices,
            "round_seed": round_seed,
            "round_index": round_index,
            "camera_seed": camera_seed,
        }
        require_matches(
            plan,
            {
                "rollouts_file": str(rollouts_path),
                "rollouts_manifest_file": str(
                    rollouts_path.with_name(ROLLOUTS_MANIFEST)
                ),
                "config": asdict(cfg),
                "prepared_sha256": prepared_sha256,
                "a1_manifest_sha256": a1_manifest_sha256,
                "db_qa_bundle_sha256": db_qa_bundle_sha256,
                **{key: value for key, value in overrides.items() if value is not None},
            },
            context="Round plan",
        )
        base_checkpoint = (
            Path(plan["base_checkpoint"]) if plan["base_checkpoint"] else None
        )
        adapter_dir = Path(plan["adapter_dir"]) if plan["adapter_dir"] else None
        indices = plan["indices"]
        round_seed = plan["round_seed"]
        round_index = plan["round_index"]
        camera_seed = plan["camera_seed"]
    if not indices or type(round_seed) is not int:
        raise ValueError("Rollout requires prompt indices and an integer round_seed")

    manifest, sources, bundle_manifest = _load_prompt_sources(
        prepared_root=prepared_root,
        prepared_sha256=prepared_sha256,
        a1_data_root=a1_data_root,
        a1_manifest_sha256=a1_manifest_sha256,
        db_qa_jsonl=db_qa_jsonl,
        db_qa_bundle_dir=db_qa_bundle_dir,
        db_qa_bundle_sha256=db_qa_bundle_sha256,
        allow_repacked_v2_bundle=allow_repacked_v2_bundle,
    )
    if camera_seed is None:
        camera_seed = prepared_camera_seed(manifest)
    prompts = round_prompts(manifest, sources, indices, camera_seed=camera_seed)
    base_path, init_meta, policy = policy_provenance(
        model=cfg.model,
        cache=cache,
        base_checkpoint=base_checkpoint,
        adapter_dir=adapter_dir,
    )
    source_provenance = {
        "prepared_sha256": prepared_sha256,
        "a1_manifest_sha256": a1_manifest_sha256,
        "db_qa_jsonl_sha256": manifest["db_qa_jsonl_sha256"],
        "db_qa_bundle_sha256": db_qa_bundle_sha256,
        "camera_seed": camera_seed,
        "round_seed": round_seed,
        "round_index": round_index if round_index is not None else 0,
    }
    if plan is not None:
        require_matches(
            plan,
            {
                **policy,
                **source_provenance,
                "prompts": [prompt.provenance() for prompt in prompts],
            },
            context="Round plan",
        )

    from vllm import LLM, SamplingParams  # type: ignore[import-not-found]
    from vllm.lora.request import LoRARequest  # type: ignore[import-not-found]
    from vllm.multimodal.video import (  # type: ignore[import-not-found]
        VIDEO_LOADER_REGISTRY,
    )

    snapshot = model_snapshot(cache, cfg.model)
    model_adapter = ModelAdapter.load(cfg.model, cache, contact_tool=True)
    tool_options = contact_template_options(
        enable_thinking=cfg.enable_thinking, model=cfg.model
    )
    contact_tools = tool_options.pop("tools")
    chat_template = model_adapter.inputs.processor.chat_template

    VIDEO_LOADER_REGISTRY.register(VIDEO_LOADER)(PresampledVideoLoader)
    llm_kwargs: dict[str, Any] = {
        "model": str(base_path),
        "tokenizer": str(snapshot),
        "trust_remote_code": EVALUATION_MODEL_SPECS[cfg.model].trust_remote_code,
        "dtype": "bfloat16",
        "max_model_len": cfg.max_length,
        "max_num_seqs": max(batch_size * cfg.group_size, 256),
        "max_num_batched_tokens": max_num_batched_tokens,
        "limit_mm_per_prompt": {"image": 0, "video": 2},
        "enable_prefix_caching": True,
        "enable_chunked_prefill": True,
        "mm_processor_cache_gb": 0,
        "media_io_kwargs": {"video": {"video_backend": VIDEO_LOADER, "num_frames": -1}},
    }
    if adapter_dir is not None:
        llm_kwargs["enable_lora"] = True
        llm_kwargs["max_lora_rank"] = max(16, cfg.rank)

    t_init = monotonic()
    llm = LLM(**llm_kwargs)
    init_seconds = monotonic() - t_init
    lora_req = (
        LoRARequest("grpo_policy", 1, str(adapter_dir))
        if adapter_dir is not None
        else None
    )

    sampling_params = SamplingParams(
        n=cfg.group_size,
        temperature=cfg.temperature,
        top_p=cfg.top_p,
        top_k=cfg.top_k,
        repetition_penalty=cfg.repetition_penalty,
        max_tokens=cfg.max_new_tokens,
        seed=round_seed,
        skip_special_tokens=False,
    )

    # Split requested indices into tool-call group and plain DB QA group.
    tool_items: list[RoundPrompt] = []
    plain_items: list[RoundPrompt] = []
    for prompt in prompts:
        if (
            isinstance(prompt.content, Chat)
            or prompt.content.answer.answer_type == "contact_a1"
        ):
            tool_items.append(prompt)
        else:
            plain_items.append(prompt)

    def build_messages(prompt: RoundPrompt) -> list[dict[str, Any]]:
        content = prompt.content
        if isinstance(content, Chat):
            row = sources.a1_by_id[prompt.example_id]
            media_root = sources.release.media_root(row, for_training=True)
            return _build_vllm_a1_messages(content, video_payloads(content, media_root))
        return build_vllm_qa_messages(
            content,
            load_bundled_video_payloads(content, db_qa_bundle_dir, bundle_manifest),
        )

    results_by_idx: dict[int, dict[str, Any]] = {}
    t_gen = monotonic()
    total_completions = 0
    total_completion_tokens = 0
    truncated_count = 0

    for group_items, use_tool in ((tool_items, True), (plain_items, False)):
        for start in range(0, len(group_items), batch_size):
            chunk = group_items[start : start + batch_size]
            batch_msgs = [build_messages(prompt) for prompt in chunk]
            template_options: dict[str, Any] = {
                "chat_template_kwargs": {"enable_thinking": cfg.enable_thinking}
            }
            if use_tool:
                template_options.update(
                    tools=contact_tools, chat_template=chat_template
                )
            chat_kwargs: dict[str, Any] = {
                "sampling_params": sampling_params,
                "use_tqdm": False,
                **template_options,
            }
            if lora_req is not None:
                chat_kwargs["lora_request"] = lora_req

            prompt_shas = [
                sha256(
                    json.dumps(
                        {"messages": messages, **template_options},
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode()
                ).hexdigest()
                for messages in batch_msgs
            ]
            outputs = llm.chat(batch_msgs, **chat_kwargs)
            for prompt, prompt_sha, req_out in zip(
                chunk, prompt_shas, outputs, strict=True
            ):
                completions = []
                for cand in req_out.outputs:
                    tok_ids = [int(t) for t in cand.token_ids]
                    is_trunc = cand.finish_reason == "length"
                    # Strip EOS control strings from decoded text for clean reward scoring.
                    text = cand.text.replace("<|im_end|>", "").replace(
                        "<|endoftext|>", ""
                    )
                    completions.append(
                        {
                            "token_ids": tok_ids,
                            "text": text,
                            "finish_reason": cand.finish_reason,
                            "truncated": is_trunc,
                        }
                    )
                    total_completions += 1
                    total_completion_tokens += len(tok_ids)
                    if is_trunc:
                        truncated_count += 1
                results_by_idx[prompt.index] = {
                    **prompt.provenance(),
                    "prompt_sha256": prompt_sha,
                    "completions": completions,
                }

    gen_seconds = monotonic() - t_gen
    stats = {
        "schema_version": "event_vlm.grpo_rollout_vllm.v1",
        "init_kind": init_meta["init_kind"],
        "adapter_dir": policy["adapter_dir"],
        "prompts": len(indices),
        "group_size": cfg.group_size,
        "completions": total_completions,
        "total_completion_tokens": total_completion_tokens,
        "avg_completion_tokens": round(
            total_completion_tokens / max(1, total_completions), 2
        ),
        "truncated_rate": round(truncated_count / max(1, total_completions), 4),
        "init_seconds": round(init_seconds, 2),
        "gen_seconds": round(gen_seconds, 2),
        "total_seconds": round(monotonic() - started, 2),
        "round_seed": round_seed,
    }
    with round_lock(rollouts_path.parent / ".rollouts.lock"):
        with TemporaryDirectory(dir=rollouts_path.parent) as temporary:
            staged = Path(temporary) / rollouts_path.name
            with staged.open("w", encoding="utf-8") as handle:
                for idx in indices:
                    handle.write(
                        json.dumps(results_by_idx[idx], ensure_ascii=False) + "\n"
                    )
            rollout_manifest = {
                "schema_version": 1,
                "rollouts_jsonl_sha256": sha256_file(staged),
                "plan_sha256": plan_sha,
                **policy,
                **source_provenance,
                "prompts": [
                    {
                        **prompt.provenance(),
                        "prompt_sha256": results_by_idx[prompt.index]["prompt_sha256"],
                    }
                    for prompt in prompts
                ],
            }
            staged.replace(rollouts_path)
            write_json_atomic(
                rollouts_path.with_name(ROLLOUTS_MANIFEST), rollout_manifest
            )
        write_json_atomic(rollouts_path.with_name("rollout_stats.json"), stats)
    return stats
