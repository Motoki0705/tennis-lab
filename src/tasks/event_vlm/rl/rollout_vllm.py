"""High-throughput chunked vLLM rollout generator for thinking-mode GRPO."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from time import monotonic
from typing import Any

from src.tasks.event_vlm.camera_layout import (
    VideoLayout,
    sample_cameras,
)
from src.tasks.event_vlm.contact_tool import contact_template_options
from src.tasks.event_vlm.db_qa.bundle import (
    load_bundled_video_payloads,
    validate_bundle_records,
)
from src.tasks.event_vlm.db_qa.eval_vllm import build_vllm_qa_messages
from src.tasks.event_vlm.db_qa.schema import DbQaRecord
from src.tasks.event_vlm.evaluation.model_files import model_snapshot
from src.tasks.event_vlm.evaluation.vllm_video import (
    VIDEO_LOADER,
    PresampledVideoLoader,
    video_part,
)
from src.tasks.event_vlm.inputs import InputSettings
from src.tasks.event_vlm.schema import require_training_split
from src.tasks.event_vlm.sft.adapters import ModelAdapter, video_payloads
from src.tasks.event_vlm.sft.chat import Chat, Example, prepare_chat
from src.tasks.event_vlm.sft.training.bundle import load_train_release, training_rows
from src.tasks.event_vlm.sft.training.config import training_model_spec
from src.tasks.event_vlm.vlm_inputs import EVALUATION_MODEL_SPECS, VideoFrames
from src.utils.inference_benchmark_inputs import read_pinned_bytes, read_pinned_json
from src.utils.io import write_json_atomic

from .config import GrpoConfig
from .model import resolve_base_model_path

_MEIJI_CAMERAS: tuple[str, ...] = ("cam0", "cam1", "cam2", "cam3")


def _meiji_cell_size_for_layout(layout: VideoLayout) -> tuple[int, int]:
    if layout == "separate":
        return (640, 360)
    if layout in ("horizontal_3", "grid_2x2"):
        return (480, 288)
    raise ValueError(f"Unsupported layout: {layout}")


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
) -> tuple[
    list[dict[str, Any]],
    Any,
    dict[str, Example],
    dict[str, DbQaRecord],
    dict[str, Any],
]:
    manifest = read_pinned_json(
        prepared_root / "tool_call" / "manifest.json", prepared_sha256
    )
    if manifest.get("a1_train_manifest_sha256") != a1_manifest_sha256:
        raise ValueError("A1 manifest SHA mismatch against prepared mixed manifest")
    expected_dbqa_sha = manifest.get("db_qa_jsonl_sha256")
    if not isinstance(expected_dbqa_sha, str):
        raise ValueError("Prepared manifest missing db_qa_jsonl_sha256")
    if manifest.get("db_qa_bundle_sha256") != db_qa_bundle_sha256:
        raise ValueError("DB QA bundle SHA mismatch against prepared mixed manifest")

    release = load_train_release(a1_data_root, a1_manifest_sha256)
    a1_rows = training_rows(release)
    a1_by_id: dict[str, Example] = {}
    for row in a1_rows:
        require_training_split(row.candidate.split)
        a1_by_id[row.candidate.candidate_id] = row

    db_qa_bytes = read_pinned_bytes(db_qa_jsonl, expected_dbqa_sha)
    db_qa_by_id: dict[str, DbQaRecord] = {}
    for line_idx, line in enumerate(db_qa_bytes.decode("utf-8").splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        raw_obj = json.loads(stripped)
        payload = (
            raw_obj["record"]
            if isinstance(raw_obj, dict) and "record" in raw_obj
            else raw_obj
        )
        rec = DbQaRecord.model_validate(payload)
        require_training_split(rec.split)
        db_qa_by_id[f"dbqa:{line_idx:05d}:{rec.variant_id}"] = rec

    bundle_manifest = read_pinned_json(
        db_qa_bundle_dir / "manifest.json", db_qa_bundle_sha256
    )
    validate_bundle_records(list(db_qa_by_id.values()), bundle_manifest)
    metadata: list[dict[str, Any]] = manifest["metadata"]
    return metadata, release, a1_by_id, db_qa_by_id, bundle_manifest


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
    base_checkpoint: Path | None,
    adapter_dir: Path | None,
    indices: list[int],
    round_seed: int,
    output_dir: Path,
    camera_seed: int = 3696,
    batch_size: int = 32,
    max_num_batched_tokens: int = 32768,
) -> dict[str, Any]:
    """Generate G thinking rollouts per prompt for one round using vLLM."""
    from vllm import LLM, SamplingParams  # type: ignore[import-not-found]
    from vllm.lora.request import LoRARequest  # type: ignore[import-not-found]
    from vllm.multimodal.video import (  # type: ignore[import-not-found]
        VIDEO_LOADER_REGISTRY,
    )

    started = monotonic()
    training_model_spec(cfg.model)
    snapshot = model_snapshot(cache, cfg.model)
    base_path, init_meta = resolve_base_model_path(
        model=cfg.model, cache_dir=cache, base_checkpoint=base_checkpoint
    )

    metadata, release, a1_by_id, db_qa_by_id, bundle_manifest = _load_prompt_sources(
        prepared_root=prepared_root,
        prepared_sha256=prepared_sha256,
        a1_data_root=a1_data_root,
        a1_manifest_sha256=a1_manifest_sha256,
        db_qa_jsonl=db_qa_jsonl,
        db_qa_bundle_dir=db_qa_bundle_dir,
        db_qa_bundle_sha256=db_qa_bundle_sha256,
    )

    model_adapter = ModelAdapter.load(cfg.model, cache, contact_tool=True)
    tool_options = contact_template_options(
        enable_thinking=cfg.enable_thinking, model=cfg.model
    )
    contact_tools = tool_options.pop("tools")
    chat_template = model_adapter.inputs.processor.chat_template

    if adapter_dir is not None and not (adapter_dir / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Missing adapter_config.json in {adapter_dir}")
    use_lora = adapter_dir is not None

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
    if use_lora:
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
    tool_items: list[tuple[int, dict[str, Any]]] = []
    plain_items: list[tuple[int, dict[str, Any]]] = []
    for idx in indices:
        meta = metadata[idx]
        src = meta["source_kind"]
        if src in ("web_a1", "meiji_a1_multicam"):
            tool_items.append((idx, meta))
        elif src == "db_qa":
            rec = db_qa_by_id[meta["example_id"]]
            if rec.answer.answer_type == "contact_a1":
                tool_items.append((idx, meta))
            else:
                plain_items.append((idx, meta))
        else:
            raise ValueError(f"Unsupported source_kind: {src!r}")

    def _build_messages_for_item(
        idx: int, meta: dict[str, Any]
    ) -> list[dict[str, Any]]:
        src = meta["source_kind"]
        eid = meta["example_id"]
        if src == "web_a1":
            row = a1_by_id[eid]
            chat = prepare_chat(row, "a1", for_training=True)
            videos = video_payloads(chat, release.media_root(row, for_training=True))
            return _build_vllm_a1_messages(chat, videos)
        if src == "meiji_a1_multicam":
            row = a1_by_id[eid]
            cams, layout = sample_cameras(
                _MEIJI_CAMERAS,
                key=eid,
                seed=camera_seed,
                min_cameras=2,
                max_cameras=4,
            )
            if len(cams) != meta["camera_count"] or layout != meta["layout"]:
                raise ValueError(
                    f"Camera/layout mismatch for {eid}: derived ({len(cams)}, {layout}) "
                    f"!= manifest ({meta['camera_count']}, {meta['layout']})"
                )
            settings = InputSettings(
                before_s=1.0,
                after_s=1.0,
                sample_fps=(8, 1),
                camera_ids=cams,
                size=_meiji_cell_size_for_layout(layout),
            )
            chat = prepare_chat(
                row, "a1", for_training=True, settings=settings, layout=layout
            )
            videos = video_payloads(chat, release.media_root(row, for_training=True))
            return _build_vllm_a1_messages(chat, videos)
        if src == "db_qa":
            rec = db_qa_by_id[eid]
            if (
                len(rec.window.camera_ids) != meta["camera_count"]
                or rec.window.layout != meta["layout"]
            ):
                raise ValueError(f"DB QA layout mismatch for {eid}")
            payloads = load_bundled_video_payloads(
                rec, db_qa_bundle_dir, bundle_manifest
            )
            qa_msgs: list[dict[str, Any]] = build_vllm_qa_messages(rec, payloads)
            return qa_msgs
        raise ValueError(f"Unsupported source_kind {src!r} at index {idx}")

    results_by_idx: dict[int, dict[str, Any]] = {}
    t_gen = monotonic()
    total_completions = 0
    total_completion_tokens = 0
    truncated_count = 0

    for group_items, use_tool in ((tool_items, True), (plain_items, False)):
        for start in range(0, len(group_items), batch_size):
            chunk = group_items[start : start + batch_size]
            batch_msgs = [_build_messages_for_item(idx, meta) for idx, meta in chunk]
            chat_kwargs: dict[str, Any] = {
                "sampling_params": sampling_params,
                "chat_template_kwargs": {"enable_thinking": cfg.enable_thinking},
                "use_tqdm": False,
            }
            if use_tool:
                chat_kwargs["tools"] = contact_tools
                chat_kwargs["chat_template"] = chat_template
            if lora_req is not None:
                chat_kwargs["lora_request"] = lora_req

            outputs = llm.chat(batch_msgs, **chat_kwargs)
            for (idx, meta), req_out in zip(chunk, outputs, strict=True):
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
                results_by_idx[idx] = {
                    "index": idx,
                    "example_id": meta["example_id"],
                    "source_kind": meta["source_kind"],
                    "question_type": meta["question_type"],
                    "completions": completions,
                }

    gen_seconds = monotonic() - t_gen
    output_dir.mkdir(parents=True, exist_ok=True)
    rollouts_path = output_dir / "rollouts.jsonl"
    tmp_rollouts_path = output_dir / "rollouts.jsonl.tmp"
    # Preserve exact input index order and commit atomically.
    with tmp_rollouts_path.open("w", encoding="utf-8") as fh:
        for idx in indices:
            fh.write(json.dumps(results_by_idx[idx], ensure_ascii=False) + "\n")
    tmp_rollouts_path.replace(rollouts_path)

    stats = {
        "schema_version": "event_vlm.grpo_rollout_vllm.v1",
        "init_kind": init_meta["init_kind"],
        "adapter_dir": str(adapter_dir) if adapter_dir is not None else None,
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
    write_json_atomic(output_dir / "rollout_stats.json", stats)
    return stats
