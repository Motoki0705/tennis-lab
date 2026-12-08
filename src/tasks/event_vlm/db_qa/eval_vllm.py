"""Offline vLLM evaluation runner for DB-derived QA validation sets."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from src.tasks.event_vlm.contact_tool import (
    THINK_END,
    ContactToolError,
    contact_template_options,
    parse_contact_tool,
)
from src.tasks.event_vlm.evaluation.model_files import model_snapshot, model_source
from src.tasks.event_vlm.evaluation.vllm_video import (
    VIDEO_LOADER,
    PresampledVideoLoader,
    video_part,
)
from src.tasks.event_vlm.sft.adapters import ModelAdapter
from src.tasks.event_vlm.sft.training.prepared import read_pinned_json
from src.tasks.event_vlm.vlm_inputs import EVALUATION_MODEL_SPECS, VideoFrames
from src.utils.io import write_json_atomic

from .bundle import load_bundled_video_payloads
from .schema import DbQaRecord
from .scoring import score_predictions

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def build_vllm_qa_messages(
    record: DbQaRecord, videos: Sequence[VideoFrames]
) -> list[dict[str, Any]]:
    """Build vLLM OpenAI-format chat messages matching DB QA SFT training."""
    return [
        {
            "role": "user",
            "content": [
                *(video_part(v) for v in videos),
                {"type": "text", "text": record.question},
            ],
        }
    ]


def strip_thinking_prefix(raw_text: str, *, enable_thinking: bool) -> str:
    """Strip `<think>...</think>` prefix when evaluating thinking-mode checkpoints."""
    cleaned = raw_text.replace("<|im_end|>", "").replace("<|endoftext|>", "")
    if not enable_thinking:
        return cleaned.strip()
    if THINK_END not in cleaned:
        return ""
    return cleaned.split(THINK_END, 1)[1].strip()


def extract_contact_tool_answer(raw_text: str, *, enable_thinking: bool = False) -> str:
    """Extract JSON arguments from a submit_contact tool call (XML or JSON)."""
    body = strip_thinking_prefix(raw_text, enable_thinking=enable_thinking)
    if not body:
        return ""
    try:
        parsed = json.loads(parse_contact_tool(body))
        if isinstance(parsed, dict):
            return json.dumps(
                {
                    "status": parsed.get("status"),
                    "kind": parsed.get("kind"),
                    "subtype": parsed.get("subtype"),
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )
    except (ContactToolError, json.JSONDecodeError, ValueError):
        pass
    match = _TOOL_CALL_RE.search(body)
    if match is None:
        return body.strip()
    try:
        payload = json.loads(match.group(1))
    except (json.JSONDecodeError, ValueError):
        return body.strip()
    if isinstance(payload, dict) and isinstance(payload.get("arguments"), dict):
        return json.dumps(payload["arguments"], ensure_ascii=False, separators=(",", ":"))
    return body.strip()


def load_val_records(jsonl_path: Path) -> list[DbQaRecord]:
    """Load DB QA records and enforce split == 'val' (never test)."""
    records: list[DbQaRecord] = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        rec = DbQaRecord.model_validate(obj.get("record", obj))
        if rec.split != "val":
            raise ValueError(
                f"eval_vllm only accepts split=='val', got {rec.split!r} ({rec.question_id})"
            )
        records.append(rec)
    if not records:
        raise ValueError(f"No val records found in {jsonl_path}")
    return records


def evaluate_db_qa_vllm(
    *,
    model: str,
    cache: Path,
    checkpoint: Path | None,
    val_jsonl: Path,
    bundle_dir: Path,
    bundle_sha256: str,
    output_dir: Path,
    batch_size: int = 16,
    max_length: int = 8192,
    max_new_tokens: int = 256,
    max_num_batched_tokens: int = 32768,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    """Run deterministic vLLM inference on DB QA val records and score all 12 types."""
    from vllm import LLM, SamplingParams  # type: ignore[import-not-found]
    from vllm.multimodal.video import (  # type: ignore[import-not-found]
        VIDEO_LOADER_REGISTRY,
    )

    records = load_val_records(val_jsonl)
    bundle_manifest = read_pinned_json(bundle_dir / "manifest.json", bundle_sha256)
    snapshot = model_snapshot(cache, model)
    source = model_source(snapshot, checkpoint, model=model)
    adapter = ModelAdapter.load(model, cache, contact_tool=True)
    tool_options = contact_template_options(enable_thinking=enable_thinking, model=model)
    contact_tools = tool_options.pop("tools")
    chat_template = adapter.inputs.processor.chat_template

    VIDEO_LOADER_REGISTRY.register(VIDEO_LOADER)(PresampledVideoLoader)
    llm = LLM(
        model=str(source),
        tokenizer=str(snapshot),
        trust_remote_code=EVALUATION_MODEL_SPECS[model].trust_remote_code,
        dtype="bfloat16",
        max_model_len=max_length,
        max_num_seqs=batch_size,
        max_num_batched_tokens=max_num_batched_tokens,
        limit_mm_per_prompt={"image": 0, "video": 2},
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        mm_processor_cache_gb=0,
        media_io_kwargs={"video": {"video_backend": VIDEO_LOADER, "num_frames": -1}},
    )
    sampling_plain = SamplingParams(
        temperature=0.0,
        max_tokens=max_new_tokens,
        skip_special_tokens=not enable_thinking,
    )
    sampling_tool = SamplingParams(
        temperature=0.0, max_tokens=max_new_tokens, skip_special_tokens=False
    )

    predictions: dict[str, str] = {}
    raw_outputs: list[dict[str, Any]] = []

    plain_records = [r for r in records if r.answer.answer_type != "contact_a1"]
    tool_records = [r for r in records if r.answer.answer_type == "contact_a1"]

    for group, use_tool in ((plain_records, False), (tool_records, True)):
        for start in range(0, len(group), batch_size):
            chunk = group[start : start + batch_size]
            batch_messages = [
                build_vllm_qa_messages(
                    rec, load_bundled_video_payloads(rec, bundle_dir, bundle_manifest)
                )
                for rec in chunk
            ]
            chat_kwargs: dict[str, Any] = {
                "sampling_params": sampling_tool if use_tool else sampling_plain,
                "chat_template_kwargs": {"enable_thinking": enable_thinking},
                "use_tqdm": False,
            }
            if use_tool:
                chat_kwargs["tools"] = contact_tools
                chat_kwargs["chat_template"] = chat_template
            outputs = llm.chat(batch_messages, **chat_kwargs)
            for rec, out in zip(chunk, outputs, strict=True):
                raw_text = out.outputs[0].text if out.outputs else ""
                pred = (
                    extract_contact_tool_answer(raw_text, enable_thinking=enable_thinking)
                    if use_tool
                    else strip_thinking_prefix(raw_text, enable_thinking=enable_thinking)
                )
                predictions[rec.question_id] = pred
                raw_outputs.append(
                    {
                        "question_id": rec.question_id,
                        "question_type": rec.question_type,
                        "provenance_tier": rec.provenance_tier,
                        "camera_count": len(rec.window.camera_ids),
                        "layout": rec.window.layout,
                        "expected": rec.answer.value,
                        "raw_text": raw_text,
                        "prediction": pred,
                    }
                )

    summary: dict[str, Any] = dict(score_predictions(records, predictions))
    summary["model"] = model
    summary["checkpoint"] = str(checkpoint) if checkpoint is not None else "base"
    summary["val_jsonl"] = str(val_jsonl)
    summary["bundle_sha256"] = bundle_sha256
    summary["enable_thinking"] = enable_thinking

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "predictions.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in raw_outputs),
        encoding="utf-8",
    )
    write_json_atomic(output_dir / "summary.json", summary)
    return summary
