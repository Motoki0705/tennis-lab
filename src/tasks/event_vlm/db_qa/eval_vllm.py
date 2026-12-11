"""Offline vLLM evaluation runner for DB-derived QA validation sets."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from src.tasks.event_vlm.contact_tool import (
    ARGUMENTS,
    TOOL_NAME,
    TOOL_OPEN,
    ContactToolError,
    contact_template_options,
    parse_contact_tool,
    split_thinking_completion,
    unique_json_keys,
)
from src.tasks.event_vlm.evaluation.model_files import model_snapshot, model_source
from src.tasks.event_vlm.evaluation.vllm_video import (
    VIDEO_LOADER,
    PresampledVideoLoader,
    video_part,
)
from src.tasks.event_vlm.sft.adapters import ModelAdapter
from src.tasks.event_vlm.vlm_inputs import EVALUATION_MODEL_SPECS, VideoFrames
from src.utils.inference_benchmark_inputs import read_pinned_bytes, read_pinned_json
from src.utils.io import write_json_atomic

from .bundle import load_bundled_video_payloads, validate_bundle_records
from .schema import QA_RECORD_ADAPTER, DbQaRecord, QaRecord
from .scoring import score_predictions


def build_vllm_qa_messages(
    record: QaRecord, videos: Sequence[VideoFrames]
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
    """Return the answer after a valid thinking completion, or an empty prediction."""
    cleaned = raw_text.replace("<|im_end|>", "").replace("<|endoftext|>", "")
    answer: str
    _, _, answer = split_thinking_completion(cleaned, enable_thinking=enable_thinking)
    return answer


def extract_contact_tool_answer(raw_text: str, *, enable_thinking: bool = False) -> str:
    """Extract arguments only from a single, named submit_contact tool call."""
    body = strip_thinking_prefix(raw_text, enable_thinking=enable_thinking)
    if not body:
        return ""
    try:
        return str(parse_contact_tool(body))
    except ContactToolError:
        pass
    text = body.strip()
    close = "</tool_call>"
    if not text.startswith(TOOL_OPEN) or not text.endswith(close):
        return ""
    try:
        payload = json.loads(
            text[len(TOOL_OPEN) : -len(close)], object_pairs_hook=unique_json_keys
        )
    except (ValueError, RecursionError):
        return ""
    if not isinstance(payload, dict) or payload.keys() != {"name", "arguments"}:
        return ""
    arguments = payload["arguments"]
    if (
        payload["name"] != TOOL_NAME
        or not isinstance(arguments, dict)
        or arguments.keys() != set(ARGUMENTS)
    ):
        return ""
    return json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))


def load_val_records(
    jsonl_path: Path, *, expected_sha256: str | None = None
) -> list[QaRecord]:
    """Load DB QA records and enforce split == 'val' (never test)."""
    raw = (
        jsonl_path.read_bytes()
        if expected_sha256 is None
        else read_pinned_bytes(jsonl_path, expected_sha256)
    )
    records: list[QaRecord] = []
    for line in raw.decode("utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        rec = QA_RECORD_ADAPTER.validate_python(obj.get("record", obj))
        if rec.split != "val":
            raise ValueError(
                f"eval_vllm only accepts split=='val', got {rec.split!r} ({rec.question_id})"
            )
        records.append(rec)
    if not records:
        raise ValueError(f"No val records found in {jsonl_path}")
    return records


def resolve_eval_model_source(
    snapshot: Path,
    checkpoint: Path | None,
    *,
    model: str,
    expected_model_files_sha256: str | None = None,
) -> Path:
    return Path(
        model_source(
            snapshot,
            checkpoint,
            model=model,
            expected_model_files_sha256=expected_model_files_sha256,
        )
    )


def evaluate_db_qa_vllm(
    *,
    model: str,
    cache: Path,
    checkpoint: Path | None,
    val_jsonl: Path,
    bundle_dir: Path,
    bundle_sha256: str,
    output_dir: Path,
    expected_model_files_sha256: str | None = None,
    batch_size: int = 16,
    max_length: int = 8192,
    max_new_tokens: int = 256,
    max_num_batched_tokens: int = 32768,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    """Run deterministic vLLM inference on DB QA val records and score all 12 types."""
    records = load_val_records(val_jsonl)
    bundle_manifest = read_pinned_json(bundle_dir / "manifest.json", bundle_sha256)
    validate_bundle_records(records, bundle_manifest)
    snapshot = model_snapshot(cache, model)
    source = resolve_eval_model_source(
        snapshot,
        checkpoint,
        model=model,
        expected_model_files_sha256=expected_model_files_sha256,
    )

    from vllm import LLM, SamplingParams  # type: ignore[import-not-found]
    from vllm.multimodal.video import (  # type: ignore[import-not-found]
        VIDEO_LOADER_REGISTRY,
    )

    adapter = ModelAdapter.load(model, cache, contact_tool=True)
    tool_options = contact_template_options(
        enable_thinking=enable_thinking, model=model
    )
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
                    extract_contact_tool_answer(
                        raw_text, enable_thinking=enable_thinking
                    )
                    if use_tool
                    else strip_thinking_prefix(
                        raw_text, enable_thinking=enable_thinking
                    )
                )
                predictions[rec.question_id] = pred
                raw_outputs.append(
                    {
                        "question_id": rec.question_id,
                        "question_type": rec.question_type,
                        "provenance_tier": (
                            rec.provenance_tier
                            if isinstance(rec, DbQaRecord)
                            else rec.adoption_basis.value
                        ),
                        "camera_count": len(rec.window.camera_ids),
                        "layout": rec.window.layout,
                        "expected": rec.answer.value,
                        "raw_text": raw_text,
                        "prediction": pred,
                    }
                )

    summary: dict[str, Any] = dict(score_predictions(records, predictions))
    summary["model"] = model
    summary["base_revision"] = EVALUATION_MODEL_SPECS[model].revision
    summary["checkpoint"] = str(checkpoint) if checkpoint is not None else "base"
    if expected_model_files_sha256 is not None:
        summary["model_files_sha256"] = expected_model_files_sha256
    summary["val_jsonl"] = str(val_jsonl)
    summary["records_sha256"] = bundle_manifest["records_sha256"]
    summary["bundle_sha256"] = bundle_sha256
    summary["enable_thinking"] = enable_thinking

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "predictions.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in raw_outputs),
        encoding="utf-8",
    )
    write_json_atomic(output_dir / "summary.json", summary)
    return summary
