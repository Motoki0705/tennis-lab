"""Multi-sample pass@k evaluation for event-vlm-sft-v1 val using vLLM n-way decoding."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.tasks.event_vlm.contact_tool import (
    ContactToolError,
    contact_template_options,
    parse_contact_tool,
)
from src.tasks.event_vlm.sft.adapters import ModelAdapter, video_payloads
from src.tasks.event_vlm.sft.chat import prepare_chat
from src.tasks.event_vlm.sft.release import Release
from src.tasks.event_vlm.vlm_inputs import EVALUATION_MODEL_SPECS
from src.utils.io import write_json_atomic

from .model_files import model_snapshot
from .runner import EvaluationInputs, validation_rows
from .tool_generation import VllmContactTool, structured_output_config
from .vllm_video import VIDEO_LOADER, PresampledVideoLoader, video_part


def compute_pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator for pass@k given n samples with c correct."""
    if n <= 0 or k <= 0 or k > n:
        raise ValueError(f"Invalid pass@k parameters: n={n}, c={c}, k={k}")
    if c <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def _canonical_tuple(raw_text: str) -> tuple[str | None, str | None, str | None] | None:
    try:
        parsed = json.loads(parse_contact_tool(raw_text))
    except (ContactToolError, json.JSONDecodeError, ValueError):
        return None
    if not isinstance(parsed, dict):
        return None
    return (
        parsed.get("status"),
        parsed.get("kind"),
        parsed.get("subtype"),
    )


def _aggregate_group(
    rows: Sequence[Mapping[str, Any]],
    ks: Sequence[int],
) -> dict[str, Any]:
    total = len(rows)
    if total == 0:
        return {"count": 0}

    resolved_rows = [r for r in rows if r["gt_status"] == "resolved"]
    n_samples = len(rows[0]["samples"])

    def _metric_block(
        subset: Sequence[Mapping[str, Any]], match_key: str
    ) -> dict[str, Any]:
        if not subset:
            return {"support": 0}
        pass_k = {
            f"pass@{k}": round(
                sum(
                    compute_pass_at_k(len(r["samples"]), int(r[match_key]), k)
                    for r in subset
                )
                / len(subset),
                6,
            )
            for k in ks
            if k <= n_samples
        }
        maj_key = f"maj_{match_key}"
        maj_acc = round(
            sum(1 for r in subset if r[maj_key]) / len(subset), 6
        )
        return {
            "support": len(subset),
            **pass_k,
            "majority_vote": maj_acc,
        }

    total_samples = sum(len(r["samples"]) for r in rows)
    total_parse_errors = sum(int(r["parse_errors"]) for r in rows)
    avg_unique = sum(int(r["unique_predictions"]) for r in rows) / total

    return {
        "count": total,
        "n_samples": n_samples,
        "parse_error_rate": round(total_parse_errors / total_samples, 6)
        if total_samples
        else 0.0,
        "avg_unique_predictions": round(avg_unique, 4),
        "kind": _metric_block(resolved_rows, "kind_correct"),
        "subtype": _metric_block(resolved_rows, "subtype_correct"),
        "exact": _metric_block(rows, "exact_correct"),
    }


def score_pass_at_k_rows(
    rows: Sequence[Mapping[str, Any]],
    ks: Sequence[int] = (1, 4, 8, 16),
) -> dict[str, Any]:
    """Score per-candidate multi-sample outputs into overall and by_source pass@k."""
    scored: list[dict[str, Any]] = []
    for row in rows:
        gt_status = row["gt_status"]
        gt_kind = row.get("gt_kind")
        gt_subtype = row.get("gt_subtype")
        samples: Sequence[str] = row["samples"]
        parsed = [_canonical_tuple(text) for text in samples]
        parse_errors = sum(1 for p in parsed if p is None)
        valid = [p for p in parsed if p is not None]

        kind_c = sum(
            1
            for p in valid
            if gt_status == "resolved" and p[0] == "resolved" and p[1] == gt_kind
        )
        sub_c = sum(
            1
            for p in valid
            if gt_status == "resolved"
            and p[0] == "resolved"
            and p[1] == gt_kind
            and p[2] == gt_subtype
        )
        exact_c = sum(
            1
            for p in valid
            if p[0] == gt_status and p[1] == gt_kind and p[2] == gt_subtype
        )

        # Deterministic majority vote (tie-broken by first appearance in valid).
        if valid:
            counts = Counter(valid)
            maj_pred = max(counts.items(), key=lambda kv: kv[1])[0]
            maj_kind = (
                gt_status == "resolved"
                and maj_pred[0] == "resolved"
                and maj_pred[1] == gt_kind
            )
            maj_sub = maj_kind and maj_pred[2] == gt_subtype
            maj_exact = (
                maj_pred[0] == gt_status
                and maj_pred[1] == gt_kind
                and maj_pred[2] == gt_subtype
            )
        else:
            maj_kind = False
            maj_sub = False
            maj_exact = False

        scored.append(
            {
                "candidate_id": row["candidate_id"],
                "source": row["source"],
                "gt_status": gt_status,
                "samples": samples,
                "parse_errors": parse_errors,
                "unique_predictions": len(set(valid)),
                "kind_correct": kind_c,
                "subtype_correct": sub_c,
                "exact_correct": exact_c,
                "maj_kind_correct": maj_kind,
                "maj_subtype_correct": maj_sub,
                "maj_exact_correct": maj_exact,
            }
        )

    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in scored:
        by_source[str(item["source"])].append(item)

    return {
        "schema_version": "event_vlm.pass_at_k.v1",
        "overall": _aggregate_group(scored, ks),
        "by_source": {
            src: _aggregate_group(items, ks) for src, items in sorted(by_source.items())
        },
    }


def evaluate_pass_at_k_vllm(
    *,
    dataset: Path,
    inputs_root: Path,
    dataset_sha256: str,
    cache: Path,
    model: str,
    checkpoint: Path | None,
    output_dir: Path,
    n_samples: int = 16,
    temperature: float = 0.7,
    top_p: float = 0.8,
    top_k: int = 20,
    seed: int = 0,
    batch_size: int = 16,
    max_length: int = 8192,
    max_new_tokens: int = 128,
    max_num_batched_tokens: int = 32768,
) -> dict[str, Any]:
    """Run n-sample vLLM decoding on event-vlm-sft-v1 val and compute pass@k."""
    from vllm import LLM, SamplingParams  # type: ignore[import-not-found]
    from vllm.multimodal.video import (  # type: ignore[import-not-found]
        VIDEO_LOADER_REGISTRY,
    )

    release = Release.load(dataset, inputs_root, dataset_sha256)
    rows = validation_rows(release, "val", limit=None)
    eval_inputs = EvaluationInputs()
    snapshot = model_snapshot(cache, model)
    model_path = checkpoint if checkpoint is not None else snapshot
    if not model_path.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {model_path}")

    adapter = ModelAdapter.load(model, cache, contact_tool=True)
    options = contact_template_options(enable_thinking=False, model=model)
    tools = options.pop("tools")
    contact_tool = VllmContactTool(
        adapter.inputs.tokenizer, model, enable_thinking=False
    )
    structured_config = structured_output_config(False, model=model)
    chat_template = adapter.inputs.processor.chat_template

    VIDEO_LOADER_REGISTRY.register(VIDEO_LOADER)(PresampledVideoLoader)
    llm = LLM(
        model=str(model_path),
        tokenizer=str(snapshot),
        trust_remote_code=EVALUATION_MODEL_SPECS[model].trust_remote_code,
        dtype="bfloat16",
        max_model_len=max_length,
        max_num_seqs=max(batch_size * n_samples, 256),
        max_num_batched_tokens=max_num_batched_tokens,
        limit_mm_per_prompt={"image": 0, "video": 2},
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        structured_outputs_config=structured_config,
        mm_processor_cache_gb=0,
        media_io_kwargs={"video": {"video_backend": VIDEO_LOADER, "num_frames": -1}},
    )
    sampling_params = SamplingParams(
        n=n_samples,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        max_tokens=max_new_tokens,
        seed=seed,
        structured_outputs=contact_tool.params,
        skip_special_tokens=False,
    )

    sample_rows: list[dict[str, Any]] = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        batch_messages: list[list[dict[str, Any]]] = []
        for row in chunk:
            chat = prepare_chat(
                row,
                "a1",
                for_training=False,
                show_upstream_kind=eval_inputs.show_upstream_kind,
                settings=eval_inputs.for_sport(row.sport),
            )
            media_root = release.media_root(row, for_training=False)
            videos = video_payloads(chat, media_root)
            batch_messages.append(
                [
                    {
                        "role": "user",
                        "content": [
                            *(video_part(v) for v in videos),
                            {"type": "text", "text": chat.question},
                        ],
                    }
                ]
            )
        outputs = llm.chat(
            batch_messages,
            sampling_params=sampling_params,
            tools=tools,
            chat_template=chat_template,
            chat_template_kwargs=options,
            use_tqdm=False,
        )
        for row, out in zip(chunk, outputs, strict=True):
            texts = [cand.text for cand in out.outputs]
            sample_rows.append(
                {
                    "candidate_id": row.candidate.candidate_id,
                    "source": row.candidate.source,
                    "gt_status": row.label.status,
                    "gt_kind": row.label.kind,
                    "gt_subtype": row.label.subtype,
                    "samples": texts,
                }
            )

    ks = tuple(k for k in (1, 2, 4, 8, 16) if k <= n_samples)
    summary = score_pass_at_k_rows(sample_rows, ks=ks)
    summary.update(
        {
            "model": model,
            "checkpoint": str(checkpoint) if checkpoint is not None else "base",
            "dataset_sha256": dataset_sha256,
            "sampling": {
                "n": n_samples,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "seed": seed,
                "max_new_tokens": max_new_tokens,
            },
        }
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "samples.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sample_rows),
        encoding="utf-8",
    )
    write_json_atomic(output_dir / "summary.json", summary)
    return summary
