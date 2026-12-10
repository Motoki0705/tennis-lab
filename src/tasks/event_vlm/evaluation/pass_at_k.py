"""Multi-sample pass@k evaluation for event-vlm-sft-v1 val using vLLM n-way decoding."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.tasks.event_vlm.contact_tool import (
    THINK_END,
    ContactToolError,
    contact_template_options,
    parse_contact_tool,
)
from src.tasks.event_vlm.schema import ContactLabel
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


def _canonical_tuple(
    raw_text: str, *, enable_thinking: bool = False
) -> tuple[str | None, str | None, str | None] | None:
    cleaned = raw_text.replace("<|im_end|>", "").replace("<|endoftext|>", "")
    if enable_thinking:
        if "<think>" in cleaned or cleaned.count(THINK_END) != 1:
            return None
        cleaned = cleaned.split(THINK_END, 1)[1].strip()
    try:
        parsed = json.loads(parse_contact_tool(cleaned))
        label = ContactLabel.model_validate(parsed)
    except (ContactToolError, ValidationError, json.JSONDecodeError, ValueError):
        return None
    return (label.status, label.kind, label.subtype)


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
        maj_acc = round(sum(1 for r in subset if r[maj_key]) / len(subset), 6)
        return {
            "support": len(subset),
            **pass_k,
            "majority_vote": maj_acc,
        }

    total_samples = sum(len(r["samples"]) for r in rows)
    total_parse_errors = sum(int(r["parse_errors"]) for r in rows)
    total_think_closed = sum(int(r.get("think_closed", 0)) for r in rows)
    avg_unique = sum(int(r["unique_predictions"]) for r in rows) / total

    result: dict[str, Any] = {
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
    if any("think_closed" in r for r in rows):
        result["think_closed_rate"] = (
            round(total_think_closed / total_samples, 6) if total_samples else 0.0
        )
    return result


def score_pass_at_k_rows(
    rows: Sequence[Mapping[str, Any]],
    ks: Sequence[int] = (1, 4, 8, 16),
    *,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    """Score per-candidate multi-sample outputs into overall and by_source pass@k."""
    scored: list[dict[str, Any]] = []
    for row in rows:
        gt_status = row["gt_status"]
        gt_kind = row.get("gt_kind")
        gt_subtype = row.get("gt_subtype")
        samples: Sequence[str] = row["samples"]
        parsed = [
            _canonical_tuple(text, enable_thinking=enable_thinking) for text in samples
        ]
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

        entry: dict[str, Any] = {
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
        if enable_thinking:
            entry["think_closed"] = sum(
                1
                for text in samples
                if "<think>" not in text and text.count(THINK_END) == 1
            )
        scored.append(entry)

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
    enable_thinking: bool = False,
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
    options = contact_template_options(enable_thinking=enable_thinking, model=model)
    tools = options.pop("tools")
    contact_tool = (
        None
        if enable_thinking
        else VllmContactTool(adapter.inputs.tokenizer, model, enable_thinking=False)
    )
    structured_config = (
        None if enable_thinking else structured_output_config(False, model=model)
    )
    chat_template = adapter.inputs.processor.chat_template

    VIDEO_LOADER_REGISTRY.register(VIDEO_LOADER)(PresampledVideoLoader)
    llm_kwargs: dict[str, Any] = {
        "model": str(model_path),
        "tokenizer": str(snapshot),
        "trust_remote_code": EVALUATION_MODEL_SPECS[model].trust_remote_code,
        "dtype": "bfloat16",
        "max_model_len": max_length,
        "max_num_seqs": max(batch_size * n_samples, 256),
        "max_num_batched_tokens": max_num_batched_tokens,
        "limit_mm_per_prompt": {"image": 0, "video": 2},
        "enable_prefix_caching": True,
        "enable_chunked_prefill": True,
        "mm_processor_cache_gb": 0,
        "media_io_kwargs": {"video": {"video_backend": VIDEO_LOADER, "num_frames": -1}},
    }
    if structured_config is not None:
        llm_kwargs["structured_outputs_config"] = structured_config
    llm = LLM(**llm_kwargs)

    sp_kwargs: dict[str, Any] = {
        "n": n_samples,
        "temperature": temperature,
        "max_tokens": max_new_tokens,
        "skip_special_tokens": False,
    }
    if temperature > 0.0:
        sp_kwargs["top_p"] = top_p
        sp_kwargs["top_k"] = top_k
        sp_kwargs["seed"] = seed
    if contact_tool is not None:
        sp_kwargs["structured_outputs"] = contact_tool.params
    sampling_params = SamplingParams(**sp_kwargs)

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
    summary = score_pass_at_k_rows(sample_rows, ks=ks, enable_thinking=enable_thinking)
    summary.update(
        {
            "model": model,
            "checkpoint": str(checkpoint) if checkpoint is not None else "base",
            "dataset_sha256": dataset_sha256,
            "enable_thinking": enable_thinking,
            "sampling": {
                "n": n_samples,
                "temperature": temperature,
                "top_p": top_p if temperature > 0.0 else None,
                "top_k": top_k if temperature > 0.0 else None,
                "seed": seed if temperature > 0.0 else None,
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


def _apply_lora_inplace(model: Any, adapter_dir: Path) -> dict[str, Any]:
    """Merge a PEFT LoRA adapter into base model weights in-place and return CPU backups."""
    import torch
    from safetensors.torch import load_file

    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    scaling = alpha / float(r)
    weights = load_file(str(adapter_dir / "adapter_model.safetensors"), device="cpu")

    pairs: dict[str, dict[str, Any]] = defaultdict(dict)
    for key, tensor in weights.items():
        if key.endswith(".lora_A.weight"):
            mod = key.removeprefix("base_model.model.").removesuffix(".lora_A.weight")
            pairs[mod]["A"] = tensor
        elif key.endswith(".lora_B.weight"):
            mod = key.removeprefix("base_model.model.").removesuffix(".lora_B.weight")
            pairs[mod]["B"] = tensor

    if not pairs:
        raise ValueError(f"No LoRA A/B weights found in {adapter_dir}")

    backups: dict[str, Any] = {}
    with torch.no_grad():
        for mod_path, ab in pairs.items():
            submodule = model.get_submodule(mod_path)
            w = submodule.weight.data
            backups[mod_path] = w.detach().cpu().clone()
            delta = (ab["B"].float() @ ab["A"].float()) * scaling
            w.add_(delta.to(device=w.device, dtype=w.dtype))
    return backups


def _restore_lora_backups(model: Any, backups: Mapping[str, Any]) -> None:
    """Restore base model weights bit-for-bit from CPU backups."""
    import torch

    with torch.no_grad():
        for mod_path, orig in backups.items():
            w = model.get_submodule(mod_path).weight.data
            w.copy_(orig.to(device=w.device, dtype=w.dtype))


def _sample_next_tokens(
    logits: Any,
    *,
    temperature: float,
    top_p: float,
    top_k: int,
    generator: Any,
) -> Any:
    """Apply top-k, top-p (nucleus), and temperature sampling to [B, V] logits."""
    import torch

    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1)
    scaled = logits.float() / float(temperature)
    if top_k > 0 and top_k < scaled.size(-1):
        topk_vals, _ = torch.topk(scaled, top_k, dim=-1)
        cutoff = topk_vals[:, -1:].expand_as(scaled)
        scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(probs, dim=-1)
        remove = cumprobs - probs > top_p
        remove[:, 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        scaled = torch.full_like(scaled, float("-inf"))
        scaled.scatter_(dim=-1, index=sorted_indices, src=sorted_logits)
    probs = torch.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)


def _decode_n_from_prefill(
    model: Any,
    tokenizer: Any,
    batch: Mapping[str, Any],
    *,
    n_samples: int,
    temperature: float,
    top_p: float,
    top_k: int,
    max_new_tokens: int,
    eos_ids: set[int],
    seed: int,
) -> list[str]:
    """Run one multimodal prefill, expand KV cache to n_samples, and sample in parallel."""
    import torch

    device = next(model.parameters()).device
    model_inputs = {
        k: v.to(device=device, non_blocking=True)
        for k, v in batch.items()
        if k != "labels"
    }
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    with torch.inference_mode():
        prefill = model(**model_inputs, use_cache=True)
        past = prefill.past_key_values
        past.batch_repeat_interleave(n_samples)
        next_logits = prefill.logits[:, -1, :].expand(n_samples, -1).contiguous()
        attn_mask = model_inputs["attention_mask"].expand(n_samples, -1).contiguous()

        finished = torch.zeros(n_samples, dtype=torch.bool, device=device)
        pad_id = (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else sorted(eos_ids)[0]
        )
        generated: list[list[int]] = [[] for _ in range(n_samples)]

        for _ in range(max_new_tokens):
            next_tok = _sample_next_tokens(
                next_logits,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                generator=gen,
            )
            next_tok = torch.where(
                finished, torch.full_like(next_tok, pad_id), next_tok
            )
            tok_cpu = next_tok.tolist()
            for i, tid in enumerate(tok_cpu):
                if not finished[i].item():
                    if tid in eos_ids:
                        finished[i] = True
                    else:
                        generated[i].append(tid)
            if bool(finished.all().item()):
                break
            attn_mask = torch.cat(
                [
                    attn_mask,
                    torch.ones((n_samples, 1), dtype=attn_mask.dtype, device=device),
                ],
                dim=1,
            )
            step_out = model(
                input_ids=next_tok.unsqueeze(-1),
                attention_mask=attn_mask,
                past_key_values=past,
                use_cache=True,
            )
            past = step_out.past_key_values
            next_logits = step_out.logits[:, -1, :]

    return [
        tokenizer.decode(
            seq, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        for seq in generated
    ]


def evaluate_pass_at_k_transformers(
    *,
    dataset: Path,
    inputs_root: Path,
    dataset_sha256: str,
    cache: Path,
    model_id: str,
    adapter_specs: Sequence[tuple[str, Path]],
    output_dir: Path,
    n_samples: int = 16,
    temperature: float = 0.7,
    top_p: float = 0.8,
    top_k: int = 20,
    seed: int = 0,
    max_length: int = 8192,
    max_new_tokens: int = 72,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run local BF16 Transformers pass@k across one or more LoRA adapters sharing one base load."""
    import hashlib
    from time import perf_counter

    import torch
    from transformers import AutoModelForImageTextToText

    release = Release.load(dataset, inputs_root, dataset_sha256)
    rows = validation_rows(release, "val", limit=limit)
    eval_inputs = EvaluationInputs()
    snapshot = model_snapshot(cache, model_id)
    adapter = ModelAdapter.load(model_id, cache, contact_tool=True)
    tokenizer = adapter.inputs.tokenizer

    eos_ids: set[int] = set()
    if tokenizer.eos_token_id is not None:
        if isinstance(tokenizer.eos_token_id, int):
            eos_ids.add(tokenizer.eos_token_id)
        else:
            eos_ids.update(int(x) for x in tokenizer.eos_token_id)
    gen_cfg_path = snapshot / "generation_config.json"
    if gen_cfg_path.exists():
        raw_eos = json.loads(gen_cfg_path.read_text(encoding="utf-8")).get(
            "eos_token_id"
        )
        if isinstance(raw_eos, int):
            eos_ids.add(raw_eos)
        elif isinstance(raw_eos, list):
            eos_ids.update(int(x) for x in raw_eos)

    base_model = AutoModelForImageTextToText.from_pretrained(
        snapshot,
        trust_remote_code=EVALUATION_MODEL_SPECS[model_id].trust_remote_code,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        local_files_only=True,
        use_safetensors=True,
    )
    base_model.eval()

    ks = tuple(k for k in (1, 2, 4, 8, 16) if k <= n_samples)
    all_summaries: dict[str, Any] = {}
    output_dir.mkdir(parents=True, exist_ok=True)

    for label_name, adapter_dir in adapter_specs:
        sub_out = output_dir / label_name
        sub_out.mkdir(parents=True, exist_ok=True)
        samples_path = sub_out / "samples.jsonl"
        existing: dict[str, dict[str, Any]] = {}
        if samples_path.exists():
            for line in samples_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    existing[rec["candidate_id"]] = rec

        if len(existing) < len(rows):
            backups = _apply_lora_inplace(base_model, adapter_dir)
            started = perf_counter()
            try:
                with samples_path.open("a", encoding="utf-8") as fh:
                    for idx, row in enumerate(rows):
                        cid = row.candidate.candidate_id
                        if cid in existing:
                            continue
                        chat = prepare_chat(
                            row,
                            "a1",
                            for_training=False,
                            show_upstream_kind=eval_inputs.show_upstream_kind,
                            settings=eval_inputs.for_sport(row.sport),
                        )
                        encoded = adapter.encode(
                            chat,
                            release.media_root(row, for_training=False),
                            max_length=max_length,
                            contact_tool=True,
                        )
                        cand_seed = int.from_bytes(
                            hashlib.sha256(f"{seed}\0{cid}".encode()).digest()[:4],
                            "big",
                        )
                        texts = _decode_n_from_prefill(
                            base_model,
                            tokenizer,
                            encoded.batch,
                            n_samples=n_samples,
                            temperature=temperature,
                            top_p=top_p,
                            top_k=top_k,
                            max_new_tokens=max_new_tokens,
                            eos_ids=eos_ids,
                            seed=cand_seed,
                        )
                        rec = {
                            "candidate_id": cid,
                            "source": row.candidate.source,
                            "gt_status": row.label.status,
                            "gt_kind": row.label.kind,
                            "gt_subtype": row.label.subtype,
                            "samples": texts,
                        }
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fh.flush()
                        existing[cid] = rec
                        if (idx + 1) % 50 == 0 or (idx + 1) == len(rows):
                            elapsed = perf_counter() - started
                            print(
                                f"[{label_name}] {idx + 1}/{len(rows)} ({elapsed:.1f}s)",
                                flush=True,
                            )
            finally:
                _restore_lora_backups(base_model, backups)
                torch.cuda.empty_cache()

        ordered_rows = [existing[row.candidate.candidate_id] for row in rows]
        summary = score_pass_at_k_rows(ordered_rows, ks=ks)
        summary.update(
            {
                "model": model_id,
                "adapter_name": label_name,
                "adapter_dir": str(adapter_dir),
                "dataset_sha256": dataset_sha256,
                "engine": "transformers",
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
        write_json_atomic(sub_out / "summary.json", summary)
        all_summaries[label_name] = summary
        print(
            f"=== DONE [{label_name}] web_kind@16={summary['by_source'].get('web_annotation', {}).get('kind', {}).get('pass@16')} "
            f"web_sub@16={summary['by_source'].get('web_annotation', {}).get('subtype', {}).get('pass@16')} ===",
            flush=True,
        )

    write_json_atomic(output_dir / "all_summaries.json", all_summaries)
    return all_summaries
