"""Multi-sample pass@k evaluation for event-vlm-sft-v1 val using vLLM n-way decoding."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
from time import perf_counter
from typing import Any

from src.tasks.ball_refiner_3d.post_training.dataset import sha256_file
from src.tasks.event_vlm.contact_tool import (
    THINK_END,
    ContactToolError,
    contact_template_options,
    parse_contact_tool,
)
from src.tasks.event_vlm.sft.adapters import ModelAdapter, video_payloads
from src.tasks.event_vlm.sft.chat import Example, prepare_chat
from src.tasks.event_vlm.sft.release import Release
from src.tasks.event_vlm.vlm_inputs import EVALUATION_MODEL_SPECS
from src.utils.inference_benchmark_inputs import read_pinned_bytes
from src.utils.io import write_json_atomic

from .model_files import model_files_sha256, model_snapshot, model_source
from .runner import EvaluationInputs, validation_rows
from .scoring import Prediction, parse_prediction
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


def _parse_sample(raw_text: str, *, enable_thinking: bool = False) -> Prediction:
    cleaned = raw_text.replace("<|im_end|>", "").replace("<|endoftext|>", "")
    if enable_thinking:
        if "<think>" in cleaned or cleaned.count(THINK_END) != 1:
            return Prediction("parse_error")
        cleaned = cleaned.split(THINK_END, 1)[1].strip()
    try:
        return parse_prediction(parse_contact_tool(cleaned))
    except ContactToolError:
        return Prediction("parse_error")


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
        "invalid_labels": sum(int(row["invalid_labels"]) for row in rows),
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
        parsed = [_parse_sample(text, enable_thinking=enable_thinking) for text in samples]
        parse_errors = sum(p.status == "parse_error" for p in parsed)
        valid = [
            (p.label.status, p.label.kind, p.label.subtype)
            for p in parsed
            if p.label is not None
        ]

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
            "invalid_labels": sum(p.status == "invalid_label" for p in parsed),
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
    expected_model_files_sha256: str | None = None,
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
    snapshot = model_snapshot(cache, model)
    model_path = model_source(
        snapshot,
        checkpoint,
        model=model,
        expected_model_files_sha256=expected_model_files_sha256,
    )

    from vllm import LLM, SamplingParams  # type: ignore[import-not-found]
    from vllm.multimodal.video import (  # type: ignore[import-not-found]
        VIDEO_LOADER_REGISTRY,
    )

    release = Release.load(dataset, inputs_root, dataset_sha256)
    rows = validation_rows(release, "val", limit=None)
    eval_inputs = EvaluationInputs()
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
            sample_rows.append({**_sample_reference(row), "samples": texts})

    ks = tuple(k for k in (1, 2, 4, 8, 16) if k <= n_samples)
    summary = score_pass_at_k_rows(sample_rows, ks=ks, enable_thinking=enable_thinking)
    summary.update(
        {
            "model": model,
            "base_revision": EVALUATION_MODEL_SPECS[model].revision,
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
    if expected_model_files_sha256 is not None:
        summary["model_files_sha256"] = expected_model_files_sha256

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "samples.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sample_rows),
        encoding="utf-8",
    )
    write_json_atomic(output_dir / "summary.json", summary)
    return summary


def _lora_files(adapter_dir: Path, model: str) -> tuple[dict[str, Any], dict[str, str]]:
    spec = EVALUATION_MODEL_SPECS[model]
    identity = (spec.repo_id, spec.revision)
    config_path = adapter_dir / "adapter_config.json"
    raw_config = config_path.read_bytes()
    config = json.loads(raw_config)
    if (
        not isinstance(config, dict)
        or (config.get("base_model_name_or_path"), config.get("revision")) != identity
    ):
        raise ValueError(
            f"LoRA base model or revision differs from the selected model: {adapter_dir}"
        )

    files = {config_path.name: hashlib.sha256(raw_config).hexdigest()}
    metadata_path = adapter_dir / "adapter_metadata.json"
    if metadata_path.exists():
        raw_metadata = metadata_path.read_bytes()
        metadata = json.loads(raw_metadata)
        pairs = (
            ("base_model", "base_revision"),
            ("base_model_name_or_path", "revision"),
        )
        declared = [
            (metadata.get(repo), metadata.get(revision))
            for repo, revision in pairs
            if isinstance(metadata, dict) and (repo in metadata or revision in metadata)
        ]
        if not declared or any(pair != identity for pair in declared):
            raise ValueError(
                f"LoRA metadata base model or revision differs from the selected model: {adapter_dir}"
            )
        files[metadata_path.name] = hashlib.sha256(raw_metadata).hexdigest()
    weights = adapter_dir / "adapter_model.safetensors"
    files[weights.name] = sha256_file(weights)
    return config, files


def _apply_lora_inplace(
    model: Any, adapter_dir: Path, cfg: dict[str, Any], weights_sha256: str
) -> dict[str, Any]:
    """Merge a PEFT LoRA adapter into base model weights in-place and return CPU backups."""
    import torch
    from safetensors.torch import load

    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    scaling = alpha / float(r)
    weights = load(
        read_pinned_bytes(adapter_dir / "adapter_model.safetensors", weights_sha256)
    )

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


def _sample_reference(row: Example) -> dict[str, Any]:
    return {
        "candidate_id": row.candidate.candidate_id,
        "source": row.candidate.source,
        "gt_status": row.label.status,
        "gt_kind": row.label.kind,
        "gt_subtype": row.label.subtype,
    }


def _read_saved_samples(
    path: Path, references: Mapping[str, dict[str, Any]], n_samples: int
) -> tuple[dict[str, dict[str, Any]], int]:
    saved: dict[str, dict[str, Any]] = {}
    complete_end = 0
    if not path.exists():
        return saved, complete_end
    with path.open("rb") as handle:
        for line in handle:
            if not line.endswith(b"\n"):
                break
            rec = json.loads(line)
            cid = rec.get("candidate_id") if isinstance(rec, dict) else None
            if not isinstance(cid, str) or cid not in references or cid in saved:
                raise ValueError(
                    f"Unexpected or duplicate pass-at-k sample candidate: {cid}"
                )
            samples = rec.get("samples")
            if (
                not isinstance(samples, list)
                or len(samples) != n_samples
                or any(not isinstance(sample, str) for sample in samples)
                or rec != {**references[cid], "samples": samples}
            ):
                raise ValueError(
                    f"Saved pass-at-k sample row differs from the request: {cid}"
                )
            saved[cid] = rec
            complete_end += len(line)
    return saved, complete_end


@dataclass(frozen=True)
class _AdapterRun:
    output: Path
    adapter: Path
    config: dict[str, Any]
    request: dict[str, Any]
    saved: dict[str, dict[str, Any]]
    complete_end: int


def _prepare_adapter_runs(
    output_dir: Path,
    adapter_specs: Sequence[tuple[str, Path]],
    model: str,
    base_request: dict[str, Any],
    references: Mapping[str, dict[str, Any]],
) -> list[_AdapterRun]:
    runs = []
    for name, adapter_dir in adapter_specs:
        adapter_dir = adapter_dir.resolve(strict=True)
        config, files = _lora_files(adapter_dir, model)
        out = output_dir / name
        request = {
            **base_request,
            "adapter_name": name,
            "adapter_dir": str(adapter_dir),
            "adapter_files_sha256": files,
        }
        samples_path = out / "samples.jsonl"
        request_path = out / "run_request.json"
        if request_path.exists():
            if json.loads(request_path.read_bytes()) != request:
                raise ValueError(
                    f"Saved pass-at-k run_request.json differs for adapter {name}"
                )
        elif samples_path.exists():
            raise ValueError(
                f"Existing pass-at-k samples for {name} require run_request.json"
            )
        saved, complete_end = _read_saved_samples(
            samples_path, references, request["sampling"]["n"]
        )
        runs.append(_AdapterRun(out, adapter_dir, config, request, saved, complete_end))
    return runs


def _load_transformers_model(
    snapshot: Path, model_id: str, cache: Path
) -> tuple[Any, ModelAdapter, set[int]]:
    import torch
    from transformers import AutoModelForImageTextToText

    adapter = ModelAdapter.load(model_id, cache, contact_tool=True)
    tokenizer_eos = adapter.inputs.tokenizer.eos_token_id
    eos_ids: set[int] = set()
    gen_cfg_path = snapshot / "generation_config.json"
    generation_eos = (
        json.loads(gen_cfg_path.read_bytes()).get("eos_token_id")
        if gen_cfg_path.exists()
        else None
    )
    for eos in (tokenizer_eos, generation_eos):
        if isinstance(eos, int):
            eos_ids.add(eos)
        elif isinstance(eos, list):
            eos_ids.update(int(x) for x in eos)
    if not eos_ids:
        raise ValueError("The fixed model has no EOS token for pass-at-k decoding")
    base_model = AutoModelForImageTextToText.from_pretrained(
        snapshot,
        trust_remote_code=EVALUATION_MODEL_SPECS[model_id].trust_remote_code,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        local_files_only=True,
        use_safetensors=True,
    )
    base_model.eval()
    return base_model, adapter, eos_ids


def _write_missing_samples(
    run: _AdapterRun,
    rows: Sequence[Example],
    references: Mapping[str, dict[str, Any]],
    release: Release,
    eval_inputs: EvaluationInputs,
    base_model: Any,
    adapter: ModelAdapter,
    eos_ids: set[int],
) -> None:
    import torch

    backups = _apply_lora_inplace(
        base_model,
        run.adapter,
        run.config,
        run.request["adapter_files_sha256"]["adapter_model.safetensors"],
    )
    sampling = run.request["sampling"]
    started = perf_counter()
    try:
        with (run.output / "samples.jsonl").open("a+b") as handle:
            handle.truncate(run.complete_end)
            for idx, row in enumerate(rows):
                cid = row.candidate.candidate_id
                if cid in run.saved:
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
                    max_length=run.request["max_length"],
                    enable_thinking=run.request["enable_thinking"],
                    contact_tool=True,
                )
                seed_material = f"{sampling['seed']}\0{cid}".encode()
                cand_seed = int.from_bytes(
                    hashlib.sha256(seed_material).digest()[:4], "big"
                )
                texts = _decode_n_from_prefill(
                    base_model,
                    adapter.inputs.tokenizer,
                    encoded.batch,
                    n_samples=sampling["n"],
                    temperature=sampling["temperature"],
                    top_p=sampling["top_p"],
                    top_k=sampling["top_k"],
                    max_new_tokens=sampling["max_new_tokens"],
                    eos_ids=eos_ids,
                    seed=cand_seed,
                )
                rec = {**references[cid], "samples": texts}
                handle.write((json.dumps(rec, ensure_ascii=False) + "\n").encode())
                handle.flush()
                run.saved[cid] = rec
                if (idx + 1) % 50 == 0 or (idx + 1) == len(rows):
                    elapsed = perf_counter() - started
                    print(
                        f"[{run.output.name}] {idx + 1}/{len(rows)} ({elapsed:.1f}s)",
                        flush=True,
                    )
    finally:
        _restore_lora_backups(base_model, backups)
        torch.cuda.empty_cache()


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
    """Run or resume pinned Transformers pass@k requests sharing one base model."""
    labels = [name for name, _ in adapter_specs]
    if (
        not labels
        or len(set(labels)) != len(labels)
        or any(
            not name or name in (".", "..") or Path(name).name != name
            for name in labels
        )
    ):
        raise ValueError(
            "Require unique, nonempty adapter names without path components"
        )
    if n_samples < 1:
        raise ValueError("Pass-at-k requires at least one sample")

    release = Release.load(dataset, inputs_root, dataset_sha256)
    rows = validation_rows(release, "val", limit=limit)
    references = {row.candidate.candidate_id: _sample_reference(row) for row in rows}
    eval_inputs = EvaluationInputs()
    snapshot = model_snapshot(cache, model_id)
    spec = EVALUATION_MODEL_SPECS[model_id]
    sampling = {
        "n": n_samples,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "seed": seed,
        "max_new_tokens": max_new_tokens,
    }
    base_request = {
        "schema_version": "event_vlm.transformers_pass_at_k.v1",
        "engine": "transformers",
        "model": spec.repo_id,
        "revision": spec.revision,
        "model_files_sha256": model_files_sha256(cache, model_id, None),
        "dataset_sha256": dataset_sha256,
        "split": "val",
        "limit": limit,
        "candidate_order_sha256": hashlib.sha256(
            json.dumps(list(references)).encode()
        ).hexdigest(),
        "inputs": eval_inputs.model_dump(mode="json"),
        "answer_format": "tool_call",
        "enable_thinking": False,
        "max_length": max_length,
        "sampling": sampling,
    }
    ks = tuple(k for k in (1, 2, 4, 8, 16) if k <= n_samples)
    all_summaries: dict[str, Any] = {}
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / ".pass-at-k.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        runs = _prepare_adapter_runs(
            output_dir, adapter_specs, model_id, base_request, references
        )
        runtime = None
        for run in runs:
            request_path = run.output / "run_request.json"
            if not request_path.exists():
                write_json_atomic(request_path, run.request)

            if len(run.saved) < len(rows):
                if runtime is None:
                    runtime = _load_transformers_model(snapshot, model_id, cache)
                _write_missing_samples(
                    run, rows, references, release, eval_inputs, *runtime
                )
            else:
                with (run.output / "samples.jsonl").open("r+b") as handle:
                    handle.truncate(run.complete_end)

            ordered_rows = [run.saved[cid] for cid in references]
            summary = score_pass_at_k_rows(ordered_rows, ks=ks)
            name = run.output.name
            summary.update(
                {
                    "model": model_id,
                    "base_revision": spec.revision,
                    "adapter_name": name,
                    "adapter_dir": str(run.adapter),
                    "dataset_sha256": dataset_sha256,
                    "engine": "transformers",
                    "sampling": sampling,
                }
            )
            write_json_atomic(run.output / "summary.json", summary)
            all_summaries[name] = summary
            print(
                f"=== DONE [{name}] web_kind@16={summary['by_source'].get('web_annotation', {}).get('kind', {}).get('pass@16')} "
                f"web_sub@16={summary['by_source'].get('web_annotation', {}).get('subtype', {}).get('pass@16')} ===",
                flush=True,
            )

        write_json_atomic(output_dir / "all_summaries.json", all_summaries)
    return all_summaries
