"""One unpadded video per causal stream, using the Qwen4 5.27.1 cache API."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from typing import Any

import torch
from torch import Tensor, nn

from .inputs import Batch


def _vision(model: Any, batch: Batch, device: torch.device, group: int = 1) -> Tensor:
    grid = batch["video_grid_thw"]
    ((_, h, w),) = grid.tolist()
    patches = []
    for pixels in batch["pixel_values_videos"].split(group * h * w):
        patch_grid = grid.new_tensor([[len(pixels) // (h * w), h, w]], device=device)
        output = model.visual(
            pixels.to(device, model.visual.dtype), grid_thw=patch_grid
        )
        patches.append(output.pooler_output.cpu())
    return torch.cat(patches)


def prefill(model: Any, batch: Batch, chunk: int) -> Tensor:
    """Return all final mixed LM states on CPU (including text for comparison)."""
    with torch.inference_mode():
        return _stream(model, batch, chunk)


def _stream(model: Any, batch: Batch, chunk: int) -> Tensor:
    from transformers import DynamicCache, StaticCache

    lm = model.language_model
    dense = lm.config.model_type == "qwen3_5_text"
    if (
        chunk <= 0
        or chunk % 64
        or (not dense and lm.config.indexer_compress_ratio != 4)
    ):
        raise ValueError("Align chunks with GDN (64) and QSA (4)")
    ids = batch["input_ids"]
    if ids.shape[0] != 1 or not batch["attention_mask"].all():
        raise ValueError("Expected one unpadded video")
    device = lm.embed_tokens.weight.device
    # Cached generation positions would advance linearly even inside the video.
    positions, _ = model.get_rope_index(
        ids,
        mm_token_type_ids=batch["mm_token_type_ids"],
        video_grid_thw=batch["video_grid_thw"],
    )
    video = _vision(model, batch, device, group=8 if dense else 1)
    # Keep the candidate dimension identical even on the first call. A shorter
    # topk vector can break ties differently (see the zero-indexer test).
    cache = (
        DynamicCache(config=lm.config)
        if dense
        else StaticCache(config=lm.config, max_cache_len=ids.shape[1])
    )
    cursor = 0
    result = []
    for start in range(0, ids.shape[1], chunk):
        part = slice(start, start + chunk)
        tokens = ids[:, part].to(device)
        mask = batch["mm_token_type_ids"][:, part] == 2
        end = cursor + int(mask.sum())
        embeds = lm.embed_tokens(tokens)
        embeds[mask.to(device)] = video[cursor:end].to(device, embeds.dtype)
        cursor = end
        output = lm(
            inputs_embeds=embeds,
            **({} if dense else {"ple_input_ids": tokens}),
            position_ids=positions[:, :, part].to(device),
            cache=cache,
            use_cache=True,
            output_hidden_states=False,
        )
        if (
            output.cache is not cache
            or cache.get_seq_length() != start + tokens.shape[1]
        ):
            raise RuntimeError("Qwen cache lost its prefix")
        result.append(output.last_hidden_state.cpu())
    if cursor != len(video):
        raise ValueError("Unconsumed video patches")
    return torch.cat(result, dim=1)


def full_forward(model: Any, batch: Batch) -> Tensor:
    device = model.language_model.embed_tokens.weight.device
    with torch.inference_mode():
        output = model(
            **{k: v.to(device) for k, v in batch.items()},
            use_cache=False,
            output_hidden_states=False,
        )
    return output.last_hidden_state.cpu()


@contextmanager
def selections(model: Any) -> Iterator[dict[int, list[Tensor]]]:
    """Keep the first physical token of each selected complete group, never the forced tail."""
    trace: dict[int, list[Tensor]] = {}

    def capture(module: nn.Module, args: tuple[Any, ...], output: Tensor) -> None:
        first = output[0, :, : module.token_budget : module.compress_ratio]
        trace[module.layer_idx].append(first.to("cpu", copy=True).contiguous())

    with ExitStack() as stack:
        for layer in model.language_model.layers:
            if layer.layer_type == "indexed_attention":
                indexer = layer.self_attn.indexer
                trace[indexer.layer_idx] = []
                stack.enter_context(indexer.register_forward_hook(capture))
        if not trace:
            raise ValueError("No QSA layers")
        yield trace


def overlap(reference: list[Tensor], split: list[Tensor]) -> float:
    """Micro-averaged set recall. Ignore order and -1 padding in both passes."""
    left, right = torch.cat(reference).sort().values, torch.cat(split).sort().values
    valid = left >= 0
    if not torch.equal(valid, right >= 0) or not valid.any():
        raise ValueError("Inconsistent number of selected QSA groups")
    indices = torch.searchsorted(right, left).clamp_max(left.shape[-1] - 1)
    return float(((right.gather(1, indices) == left) & valid).sum() / valid.sum())


def differences(a: Tensor, b: Tensor) -> dict[str, float]:
    if a.shape != b.shape or not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("Hidden states must be finite and aligned")
    a, b = a.float(), b.float()
    cosine = torch.nn.functional.cosine_similarity(a, b, dim=-1)
    return dict(
        max_abs=float((a - b).abs().max()),
        mean_cosine=float(cosine.mean()),
        min_cosine=float(cosine.min()),
    )
