"""Numerical controls for dense LM streams and noncausal vision attention."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from functools import partial
from typing import Any
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel

from . import encoders
from .backbones import Backbone
from .diagnostics import perturb, profile
from .inputs import Batch, Row
from .prefill import differences, full_forward, prefill


@contextmanager
def attention(query_chunk: int | None = None) -> Iterator[Counter[str]]:
    """Single backend per call. Vision controls split queries only, never KV."""
    original = F.scaled_dot_product_attention
    calls: Counter[str] = Counter()

    def run(q: Tensor, k: Tensor, v: Tensor, **kwargs: Any) -> Tensor:
        masked = kwargs.get("attn_mask") is not None
        if query_chunk and (
            masked or kwargs.get("is_causal") or kwargs.get("dropout_p")
        ):
            raise ValueError("Expected unmasked noncausal vision attention")
        parts = q.split(query_chunk, dim=-2) if query_chunk else (q,)
        if q.is_cuda:
            backend = (
                SDPBackend.EFFICIENT_ATTENTION if masked else SDPBackend.FLASH_ATTENTION
            )
            with sdpa_kernel(backend):
                outputs = [original(x, k, v, **kwargs) for x in parts]
            calls[backend.name] += len(outputs)
        else:
            outputs = [original(x, k, v, **kwargs) for x in parts]
            calls["cpu"] += len(outputs)
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=-2)

    with patch.object(F, "scaled_dot_product_attention", run):
        yield calls
    if not calls:
        raise RuntimeError("No SDPA calls observed")


def timed(fn: Callable[[], Tensor]) -> tuple[Tensor, Row]:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    with attention() as calls:
        result = fn()
    torch.cuda.synchronize()
    return result, dict(
        seconds=time.monotonic() - start,
        peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
        sdpa_calls=dict(calls),
    )


def _record(
    storage: list[list[Tensor]],
    index: int,
    offload: bool,
    module: Any,
    args: Any,
    out: Any,
) -> None:
    # DINOv3 emits a list per crop, V-JEPA a tuple (tokens, attention).
    x = out if isinstance(out, Tensor) else out[0]
    storage[index].append(
        x.detach().to("cpu", copy=True) if offload else x.detach().clone()
    )


@contextmanager
def capture(blocks: Any, *, offload: bool = True) -> Iterator[list[list[Tensor]]]:
    with ExitStack() as stack:
        storage: list[list[Tensor]] = [[] for _ in blocks]
        for index, block in enumerate(blocks):
            stack.enter_context(
                block.register_forward_hook(partial(_record, storage, index, offload))
            )
        yield storage
        if not storage or not all(storage):
            raise RuntimeError("Missing encoder or LM layer output")


def lm_controls(model: Any, batch: Batch, chunk: int) -> Row:
    """Reuse E001's layer profiles, BF16 noise and teacher-forced layer inputs."""
    lm = model.language_model
    length = batch["input_ids"].shape[1]
    embeddings: list[Tensor] = []
    positions: list[Tensor] = []

    def observe(module: Any, args: Any, kwargs: Row) -> None:
        embeddings.append(kwargs["inputs_embeds"].cpu())
        positions.append(kwargs["position_ids"][-3:].cpu())

    with (
        capture(lm.layers) as ref,
        lm.register_forward_pre_hook(observe, with_kwargs=True),
    ):
        full = full_forward(model, batch)
    original = embeddings.pop()
    rope = positions.pop()
    report: Row = {}
    cursor = end = 0

    def replay(i: int, module: Any, args: Any) -> tuple[Tensor]:
        # Retain each layer's own cached prefix while suppressing upstream drift.
        previous = ref[i - 1][0][:, cursor : cursor + args[0].shape[1]]
        return (previous.to(args[0]),)

    def reset(module: Any, args: Any, kwargs: Row) -> None:
        nonlocal cursor, end
        cursor = end
        x = kwargs["inputs_embeds"]
        end += x.shape[1]
        kwargs["inputs_embeds"] = original[:, cursor:end].to(x)

    def noise(module: Any, args: Any, kwargs: Row) -> None:
        kwargs["inputs_embeds"] = perturb(kwargs["inputs_embeds"])

    for mode in ("split", "isolated", "one_ulp"):
        with ExitStack() as stack:
            if mode == "isolated":
                stack.enter_context(
                    lm.register_forward_pre_hook(reset, with_kwargs=True)
                )
                for i, layer in enumerate(lm.layers):
                    if i:
                        stack.enter_context(
                            layer.register_forward_pre_hook(partial(replay, i))
                        )
            elif mode == "one_ulp":
                stack.enter_context(
                    lm.register_forward_pre_hook(noise, with_kwargs=True)
                )
            else:
                stack.enter_context(
                    lm.register_forward_pre_hook(observe, with_kwargs=True)
                )
            trial = stack.enter_context(capture(lm.layers))
            actual = (
                full_forward(model, batch)
                if mode == "one_ulp"
                else prefill(model, batch, chunk)
            )
        rows = []
        for i, values in enumerate(trial):
            rows.append(
                dict(
                    layer=i,
                    kind=lm.config.layer_types[i],
                    **profile(ref[i][0], torch.cat(values, dim=1), chunk),
                )
            )
            values.clear()
        report[mode] = dict(
            all_tokens=profile(full, actual, chunk),
            layers=rows,
            video=differences(
                full[batch["mm_token_type_ids"] == 2],
                actual[batch["mm_token_type_ids"] == 2],
            ),
        )
    if end != length or sum(e.shape[1] for e in embeddings) != length:
        raise RuntimeError("Misaligned LM inputs")
    report.update(
        positions_equal=torch.equal(rope, torch.cat(positions, dim=-1)),
        embeddings=profile(original, torch.cat(embeddings, dim=1), chunk),
    )
    return report


def encoder_controls(config: Backbone, model: Any, rgb: Tensor) -> Row:
    """Compare identical image batches / temporal windows, including edge times."""
    blocks = model.pretrained.blocks if config.name == "da3" else model.blocks
    rows = []
    full = torch.empty(config.spec.shape(len(rgb)), dtype=torch.bfloat16)
    stride = config.spec.frame_stride
    spans = (
        {
            s: (left, right)
            for s, _, left, right in encoders.windows(len(rgb), config.chunk)
        }
        if stride == 2
        else {}
    )

    def pair(start: int, end: int) -> Tensor:
        # Keep only this window on the A100. Avoid copying all layers of
        # every 43k-token V-JEPA window to the host for a reduction.
        with capture(blocks, offload=False) as whole, attention() as uncut:
            a = encoders.forward(config, model, rgb[start:end])
        with capture(blocks, offload=False) as split, attention(1024) as sliced:
            b = encoders.forward(config, model, rgb[start:end])
        left, right = spans.get(start, (start, end))
        full[left // stride : (right + stride - 1) // stride].copy_(
            a[(left - start) // stride : (right - start + stride - 1) // stride]
        )
        rows.append(
            dict(
                start=start,
                end=end,
                sdpa_full=dict(uncut),
                sdpa_split=dict(sliced),
                layers=[
                    dict(layer=i, **differences(x[0], y[0]))
                    for i, (x, y) in enumerate(zip(whole, split, strict=True))
                ],
            )
        )
        return b

    trial, details = encoders.encode_video(config, len(rgb), pair)
    return dict(
        query_chunk=1024, all_tokens=differences(full, trial), by_window=rows, **details
    )
