"""Scoped probes for one eager, single-threaded Qwen4 5.27.1 diagnostic job."""

from __future__ import annotations

import inspect
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from .inputs import Row


@contextmanager
def convolutions(
    lm: Any, length: int, chunk: int, *, force_reference: bool
) -> Iterator[list[Row]]:
    """Observe actual reference calls, including those hidden by warning_once."""
    from transformers.models.qwen4_moe import modeling_qwen4_moe as modeling

    original = modeling.causal_conv1d_fn
    wrapper = original
    if isinstance(wrapper, nn.Module):
        wrapper = inspect.getclosurevars(wrapper.forward).nonlocals["func"]
    bindings = inspect.getclosurevars(wrapper).nonlocals
    reference = bindings["torch_function"]
    implementation = bindings["implementation"]
    owners = {}
    for i, layer in enumerate(lm.layers):
        if layer.layer_type == "linear_attention":
            owners[layer.linear_attn.conv1d.weight.data_ptr()] = (i, "GDN")
        if layer.ple is not None:
            owners[layer.ple.conv1d.weight.data_ptr()] = (i, "PLE")
    calls: list[Row] = []
    tails: dict[int, Tensor] = {}
    offsets = dict.fromkeys(owners, 0)
    conv1d = F.conv1d

    def probe(x: Tensor, weight: Tensor, bias: Tensor | None, **kwargs: Any) -> Tensor:
        key = weight.data_ptr()
        layer, kind = owners[key]
        start = offsets[key]
        size = min(chunk, length - start)
        prefix = x.shape[-1] - size
        dilation = kwargs.get("dilation", 1)
        history = (weight.shape[-1] - 1) * dilation
        # GDN may store one extra token. Only the receptive field is required.
        matches = None
        if start:
            matches = prefix >= history and torch.equal(
                x[..., prefix - history : prefix], tails[key]
            )
        tails[key] = x[..., -history:].clone()
        offsets[key] += size
        used_reference = False

        def observed(*args: Any, **kw: Any) -> Tensor:
            nonlocal used_reference
            used_reference = True
            return conv1d(*args, **kw)

        # The pinned torch_function calls F.conv1d, the extension does not.
        with patch.object(F, "conv1d", observed):
            y = (reference if force_reference else original)(x, weight, bias, **kwargs)
        if (force_reference or implementation is reference) and not used_reference:
            raise RuntimeError("Failed to observe the reference convolution")
        calls.append(
            dict(
                layer=layer,
                kind=kind,
                start=start,
                tokens=size,
                prefix=prefix,
                prefix_matches=matches,
                shape=list(x.shape),
                stride=list(x.stride()),
                device=str(x.device),
                dtype=str(x.dtype),
                weight=list(weight.shape),
                bias=bias is not None,
                activation=kwargs.get("activation"),
                dilation=dilation,
                kwargs=sorted(kwargs),
                implementation="torch" if used_reference else implementation.__module__,
                forced=force_reference,
            )
        )
        return y

    with patch.object(modeling, "causal_conv1d_fn", probe):
        yield calls
    if not calls or any(n != length for n in offsets.values()):
        raise RuntimeError("Incomplete GDN/PLE convolution trace")


def _packed_attention(
    sdpa: Any, q: Tensor, k: Tensor, v: Tensor, mask: Tensor, budget: int, scale: float
) -> Tensor:
    """Same selected KV set, same key order for both strict SDPA backends.

    An arbitrary boolean QSA mask cannot be sent to CUDA Flash SDPA. The
    unpruned prefix is causal. Group later queries by visible key count and
    gather only those keys, bounding scratch space to 32 queries at a time.
    """
    length = q.size(2)
    if (
        q.shape != k.shape
        or k.shape != v.shape
        or q.size(0) != 1
        or mask.shape != (1, 1, length, length)
        or mask.dtype != torch.bool
    ):
        raise ValueError("Expected expanded Qwen4 heads and a boolean full QSA mask")
    allowed = mask[0, 0]
    prefix = min(budget, length)
    triangle = torch.ones(prefix, prefix, device=q.device, dtype=torch.bool).tril()
    if (
        not torch.equal(allowed[:prefix, :prefix], triangle)
        or allowed[:prefix, prefix:].any()
    ):
        raise ValueError("Invalid causal QSA prefix")
    result = torch.empty_like(q)
    result[:, :, :prefix] = sdpa(
        q[:, :, :prefix],
        k[:, :, :prefix],
        v[:, :, :prefix],
        is_causal=True,
        scale=scale,
    )
    counts = allowed[prefix:].sum(-1, dtype=torch.int32)
    # At most three tokens from the unfinished group are appended.
    if ((counts < budget) | (counts >= budget + 4)).any():
        raise ValueError("Invalid number of selected QSA keys")
    keys, values = (t[0].transpose(0, 1) for t in (k, v))
    for count in counts.unique().tolist():
        rows = torch.where(counts == count)[0] + prefix
        columns = allowed.index_select(0, rows).nonzero()[:, 1].reshape(-1, count)
        for ids, selected in zip(rows.split(32), columns.split(32), strict=True):
            out = sdpa(
                q[0].transpose(0, 1)[ids].unsqueeze(2),
                keys[selected].transpose(1, 2),
                values[selected].transpose(1, 2),
                scale=scale,
            )
            result[0].transpose(0, 1)[ids] = out.squeeze(2)
    return result


@contextmanager
def packed_sdpa(lm: Any, backend: SDPBackend) -> Iterator[Row]:
    """Change only the backend between two otherwise identical whole passes."""
    original = F.scaled_dot_product_attention
    counts: Row = dict(backend=backend.name, vision_calls=0, packed_qsa_calls=0)

    def run(q: Tensor, k: Tensor, v: Tensor, **kwargs: Any) -> Tensor:
        mask = kwargs.get("attn_mask")
        if mask is None:
            counts["vision_calls"] += 1
            return original(q, k, v, **kwargs)
        if kwargs["dropout_p"] or kwargs["is_causal"] or kwargs.get("enable_gqa"):
            raise ValueError("Unexpected Qwen4 QSA options")
        counts["packed_qsa_calls"] += 1
        return _packed_attention(
            original, q, k, v, mask, lm.config.indexer_budget, kwargs["scale"]
        )

    with sdpa_kernel(backend), patch.object(F, "scaled_dot_product_attention", run):
        yield counts
    expected = sum(layer.layer_type == "indexed_attention" for layer in lm.layers)
    if not counts["vision_calls"] or counts["packed_qsa_calls"] != expected:
        raise RuntimeError("Incomplete full SDPA comparison")
