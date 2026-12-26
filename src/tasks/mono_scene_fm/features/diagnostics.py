"""S1-only paired controls. Never write or reuse an extraction result."""

from __future__ import annotations

import time
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn.attention import SDPBackend

from .diagnostic_kernels import convolutions, packed_sdpa
from .inputs import Batch, Row
from .prefill import differences, full_forward, overlap, prefill

PROBE_COSINE = 0.99
SEED = 4891


@dataclass
class Trace:
    final: Tensor
    outputs: dict[str, Tensor]
    indices: dict[int, Tensor]
    run: Row


def perturb(embeddings: Tensor) -> Tensor:
    """One adjacent BF16 step per coordinate, without touching global RNG."""
    x = embeddings.cpu().bfloat16()
    signs = torch.randint(2, x.shape, generator=torch.Generator().manual_seed(SEED))
    towards = torch.where(signs.bool(), torch.inf, -torch.inf).bfloat16()
    delta = torch.nextafter(x, towards).float() - x.float()
    return embeddings + delta.to(embeddings)


def measure(
    model: Any,
    batch: Batch,
    chunk: int | None = None,
    *,
    layers: bool = False,
    perturb_input: bool = False,
    fixed_qsa: Trace | None = None,
    same_input: Trace | None = None,
    isolate: bool = False,
    force_reference: bool = False,
    backend: SDPBackend | None = None,
) -> Trace:
    """Instrument the actual S1 forwards. Keep all long-lived tensors on CPU."""
    lm = model.language_model
    length = batch["input_ids"].shape[1]
    cuda = lm.embed_tokens.weight.is_cuda
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    begin = time.monotonic()
    outputs: dict[str, Tensor] = {}
    indices: dict[int, Tensor] = {}
    start = end = 0
    written: dict[str, int] = {}

    def save(key: str, x: Tensor) -> None:
        if written.get(key, 0) != start or x.shape[:2] != (1, end - start):
            raise RuntimeError(f"Misaligned {key} trace at {start}")
        if start == 0:
            outputs[key] = torch.empty((1, length, x.shape[-1]), dtype=x.dtype)
        outputs[key][:, start:end].copy_(x)
        written[key] = end

    def inputs(
        module: nn.Module, args: tuple[Any, ...], kw: Row
    ) -> tuple[tuple[Any, ...], Row]:
        nonlocal start, end
        x = kw["inputs_embeds"]
        start, end = end, end + x.shape[1]
        if same_input is not None:
            x = same_input.outputs["embeddings"][:, start:end].to(x)
        if perturb_input:
            x = perturb(x)
        kw["inputs_embeds"] = x
        save("embeddings", x)
        save("positions", kw["position_ids"][-3:].permute(1, 2, 0))
        save("ple_ids", kw["ple_input_ids"].unsqueeze(-1))
        return args, kw

    def replay_layer(
        i: int, module: nn.Module, args: tuple[Tensor, ...]
    ) -> tuple[Tensor]:
        # Keep the layer's own cache. Reset only drift from earlier layers.
        assert same_input is not None
        previous = same_input.outputs[f"layer_{i - 1}"][:, start:end]
        return (previous.to(args[0]),)

    def capture(key: str, module: nn.Module, args: Any, result: Any) -> None:
        save(key, result[0] if isinstance(result, tuple) else result)

    def select(module: Any, args: Any, result: Tensor) -> Tensor:
        i = module.layer_idx
        # StaticCache and the unpadded reference both use absolute KV indices.
        # Replay the complete tensor, including -1 slots and the partial group.
        if fixed_qsa is not None:
            replay = fixed_qsa.indices[i][:, start:end]
            if replay.shape != result.shape:
                raise ValueError("Unexpected QSA index shape")
            result = replay.to(result)
        save(f"qsa_{i}", result)
        return result

    with ExitStack() as stack:
        calls = stack.enter_context(
            convolutions(lm, length, chunk or length, force_reference=force_reference)
        )
        sdpa = (
            stack.enter_context(packed_sdpa(lm, backend))
            if backend is not None
            else None
        )
        stack.enter_context(lm.register_forward_pre_hook(inputs, with_kwargs=True))
        for i, layer in enumerate(lm.layers):
            if layer.layer_type == "indexed_attention":
                attention = layer.self_attn
                stack.enter_context(attention.indexer.register_forward_hook(select))
            else:
                attention = layer.linear_attn
            if isolate and i:
                stack.enter_context(
                    layer.register_forward_pre_hook(partial(replay_layer, i))
                )
            if layers:
                for name, submodule in (
                    ("layer", layer),
                    ("attention", attention),
                    ("ple", layer.ple),
                ):
                    if submodule is not None:
                        hook = partial(capture, f"{name}_{i}")
                        stack.enter_context(submodule.register_forward_hook(hook))
        final = (
            full_forward(model, batch)
            if chunk is None
            else prefill(model, batch, chunk)
        )

    if end != length or any(n != length for n in written.values()):
        raise RuntimeError("Incomplete diagnostic trace")
    for i, layer in enumerate(lm.layers):
        if layer.layer_type == "indexed_attention":
            indices[i] = outputs.pop(f"qsa_{i}")
    run: Row = dict(
        chunk=chunk,
        convolutions=calls,
        packed_sdpa=sdpa,
        forced_qsa=fixed_qsa is not None,
        shared_embeddings=same_input is not None,
        isolated_layers=isolate,
        perturbation_seed=SEED if perturb_input else None,
    )
    if cuda:
        torch.cuda.synchronize()
        run.update(
            peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),
        )
    run["seconds"] = time.monotonic() - begin
    return Trace(final, outputs, indices, run)


def profile(a: Tensor, b: Tensor, chunk: int, *, per_token: bool = False) -> Row:
    """Compare individual tokens. A layer's four residual branches are flattened."""
    if a.shape != b.shape or a.ndim != 3 or a.shape[0] != 1:
        raise ValueError("Expected two aligned [1, length, width] outputs")
    metrics = []
    for left, right in zip(a[0].split(512), b[0].split(512), strict=True):
        x, y = left.float(), right.float()
        maximum = (x - y).abs().amax(-1)
        cosine = torch.nn.functional.cosine_similarity(x, y, dim=-1).clamp(-1, 1)
        metrics.append(torch.stack((maximum, cosine.masked_fill(maximum == 0, 1))))
    values = torch.cat(metrics, dim=1)
    if not torch.isfinite(values).all():
        raise ValueError("Non-finite diagnostic metrics")
    maximum, cosine = values

    def summary(stop: int) -> Row:
        return dict(
            max_abs=float(maximum[:stop].max()),
            mean_cosine=float(cosine[:stop].mean()),
            min_cosine=float(cosine[:stop].min()),
            changed_tokens=int(maximum[:stop].count_nonzero()),
        )

    row = summary(len(maximum))
    row["first_chunk"] = summary(chunk)
    row["mean_cosine_64"] = [float(x.mean()) for x in cosine.split(64)]
    row["max_abs_64"] = [float(x.max()) for x in maximum.split(64)]
    if per_token:
        row.update(cosine_by_token=cosine.tolist(), max_abs_by_token=maximum.tolist())
    return row


def compare_traces(
    lm: Any,
    batch: Batch,
    ref: Trace,
    trial: Trace,
    chunk: int,
    *,
    layers: bool = False,
    per_token: bool = False,
) -> Row:
    a, b = ref.outputs, trial.outputs
    video = batch["mm_token_type_ids"] == 2
    rates = {}
    for i, left in ref.indices.items():
        indexer = lm.layers[i].self_attn.indexer
        groups = slice(0, indexer.token_budget, indexer.compress_ratio)
        rates[str(i)] = overlap([left[0, :, groups]], [trial.indices[i][0, :, groups]])
    report: Row = dict(
        positions_equal=torch.equal(a["positions"], b["positions"]),
        ple_ids_equal=torch.equal(a["ple_ids"], b["ple_ids"]),
        embeddings=profile(a["embeddings"], b["embeddings"], chunk),
        all_tokens=profile(ref.final, trial.final, chunk, per_token=per_token),
        video=differences(ref.final[video], trial.final[video]),
        qsa_recall=rates,
        mean_qsa_recall=sum(rates.values()) / len(rates),
    )
    if layers:
        records = []
        for i, layer in enumerate(lm.layers):
            key = f"layer_{i}"
            row = profile(a[key], b[key], chunk, per_token=per_token)
            row.update(
                layer=i, kind="GDN" if layer.layer_type == "linear_attention" else "QSA"
            )
            for component in ("attention", "ple"):
                key = f"{component}_{i}"
                if key in a:
                    row[component] = profile(a[key], b[key], chunk)
            records.append(row)
        report["layers"] = records
        report["first_changed_layer"] = next(
            (r["layer"] for r in records if r["changed_tokens"]), None
        )
        report["first_low_cosine_layer"] = next(
            (r["layer"] for r in records if r["mean_cosine"] < PROBE_COSINE), None
        )
    return report


def diagnose(model: Any, batch: Batch, chunk: int = 1024) -> Row:
    """Run all comparisons with the same frozen model and decoded video."""
    lm = model.language_model
    runs: Row = {}
    comparisons: Row = {}

    def run(name: str, size: int | None = None, **kwargs: Any) -> Trace:
        print(f"s1diag {name}", flush=True)
        result = measure(model, batch, size, **kwargs)
        runs[name] = result.run
        return result

    def compare(
        name: str,
        trial: Trace,
        reference: str = "full",
        *,
        base: Trace | None = None,
        layers: bool = False,
        per_token: bool = False,
    ) -> None:
        comparisons[name] = dict(
            reference=reference,
            **compare_traces(
                lm,
                batch,
                base or full,
                trial,
                trial.run["chunk"] or chunk,
                layers=layers,
                per_token=per_token,
            ),
        )

    full = run("full", layers=True)
    primary = f"split_{chunk}"
    compare(primary, run(primary, chunk, layers=True), layers=True, per_token=True)
    for size in (chunk * 2, chunk * 4):
        name = f"split_{size}"
        compare(name, run(name, size))
    compare("repeat", run("repeat"))
    compare("one_ulp", run("one_ulp", perturb_input=True))
    compare("fixed_qsa", run("fixed_qsa", chunk, fixed_qsa=full))
    compare("same_embeddings", run("same_embeddings", chunk, same_input=full))
    compare(
        "isolated",
        run("isolated", chunk, layers=True, same_input=full, isolate=True),
        layers=True,
    )

    def routes(name: str) -> set[tuple[int, str, str]]:
        return {
            (c["layer"], c["kind"], c["implementation"])
            for c in runs[name]["convolutions"]
        }

    different_conv = routes("full") != routes(primary)
    # Even one extension can dispatch differently for transposed inputs and
    # the contiguous history concatenated by the cache. Control for both.
    torch_full = run("torch_full", force_reference=True)
    compare(
        "torch_split",
        run("torch_split", chunk, force_reference=True),
        "torch_full",
        base=torch_full,
    )

    # CPU-only tests request Math explicitly. Never substitute a CUDA backend.
    first = (
        SDPBackend.EFFICIENT_ATTENTION
        if lm.embed_tokens.weight.is_cuda
        else SDPBackend.MATH
    )
    packed = run("packed_base", backend=first)
    compare("packed_base", packed)
    compare(
        "packed_flash",
        run("packed_flash", backend=SDPBackend.FLASH_ATTENTION),
        "packed_base",
        base=packed,
    )
    return dict(
        runs=runs,
        comparisons=comparisons,
        different_conv=different_conv,
        probe_mean_cosine=PROBE_COSINE,
    )
