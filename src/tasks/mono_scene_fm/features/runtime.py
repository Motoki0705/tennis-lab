"""A100 environment, base snapshot verification and frozen placement."""

from __future__ import annotations

import inspect
import os
import subprocess
from importlib.metadata import version
from pathlib import Path
from typing import Any

import torch
from torch import nn

from src.tasks.event_vlm.evaluation.model_files import (
    model_file_digests,
    model_identity_sha256,
    model_snapshot,
)

from .inputs import MODEL, REVISION, TRANSFORMERS, Row

# M5 snapshot identity recorded for #3478 and reused by #4759. Hash actual bytes.
MODEL_SHA = "2d0393a6fc9e3bedbbdcb7c7dc7c14759045bf836f56c21b765a5cd7b23d80b0"


def verified_snapshot(cache: Path) -> tuple[Path, Row]:
    snapshot = model_snapshot(cache, "M5")
    digests = model_file_digests(snapshot)
    shards = {k: v for k, v in digests.items() if k.endswith(".safetensors")}
    if (
        snapshot.name != REVISION
        or len(shards) != 33
        or model_identity_sha256(digests) != MODEL_SHA
    ):
        raise ValueError("Qwen4 snapshot SHA-256 mismatch")
    return snapshot, dict(
        model=MODEL,
        revision=REVISION,
        model_files_sha256=MODEL_SHA,
        weights_sha256=shards,
    )


def _kernels() -> dict[str, str]:
    # See #4759, 10ddbc08b, sft/training/model.py:276-299. Installed packages
    # alone don't prove that the Transformers wrappers resolved the fast kernels.
    from transformers.models.qwen4_moe import modeling_qwen4_moe as modeling

    bindings = {}
    for key, wrapper, prefix in (
        ("gdn", modeling.torch_chunk_gated_delta_rule, "fla."),
        ("conv", modeling.causal_conv1d_fn, "causal_conv1d."),
    ):
        if isinstance(wrapper, nn.Module):
            wrapper = inspect.getclosurevars(wrapper.forward).nonlocals["func"]
        impl = inspect.getclosurevars(wrapper).nonlocals["implementation"]
        if not impl.__module__.startswith(prefix):
            raise RuntimeError(f"Unexpected {key} kernel: {impl.__module__}")
        bindings[key] = impl.__module__
    return bindings


def environment() -> Row:
    if os.environ.get("LSB_QUEUE") != "gpu" or not os.environ.get("LSB_JOBID"):
        raise RuntimeError("Use the exclusive meiji-ia GPU job")
    import transformers

    if (
        transformers.__version__ != TRANSFORMERS
        or torch.__version__.split("+")[0] != "2.15.0"
    ):
        raise RuntimeError("Expected Transformers 5.27.1 and Torch 2.15.0")
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expected one BF16 GPU")
    gpu = torch.cuda.get_device_properties(0)
    if "A100" not in gpu.name or gpu.total_memory < 78 * 2**30:
        raise RuntimeError("Expected A100 80GB")
    return dict(
        git_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        cuda=torch.version.cuda,
        gpu=gpu.name,
        gpu_bytes=gpu.total_memory,
        kernels=_kernels(),
        fla=version("flash-linear-attention"),
        causal_conv1d=version("causal-conv1d"),
    )


def place_with_cpu_ngram(model: nn.Module, device: torch.device) -> None:
    """Reuse #4759 10ddbc08b sft/training/model.py:65-82 (absent in this branch)."""
    tables = [
        (name, layer)
        for name, layer in model.named_modules()
        if name.endswith(".ple.ple_embedding.ngram_embedding")
        and isinstance(layer, nn.Embedding)
    ]
    if len(tables) != 1 or tables[0][1].weight.device.type != "cpu":
        raise ValueError("Expected one CPU N-gram table")
    name, table = tables[0]
    try:
        model.set_submodule(name, nn.Identity())
        model.to(device)
    finally:
        model.set_submodule(name, table)


def frozen_model(snapshot: Path) -> tuple[Any, Row]:
    from transformers import AutoModelForImageTextToText

    model, info = AutoModelForImageTextToText.from_pretrained(
        snapshot,
        local_files_only=True,
        dtype=torch.bfloat16,
        use_safetensors=True,
        attn_implementation="sdpa",
        experts_implementation="grouped_mm",
        output_loading_info=True,
    )
    if any(info.values()) or model.config.model_type != "qwen4_moe":
        raise RuntimeError(f"Unexpected Qwen4 loading report: {info}")
    model.eval().requires_grad_(False)
    place_with_cpu_ngram(model, torch.device("cuda:0"))
    frozen = dict(
        parameters=sum(p.numel() for p in model.parameters()),
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        training_modules=sum(m.training for m in model.modules()),
        cpu_bytes=sum(p.nbytes for p in model.parameters() if not p.is_cuda),
        gpu_bytes=sum(p.nbytes for p in model.parameters() if p.is_cuda),
    )
    if (
        frozen["trainable"]
        or frozen["training_modules"]
        or frozen["cpu_bytes"] != 40_960_917_504
        or any(
            "mtp." in name or p.dtype != torch.bfloat16
            for name, p in model.named_parameters()
        )
        or model.model.language_model.config._attn_implementation != "sdpa"
        or model.model.language_model.config._experts_implementation != "grouped_mm"
    ):
        raise RuntimeError(f"Unexpected base weights or placement: {frozen}")
    return model.model, frozen
