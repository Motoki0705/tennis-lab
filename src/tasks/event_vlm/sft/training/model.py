"""Load the pinned Qwen snapshot and attach LoRA to language attention and MLPs."""

from __future__ import annotations

import inspect
import json
import re
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from typing import Any

import torch
from torch import nn

from src.tasks.ball_refiner_3d.post_training.dataset import verify_file
from src.tasks.event_vlm.evaluation.model_files import (
    MERGED_CHECKPOINT_METADATA,
    model_snapshot,
    model_source,
)
from src.utils.inference_benchmark_inputs import read_pinned_json
from src.utils.io import write_json_atomic

from .checkpoint import ADAPTER_CONFIG, ADAPTER_WEIGHTS
from .config import TrainingConfig, training_model_spec

_LANGUAGE_LINEAR = re.compile(
    r"model\.language_model\.layers\.\d+\.(self_attn|linear_attn|mlp)\.[^.]+"
)


def language_lora_targets(model: nn.Module) -> list[str]:
    groups: set[str] = set()
    targets = []
    for name, layer in model.named_modules():
        match = _LANGUAGE_LINEAR.fullmatch(name)
        if match is not None and isinstance(layer, nn.Linear):
            targets.append(name)
            groups.add(match[1])
    if groups != {"self_attn", "linear_attn", "mlp"}:
        raise ValueError("Missing Qwen language attention or MLP projections")
    return sorted(targets)


def load_model(
    cache_dir: Path,
    config: TrainingConfig,
    precision: str,
    resume: Path | None,
    *,
    attention: str = "sdpa",
    checkpointing: str = "full",
) -> tuple[Any, list[str]]:
    from transformers import AutoModelForImageTextToText, BitsAndBytesConfig

    spec = training_model_spec(config.model)
    quantization = None
    if precision == "nf4":
        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            llm_int8_skip_modules=["model.visual", "lm_head"],
        )
    elif precision != "bf16":
        raise ValueError(f"Unsupported training precision: {precision}")

    model = AutoModelForImageTextToText.from_pretrained(
        spec.repo_id,
        revision=spec.revision,
        cache_dir=cache_dir,
        local_files_only=True,
        token=False,
        device_map={"": "cuda:0"},
        dtype=torch.bfloat16,
        use_safetensors=True,
        attn_implementation=attention,
        **({"quantization_config": quantization} if quantization is not None else {}),
    )
    if model.config.model_type != "qwen3_5":
        raise ValueError(
            f"Unexpected architecture in the pinned {config.model} snapshot"
        )
    if quantization is not None:
        import peft  # type: ignore[import-not-found]

        model = peft.prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=False
        )
    return attach_adapters(model, config, resume, checkpointing=checkpointing)


def attach_adapters(
    model: Any,
    config: TrainingConfig,
    resume: Path | None,
    *,
    checkpointing: str = "full",
) -> tuple[Any, list[str]]:
    from peft import LoraConfig, PeftModel, get_peft_model

    model.requires_grad_(False)
    if checkpointing != "none":
        model.model.language_model.activation_checkpointing_enable(
            activation_checkpointing_kwargs={"use_reentrant": False},
            every_n_layers={"full": 1, "alternate": 2}[checkpointing],
        )
    targets = language_lora_targets(model)
    if resume is None:
        model = get_peft_model(
            model,
            LoraConfig(
                revision=training_model_spec(config.model).revision,
                task_type="CAUSAL_LM",
                target_modules=targets,
                r=config.rank,
                lora_alpha=config.alpha,
                lora_dropout=config.dropout,
                bias="none",
            ),
        )
    else:
        model = PeftModel.from_pretrained(model, resume / "adapter", is_trainable=True)
    expected = {
        f"base_model.model.{target}.lora_{part}.default.weight"
        for target in targets
        for part in ("A", "B")
    }
    actual = {name for name, param in model.named_parameters() if param.requires_grad}
    if actual != expected:
        raise ValueError(
            f"Trainable parameters differ from the selected {config.model} language adapters"
        )
    return model, targets


def merge_adapter(
    model: str,
    cache: Path | None,
    checkpoint: Path,
    checkpoint_sha256: str,
    output: Path,
    *,
    snapshot: Path | None = None,
    base_checkpoint: Path | None = None,
) -> None:
    """Export a verified PEFT checkpoint into its original BF16 training base."""
    spec = training_model_spec(model)
    if output.exists():
        raise FileExistsError(output)
    info = read_pinned_json(checkpoint / "checkpoint.json", checkpoint_sha256)
    identity = info["identity"]
    if info["schema_version"] != 1 or (identity["model"], identity["revision"]) != (
        spec.repo_id,
        spec.revision,
    ):
        raise ValueError(f"Checkpoint does not match the pinned {model} snapshot")
    for name in (ADAPTER_CONFIG, ADAPTER_WEIGHTS):
        verify_file(checkpoint / name, info["files"][name])

    if snapshot is None:
        if cache is None:
            raise ValueError("Supply the Hub cache or the verified snapshot path")
        snapshot = model_snapshot(cache, model)
    source = model_source(snapshot, base_checkpoint, model=model)
    base_checkpoint_sha256 = None
    if base_checkpoint is not None:
        base_checkpoint_sha256 = json.loads(
            (source / MERGED_CHECKPOINT_METADATA).read_bytes()
        )["checkpoint_sha256"]
    if identity.get("base_checkpoint_sha256") != base_checkpoint_sha256:
        raise ValueError("Adapter training base differs from the selected checkpoint")

    from peft import PeftModel
    from transformers import AutoModelForImageTextToText

    base = AutoModelForImageTextToText.from_pretrained(
        source, dtype=torch.bfloat16, local_files_only=True, use_safetensors=True
    )
    adapter = PeftModel.from_pretrained(
        base, checkpoint / "adapter", is_trainable=False
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "snapshot"
        adapter.merge_and_unload(safe_merge=True).save_pretrained(stage)
        # Preserve the base model's processor and generation settings byte for byte.
        (stage / "generation_config.json").unlink(missing_ok=True)
        for name in (
            "config.json",
            "generation_config.json",
            "chat_template.jinja",
            "tokenizer.json",
            "tokenizer_config.json",
            "preprocessor_config.json",
            "processor_config.json",
            "video_preprocessor_config.json",
            "merges.txt",
            "vocab.json",
        ):
            if (snapshot / name).is_file():
                copyfile(snapshot / name, stage / name)
        metadata = {
            "schema_version": 1,
            "base_model": spec.repo_id,
            "base_revision": spec.revision,
            "checkpoint_sha256": checkpoint_sha256,
        }
        if base_checkpoint_sha256 is not None:
            metadata["base_checkpoint_sha256"] = base_checkpoint_sha256
        write_json_atomic(stage / MERGED_CHECKPOINT_METADATA, metadata)
        stage.rename(output)


def linear_kernel_bindings(*, reference: bool) -> dict[str, str]:
    """Examine the actual implementations resolved by the pinned Transformers wrappers."""
    from transformers.models.qwen3_5 import modeling_qwen3_5

    bindings = {}
    for key, wrapper, fast_module in (
        ("gated_delta_rule", modeling_qwen3_5.torch_chunk_gated_delta_rule, "fla."),
        ("causal_conv1d", modeling_qwen3_5.causal_conv1d_fn, "causal_conv1d."),
    ):
        implementation = inspect.getclosurevars(wrapper).nonlocals.get("implementation")
        module = getattr(implementation, "__module__", "")
        expected = modeling_qwen3_5.__name__ if reference else fast_module
        if not module.startswith(expected):
            raise RuntimeError(
                f"Qwen {key} resolved to {module!r}, expected {expected!r}"
            )
        bindings[key] = module
    return bindings
