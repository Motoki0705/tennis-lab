"""Load the M4 snapshot and attach LoRA only to language attention and MLPs."""

from __future__ import annotations

import inspect
import re
from pathlib import Path
from typing import Any

import torch
from torch import nn

from src.tasks.event_vlm.vlm_inputs import MODEL_SPECS

from .config import TrainingConfig

MODEL = MODEL_SPECS["M4"]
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
        raise ValueError("Missing M4 language attention or MLP projections")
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
        MODEL.repo_id,
        revision=MODEL.revision,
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
        raise ValueError("Unexpected architecture in the pinned M4 snapshot")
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
                revision=MODEL.revision,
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
            "Trainable parameters differ from the selected M4 language adapters"
        )
    return model, targets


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
                f"M4 {key} resolved to {module!r}, expected {expected!r}"
            )
        bindings[key] = module
    return bindings
