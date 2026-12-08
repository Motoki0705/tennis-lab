"""Model loading and adapter merging for Event VLM GRPO (base or SFT-merged init)."""

from __future__ import annotations

import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from typing import Any

import torch

from src.tasks.ball_refiner_3d.post_training.dataset import verify_file
from src.tasks.event_vlm.evaluation.model_files import (
    MERGED_CHECKPOINT_METADATA,
    model_snapshot,
)
from src.tasks.event_vlm.sft.training.checkpoint import ADAPTER_CONFIG, ADAPTER_WEIGHTS
from src.tasks.event_vlm.sft.training.config import training_model_spec
from src.tasks.event_vlm.sft.training.model import language_lora_targets
from src.utils.inference_benchmark_inputs import read_pinned_json
from src.utils.io import write_json_atomic

from .config import GrpoConfig


def resolve_base_model_path(
    *,
    model: str,
    cache_dir: Path,
    base_checkpoint: Path | None,
) -> tuple[Path, dict[str, Any]]:
    """Resolve and validate the frozen base weights (pinned base or merged SFT checkpoint)."""
    spec = training_model_spec(model)
    if base_checkpoint is None:
        snapshot = model_snapshot(cache_dir, model)
        return snapshot, {
            "init_kind": "untrained_base",
            "base_model": spec.repo_id,
            "base_revision": spec.revision,
            "base_checkpoint_sha256": None,
        }

    if not base_checkpoint.is_dir():
        raise FileNotFoundError(
            f"Base checkpoint directory not found: {base_checkpoint}"
        )
    meta_path = base_checkpoint / MERGED_CHECKPOINT_METADATA
    if not meta_path.is_file():
        raise FileNotFoundError(
            f"Base checkpoint is missing {MERGED_CHECKPOINT_METADATA}: {base_checkpoint}"
        )
    meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
    if (
        meta_obj.get("base_model") != spec.repo_id
        or meta_obj.get("base_revision") != spec.revision
    ):
        raise ValueError(
            f"Base checkpoint {base_checkpoint} does not match pinned {model} "
            f"({spec.repo_id}@{spec.revision})"
        )
    return base_checkpoint, {
        "init_kind": "merged_checkpoint",
        "base_model": spec.repo_id,
        "base_revision": spec.revision,
        "base_checkpoint_sha256": meta_obj.get("checkpoint_sha256"),
    }


def load_rl_model(
    *,
    cache_dir: Path,
    base_checkpoint: Path | None,
    cfg: GrpoConfig,
    resume: Path | None,
    attention: str = "flash_attention_2",
    checkpointing: str = "alternate",
) -> tuple[Any, list[str], dict[str, Any]]:
    """Load frozen BF16 base weights (untrained or merged SFT) and attach LoRA for GRPO."""
    from peft import (  # type: ignore[import-not-found]
        LoraConfig,
        PeftModel,
        get_peft_model,
    )
    from transformers import AutoModelForImageTextToText

    spec = training_model_spec(cfg.model)
    base_path, init_meta = resolve_base_model_path(
        model=cfg.model, cache_dir=cache_dir, base_checkpoint=base_checkpoint
    )
    model = AutoModelForImageTextToText.from_pretrained(
        base_path,
        local_files_only=True,
        token=False,
        device_map={"": "cuda:0"},
        dtype=torch.bfloat16,
        use_safetensors=True,
        attn_implementation=attention,
    )
    if model.config.model_type != "qwen3_5":
        raise ValueError(
            f"Unexpected architecture in base weights {base_path}: {model.config.model_type}"
        )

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
                revision=spec.revision,
                task_type="CAUSAL_LM",
                target_modules=targets,
                r=cfg.rank,
                lora_alpha=cfg.alpha,
                lora_dropout=cfg.dropout,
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
            f"Trainable parameters differ from selected {cfg.model} language LoRA adapters"
        )
    return model, targets, init_meta


def merge_rl_adapter(
    *,
    model: str,
    cache: Path,
    base_checkpoint: Path | None,
    checkpoint: Path,
    checkpoint_sha256: str,
    output: Path,
) -> None:
    """Merge a verified GRPO LoRA adapter into its exact base weights (base or merged SFT)."""
    spec = training_model_spec(model)
    if output.exists():
        raise FileExistsError(output)
    info = read_pinned_json(checkpoint / "checkpoint.json", checkpoint_sha256)
    identity = info["identity"]
    if info["schema_version"] != 1 or (identity["model"], identity["revision"]) != (
        spec.repo_id,
        spec.revision,
    ):
        raise ValueError(f"GRPO checkpoint does not match pinned {model} snapshot")

    base_path, init_meta = resolve_base_model_path(
        model=model, cache_dir=cache, base_checkpoint=base_checkpoint
    )
    if identity.get("init_kind") != init_meta["init_kind"]:
        raise ValueError(
            f"Checkpoint init_kind {identity.get('init_kind')!r} disagrees with "
            f"base weights init_kind {init_meta['init_kind']!r}"
        )
    if identity.get("base_checkpoint_sha256") != init_meta["base_checkpoint_sha256"]:
        raise ValueError(
            "Checkpoint base_checkpoint_sha256 disagrees with supplied --base-checkpoint"
        )

    for name in (ADAPTER_CONFIG, ADAPTER_WEIGHTS):
        verify_file(checkpoint / name, info["files"][name])

    from peft import PeftModel
    from transformers import AutoModelForImageTextToText

    snapshot = model_snapshot(cache, model)
    base = AutoModelForImageTextToText.from_pretrained(
        base_path, dtype=torch.bfloat16, local_files_only=True, use_safetensors=True
    )
    adapter = PeftModel.from_pretrained(
        base, checkpoint / "adapter", is_trainable=False
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "snapshot"
        adapter.merge_and_unload(safe_merge=True).save_pretrained(stage)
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
        write_json_atomic(
            stage / MERGED_CHECKPOINT_METADATA,
            {
                "schema_version": 1,
                "base_model": spec.repo_id,
                "base_revision": spec.revision,
                "checkpoint_sha256": checkpoint_sha256,
                "rl_init_kind": init_meta["init_kind"],
                "rl_parent_checkpoint_sha256": init_meta["base_checkpoint_sha256"],
            },
        )
        stage.rename(output)
