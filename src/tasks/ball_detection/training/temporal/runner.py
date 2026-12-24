"""Train complete shared packs, normalizing over an entire optimizer update."""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.tasks.ball_detection.checkpoints.provenance import source_identity
from src.tasks.ball_detection.checkpoints.temporal import (
    CHECKPOINT_SCHEMA,
    RUN_SCHEMA,
    inherit_optimizer,
    initialize_finetuning,
    json_bytes,
    log_identity,
    optimizer_parameter_names,
    read_resume,
    restore_log,
    restore_rng,
    rng_state,
    save_json,
    save_torch,
)
from src.tasks.ball_detection.configuration import require_external_outputs
from src.tasks.ball_detection.data.augmentation.video import (
    AugmentationConfig,
    VideoAugmenter,
)
from src.tasks.ball_detection.data.windows.all_frames import LABEL_KINDS
from src.tasks.ball_detection.data.windows.dataset import (
    FrozenBallPackDataset,
    FrozenBallWindowDataset,
    collate_pack_samples,
)
from src.tasks.ball_detection.evaluation.temporal_heatmap import (
    evaluate_temporal_heatmap,
)
from src.tasks.ball_detection.model_io.mdd_temporal import (
    QUERY_CONFIG_TYPES,
    TemporalConfig,
    build_temporal_model,
    restore_temporal_model,
    temporal_forward,
    temporal_model_payload,
)
from src.tasks.ball_detection.models.mdd import (
    DeepMDDQueryDetector,
    MDDHeatmapConfig,
)
from src.tasks.ball_detection.models.mdd.multiscale_config import (
    MDDMultiScaleQueryConfig,
)
from src.tasks.ball_detection.models.mdd.stage_config import MDDStageHeatmapConfig
from src.tasks.ball_detection.training.runtime.compilation import (
    compile_coordinate_model,
    coordinate_compile_scope,
)
from src.tasks.ball_detection.training.runtime.execution import (
    CoordinateRuntime,
    coordinate_worker_init,
)
from src.tasks.ball_detection.training.runtime.images import (
    coordinate_batches,
    image_input,
    jpeg_decoder_contract,
)
from src.tasks.ball_detection.training.temporal.adaptation import (
    describe_adaptation,
)
from src.tasks.ball_detection.training.temporal.configuration import (
    UpdateBudget,
)
from src.tasks.ball_detection.training.temporal.packs import (
    PackSampler,
    augment_pack,
    microbatch,
    supervised_loss_sum,
)
from src.utils.checksum import dual_sha256

IDENTITY_KEYS = (
    "common_intervals_sha256",
    "target_identity_sha256",
    "teacher_identity_sha256",
    "scored_frame_sha256",
    "training_packs_sha256",
)


class UpdateObserver(Protocol):
    """Optional admission and resource telemetry, outside the numerical update."""

    def before_update(self, update: int) -> None: ...

    def metrics(self) -> dict[str, Any]: ...


def _data_recipe(
    train: FrozenBallWindowDataset, validation: FrozenBallWindowDataset
) -> dict[str, Any]:
    if (
        train.manifest["mode"] != "train"
        or validation.manifest["mode"] != "evaluation"
        or train.manifest["config"] != validation.manifest["config"]
        or train.manifest["config"]["pack_length"] != 128
    ):
        raise ValueError(
            "Training/evaluation must use matching all-frame manifests with 128-frame packs"
        )
    summaries = {}
    for split in ("train", "val", "test"):
        summaries[split] = {
            key: train.manifest["summaries"][split][key] for key in IDENTITY_KEYS
        }
        if any(
            validation.manifest["summaries"][split][key] != value
            for key, value in summaries[split].items()
        ):
            raise ValueError(
                "Train and evaluation manifests disagree on the common frame/teacher/pack sets"
            )
    if train.manifest["inputs"] != validation.manifest["inputs"]:
        raise ValueError(
            "Train and validation must reference the same immutable snapshot"
        )
    rgb = {r["clip"]["clip_id"]: r["rgb_shard_sha256"] for r in train.manifest["clips"]}
    if rgb != {
        r["clip"]["clip_id"]: r["rgb_shard_sha256"]
        for r in validation.manifest["clips"]
    }:
        raise ValueError("Train and validation RGB shard identities differ")
    if train.teacher_frames != validation.teacher_frames:
        raise ValueError("Train and validation must restrict teachers to the same frames")
    splits = {clip.metadata.clip_id: clip.split for clip in train.inputs.clips.values()}
    recipe = dict(
        snapshot=train.manifest["inputs"],
        rgb_shards_sha256=rgb,
        summaries=summaries,
        splits=splits,
        split_sha256=hashlib.sha256(json_bytes(splits)).hexdigest(),
    )
    if train.teacher_frames is not None:
        recipe["teacher_frames"] = train.teacher_frames.identity()
    return recipe


def train_temporal_model(
    *,
    architecture: str,
    phase: str,
    manifest: Path,
    evaluation_manifest: Path,
    model_config: TemporalConfig,
    output: Path,
    budget: UpdateBudget,
    runtime: CoordinateRuntime,
    device: torch.device,
    augmentation: AugmentationConfig | None,
    distance_px: float,
    initial_artifact: Path | None = None,
    initial_artifact_sha256: str | None = None,
    parent_update: int | None = None,
    adapt_to_other_data: bool = False,
    resume: Path | None = None,
    stop_after_update: int | None = None,
    persist: Callable[[Path, str], None] | None = None,
    update_observer: UpdateObserver | None = None,
) -> dict[str, Any]:
    expected_types = dict(
        dpt=(MDDHeatmapConfig, MDDStageHeatmapConfig),
        query=QUERY_CONFIG_TYPES,
    ).get(architecture)
    if expected_types is None or type(model_config) not in expected_types or phase not in {"pretrain", "finetune"}:
        raise ValueError("Declare architecture and training phase explicitly")
    if phase == "pretrain" and model_config.frames != 32:
        raise ValueError("Direct pretraining requires T=32")
    if phase == "pretrain" and (
        budget.freeze_updates or budget.optimizer_transfer != "fresh"
    ):
        raise ValueError(
            "Common pretraining trains its CNN and starts with a fresh optimizer"
        )
    if model_config.frames not in {32, 64, 128}:
        raise ValueError("Shared-pack training supports T=32/64/128")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError(
            "This pack training path requires one device; distributed updates are unsupported"
        )
    if (
        device.type == "cuda"
        and runtime.precision != "bf16"
        or device.type == "cpu"
        and runtime.precision != "fp32"
    ):
        raise ValueError("Use BF16 on CUDA or FP32 on CPU explicitly")
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Unsupported training device")
    if stop_after_update is not None and not 1 <= stop_after_update <= budget.updates:
        raise ValueError("Diagnostic stop must be within the original update budget")
    if not np.isfinite(distance_px) or distance_px <= 0:
        raise ValueError("Distance threshold must be positive source pixels")
    for path in (manifest, evaluation_manifest, output):
        if not path.is_absolute():
            raise ValueError("Manifest and output paths must be absolute")
    supplied_parent = (initial_artifact, initial_artifact_sha256, parent_update)
    if resume is not None and any(value is not None for value in supplied_parent):
        raise ValueError(
            "Resume uses saved ancestry; do not provide a new initial artifact"
        )
    if phase == "pretrain" and adapt_to_other_data:
        raise ValueError("Only fine-tuning can adapt a parent to other data")
    if phase == "pretrain" and any(value is not None for value in supplied_parent):
        raise ValueError(
            "Pretraining starts directly from the common random initialization rule"
        )
    if (
        phase == "finetune"
        and resume is None
        and any(value is None for value in supplied_parent)
    ):
        raise ValueError(
            "Fine-tuning requires an initial temporal model artifact, its hash and the explicit parent update"
        )
    runtime.configure(device)
    packs = FrozenBallPackDataset(
        manifest, split="train", jpeg_decoder=runtime.jpeg_decoder
    )
    dataset = packs.window_dataset
    validation = FrozenBallWindowDataset(
        evaluation_manifest,
        split="val",
        jpeg_decoder=runtime.jpeg_decoder,
    )
    if dataset.window_length != model_config.frames:
        raise ValueError("Training manifest T differs from model T")
    data = _data_recipe(dataset, validation)
    # _data_recipe requires identical roots for training and validation.
    require_external_outputs(dataset.inputs.roots.values(), output)
    if not validation.manifest["summaries"]["val"]["counts"]["observed"]:
        raise ValueError("Validation needs observed frames before training")
    random.seed(budget.seed)
    np.random.seed(budget.seed)
    torch.manual_seed(budget.seed)
    image_decode = jpeg_decoder_contract(runtime.jpeg_decoder)
    parent = None
    if resume is not None:
        parent = json.loads((output / "run.json").read_text())["recipe"][
            "initialization"
        ]
        model = build_temporal_model(model_config)
    elif phase == "finetune":
        assert (
            initial_artifact is not None
            and initial_artifact_sha256 is not None
            and parent_update is not None
        )
        model, parent = initialize_finetuning(
            initial_artifact,
            expected_sha256=initial_artifact_sha256,
            parent_update=parent_update,
            config=model_config,
        )
        origin = parent["training"]
        if not adapt_to_other_data and (
            origin["data"] != data or origin["image_decode"] != image_decode
        ):
            raise ValueError(
                "Fine-tuning must retain the pretrained snapshot, common sets, splits and decoder"
            )
    else:
        model = build_temporal_model(model_config)
    recipe = dict(
        architecture=architecture,
        phase=phase,
        model=asdict(model_config),
        budget=budget.payload(),
        runtime=asdict(runtime),
        device=str(device),
        augmentation=asdict(augmentation) if augmentation else None,
        distance_threshold_source_px=distance_px,
        data=data,
        manifest_sha256=dual_sha256(manifest),
        evaluation_manifest_sha256=dual_sha256(evaluation_manifest),
        image_decode=image_decode,
        initialization=parent,
        initialization_rule="torch_manual_seed; direct_complete_architecture; no_pretrained_modules",
        input_contract=model.mdd.input_contract(),
        windows=dataset.manifest["config"],
        sampler="shared-pack-v1_counter_seeded_uniform_replacement" if dataset.inputs.selection.source_weights is None
                else "counter_seeded_dataset_then_uniform_pack",
    )
    if adapt_to_other_data:
        assert parent is not None
        recipe["adaptation"] = describe_adaptation(parent["training"], data, image_decode)
    code = source_identity()
    saved = (
        read_resume(resume, output=output, recipe=recipe, code=code)
        if resume is not None
        else None
    )
    if saved is not None:
        restored = restore_temporal_model(saved["model_artifact"])
        if asdict(restored.config) != asdict(model_config) or type(
            restored.config
        ) is not type(model_config):
            raise ValueError("Resume model T/config differs from the requested model")
        model = restored
    elif output.exists() and any(output.iterdir()):
        raise ValueError("New runs require an empty output directory")
    model.to(device)
    compile_coordinate_model(
        model,
        mode=runtime.compile_mode,
        recompile_limit=runtime.compile_recompile_limit,
        fullgraph=not isinstance(model_config, MDDMultiScaleQueryConfig),
    )
    groups = optimizer_parameter_names(model)
    parameters = dict(model.named_parameters())
    optimizer = torch.optim.AdamW(
        [
            dict(params=[parameters[n] for n in names], role=role)
            for names, role in zip(groups, ("encoder", "decoder"), strict=True)
        ],
        lr=budget.learning_rate,
        weight_decay=budget.weight_decay,
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    completed, position = 0, parent["sample_position"] if parent else 0
    inherited_rng = None
    parent_updates = parent["cumulative_updates"] if parent else 0
    parent_input_frames = parent["cumulative_input_frames"] if parent else 0
    if saved is not None:
        optimizer.load_state_dict(saved["optimizer"])
        completed, position = saved["updates_completed"], saved["sample_position"]
    elif budget.optimizer_transfer == "inherit":
        if parent is None or initial_artifact is None:
            raise ValueError("Optimizer inheritance requires an explicit parent stage")
        previous_lr = budget.lr(-1) if budget.schedule_offset else budget.lr(0)
        if not np.isclose(
            previous_lr,
            parent["training"]["last_learning_rate"],
            rtol=1e-12,
            atol=1e-15,
        ):
            raise ValueError(
                "Stage learning-rate schedule is discontinuous at its parent boundary"
            )
        inherited_rng = inherit_optimizer(initial_artifact, optimizer, model, parent)
    output.mkdir(parents=True, exist_ok=True)
    log = output / "train.jsonl"
    if saved is not None:
        restore_log(log, saved["train_log"], completed)
    else:
        shutil.copyfile(manifest, output / "train_manifest.json")
        shutil.copyfile(evaluation_manifest, output / "evaluation_manifest.json")
        save_json(
            output / "run.json", dict(schema=RUN_SCHEMA, recipe=recipe, code=code)
        )
        log.touch(exist_ok=False)
    if persist is not None:
        persist(output, "initialized")
    if runtime.input_verification == "upfront":
        dataset.verify_image_files(runtime.num_workers)
    target = stop_after_update if stop_after_update is not None else budget.updates
    if target < completed:
        raise ValueError("Diagnostic stop precedes the latest completed update")
    per_update = budget.input_frames // 128
    sampler = PackSampler(
        len(packs),
        sources=dataset.pack_sources,
        weights=dataset.inputs.selection.source_weights,
        seed=budget.seed,
        position=position,
        count=(target - completed) * per_update,
    )
    loader = DataLoader(
        packs,
        batch_size=1,
        sampler=sampler,
        collate_fn=collate_pack_samples,
        num_workers=runtime.num_workers,
        pin_memory=runtime.pin_memory,
        prefetch_factor=runtime.prefetch_factor if runtime.num_workers else None,
        persistent_workers=runtime.num_workers > 0,
        worker_init_fn=coordinate_worker_init,
        generator=torch.Generator().manual_seed(budget.seed),
    )
    batches = iter(coordinate_batches(loader, device, prefetch=runtime.image_prefetch))
    augmenter = VideoAugmenter(augmentation, budget.seed) if augmentation else None
    if saved is not None:
        restore_rng(saved["rng"], device)
    elif inherited_rng is not None and parent is not None and parent["mode"] == "full_temporal_weights":
        # Model/loader construction must not consume the next stage's dropout
        # stream. Encoder-only transfers intentionally keep fresh query RNG.
        restore_rng(inherited_rng, device)
    for update in range(completed + 1, target + 1):
        if update_observer is not None:
            update_observer.before_update(update)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        model.train()
        frozen = update <= budget.freeze_updates
        if isinstance(model, DeepMDDQueryDetector):
            model.freeze_encoder(frozen)
        else:
            model.encoder.requires_grad_(not frozen)
            model.encoder.train(not frozen)
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]["lr"] = (
            0.0 if frozen else budget.lr(update - 1) * budget.encoder_lr_ratio
        )
        optimizer.param_groups[1]["lr"] = budget.lr(update - 1)
        numerator, valid, input_frames, child_windows, microbatches = 0.0, 0, 0, 0, 0
        counts, original_counts = (
            dict.fromkeys(LABEL_KINDS, 0),
            dict.fromkeys(LABEL_KINDS, 0),
        )
        draw_ids, draw_indices, augmentation_hashes, augmentation_eligibility = (
            [],
            [],
            [],
            [],
        )
        data_wait, augmentation_seconds = 0.0, 0.0
        with coordinate_compile_scope(model):
            for _ in range(per_update):
                waiting = time.perf_counter()
                batch = next(batches)
                rgb = image_input(batch, device)
                data_wait += time.perf_counter() - waiting
                augment_started = time.perf_counter()
                for i, name in enumerate(LABEL_KINDS):
                    original_counts[name] += int((batch["label_kind"] == i).sum())
                rgb, batch, audit = augment_pack(
                    batch, rgb, augmenter, position=position
                )
                augmentation_seconds += time.perf_counter() - augment_started
                for i, name in enumerate(LABEL_KINDS):
                    counts[name] += int((batch["label_kind"] == i).sum())
                draw_ids.append(batch["pack_id"][0])
                draw_indices.append(batch["pack_index"][0])
                augmentation_hashes.append(audit)
                augmentation_eligibility.append(batch["augmentation_eligibility"])
                position += 1
                child_windows += rgb.shape[0]
                input_frames += rgb.shape[0] * rgb.shape[1]
                for first in range(0, rgb.shape[0], budget.microbatch_windows):
                    last = min(first + budget.microbatch_windows, rgb.shape[0])
                    part = microbatch(batch, first, last)
                    with torch.autocast(
                        device.type,
                        dtype=torch.bfloat16,
                        enabled=runtime.precision == "bf16",
                    ):
                        predictions = temporal_forward(
                            model, rgb[first:last], part["timestamps"].to(device)
                        )
                        loss_sum, teachers = supervised_loss_sum(
                            predictions,
                            part,
                            sigma_ratio=budget.sigma_ratio,
                            gamma=budget.gamma,
                            coordinates=architecture == "query",
                        )
                    loss_sum.backward()
                    numerator += float(loss_sum.detach())
                    valid += teachers
                    microbatches += 1
            if valid < 1 or input_frames != budget.input_frames:
                raise ValueError(
                    "An optimizer update requires its complete frame budget and at least one teacher"
                )
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.div_(valid)
            gradient = torch.nn.utils.clip_grad_norm_(
                model.parameters(), budget.gradient_clip, error_if_nonfinite=True
            )
            optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds = time.perf_counter() - started
        record = dict(
            update=update,
            sample_position=position,
            pack_ids=draw_ids,
            pack_indices=draw_indices,
            input_frames=input_frames,
            cumulative_input_frames=parent_input_frames + update * input_frames,
            cumulative_updates=parent_updates + update,
            child_windows=child_windows,
            microbatches=microbatches,
            valid_teachers=valid,
            teachers_by_kind=counts,
            original_teachers_by_kind=original_counts,
            augmentation_sha256=augmentation_hashes,
            augmentation_eligibility=augmentation_eligibility,
            loss=numerator / valid,
            loss_sum=numerator,
            learning_rate=optimizer.param_groups[1]["lr"],
            encoder_learning_rate=optimizer.param_groups[0]["lr"],
            encoder_frozen=frozen,
            gradient_norm=float(gradient),
            seconds=seconds,
            frames_per_second=input_frames / seconds,
            data_wait_seconds=data_wait,
            augmentation_seconds=augmentation_seconds,
            peak_vram_bytes=torch.cuda.max_memory_allocated(device)
            if device.type == "cuda"
            else None,
            peak_reserved_vram_bytes=torch.cuda.max_memory_reserved(device)
            if device.type == "cuda"
            else None,
        )
        if update_observer is not None:
            record["resources"] = update_observer.metrics()
        with log.open("ab") as stream:
            stream.write(json_bytes(record))
            stream.flush()
            os.fsync(stream.fileno())
        print(json.dumps(record), flush=True)
        evaluate = budget.evaluation_interval > 0 and (
            update % budget.evaluation_interval == 0 or update == budget.updates
        )
        checkpoint = update % budget.checkpoint_interval == 0 or update == target
        artifact = None
        artifact_hash = None
        report = None
        if evaluate or checkpoint:
            artifact = temporal_model_payload(model)
            artifact["training"] = dict(
                schema=RUN_SCHEMA,
                phase=phase,
                update=update,
                data=data,
                image_decode=recipe["image_decode"],
                runtime=asdict(runtime),
                seed=budget.seed,
                code=code,
                recipe_sha256=hashlib.sha256(json_bytes(recipe)).hexdigest(),
                parent=parent,
                sample_position=position,
                cumulative_updates=parent_updates + update,
                cumulative_input_frames=parent_input_frames + update * input_frames,
                last_learning_rate=budget.lr(update - 1),
            )
            artifact_path = output / f"weights-update-{update:08d}.pt"
            save_torch(artifact_path, artifact)
            artifact_hash = dual_sha256(artifact_path)
        if evaluate:
            assert artifact_hash is not None
            from src.tasks.ball_detection.evaluation.temporal_coordinates import (
                evaluate_temporal_coordinates,
            )

            evaluator = (
                evaluate_temporal_coordinates
                if architecture == "query"
                else evaluate_temporal_heatmap
            )
            report = evaluator(
                model,
                evaluation_manifest,
                split="val",
                runtime=runtime,
                device=device,
                artifact_sha256=artifact_hash,
                distance_px=distance_px,
                output=output / f"validation-update-{update:08d}.json",
            )
        if checkpoint:
            checkpoint_path = output / f"checkpoint-update-{update:08d}.pt"
            save_torch(
                checkpoint_path,
                dict(
                    schema=CHECKPOINT_SCHEMA,
                    recipe=recipe,
                    code=code,
                    updates_completed=update,
                    sample_position=position,
                    model_artifact=artifact,
                    artifact_sha256=artifact_hash,
                    optimizer=optimizer.state_dict(),
                    optimizer_parameter_names=optimizer_parameter_names(model),
                    schedule=dict(updates_completed=update, **budget.payload()),
                    rng=rng_state(device),
                    validation=report,
                    train_log=log_identity(log),
                ),
            )
            save_json(
                output / "latest.json",
                dict(
                    checkpoint=checkpoint_path.name,
                    sha256=dual_sha256(checkpoint_path),
                    update=update,
                ),
            )
            if persist is not None:
                persist(output, "checkpoint")
        completed = update
    result = dict(
        schema=RUN_SCHEMA,
        phase=phase,
        updates_completed=completed,
        sample_position=position,
        complete=completed == budget.updates,
    )
    save_json(
        output / ("COMPLETED.json" if result["complete"] else "STOPPED.json"), result
    )
    if persist is not None:
        persist(output, "completed" if result["complete"] else "stopped")
    return result
