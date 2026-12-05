"""Measure the A0 data-scaling preset without scoring the real test set."""

from __future__ import annotations

import argparse
import hashlib
import math
import statistics
from collections.abc import Mapping
from pathlib import Path
from time import perf_counter
from typing import Any

import pytorch_lightning as pl
import torch
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from src.synthetic_data_generation.dataset.court.scale.core import (
    canonical_bytes,
    digest,
)
from src.synthetic_data_generation.dataset.court.scale.publication import read_json
from src.tasks.court_detection.training.runner import CourtDetectionTrainingRunner
from src.utils.data.image_record_store import file_sha256

UPDATES = 100
MEASURE_EVERY = 10
VAL_WARMUP_BATCHES = 4
REAL_VAL_BATCHES = 32
BATCH_SIZE = 8
WARMUP = 10


def initial_state_sha256(model: torch.nn.Module) -> dict[str, str]:
    return model_state_sha256(model.state_dict())


def model_state_sha256(state: Mapping[str, torch.Tensor]) -> dict[str, str]:
    hashes = {"backbone": hashlib.sha256(), "downstream": hashlib.sha256()}
    for name, value in sorted(state.items()):
        target = hashes[
            "backbone" if name.startswith("encoder.backbone.") else "downstream"
        ]
        target.update(canonical_bytes([name, str(value.dtype), list(value.shape)]))
        bytes_tensor = (
            value.detach().to("cpu").contiguous().reshape(-1).view(torch.uint8)
        )
        target.update(memoryview(bytes_tensor.numpy()))
    if any(value.digest() == hashlib.sha256().digest() for value in hashes.values()):
        raise ValueError("Both backbone and downstream tensors must be present.")
    return {key: value.hexdigest() for key, value in hashes.items()}


def cuda_time() -> float:
    torch.cuda.synchronize()
    return perf_counter()


class Timings(pl.Callback):
    def __init__(self, started: float) -> None:
        self.started = started
        self.train_started = 0.0
        self.train_mark = 0.0
        self.val_started = 0.0
        self.val_finished = 0.0
        self.initial_weights: dict[str, str] = {}
        self.train_draws: list[str] = []
        self.val_ids: list[str] = []
        self.update_blocks: list[dict[str, Any]] = []
        self.validation_batches: list[list[float | int]] = []
        self.checkpoints: list[dict[str, Any]] = []

    def on_train_start(self, trainer: Any, pl_module: Any) -> None:
        self.initial_weights = initial_state_sha256(pl_module.model)
        torch.cuda.reset_peak_memory_stats()
        self.train_mark = self.train_started = cuda_time()

    def on_train_batch_end(
        self,
        trainer: Any,
        pl_module: Any,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        update = trainer.global_step
        ids = batch["sample_id"]
        if len(ids) != BATCH_SIZE or any(not key.startswith("B00:") for key in ids):
            raise ValueError(
                "The speed probe requires exactly eight B00 samples per update."
            )
        self.train_draws.extend(ids)
        if update % MEASURE_EVERY == 0:
            now = cuda_time()
            row = {
                "last_update": update,
                "seconds": now - self.train_mark,
                "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
            }
            self.update_blocks.append(row)
            self.train_mark = now
            print(row, flush=True)

    def on_validation_start(self, trainer: Any, pl_module: Any) -> None:
        if self.val_started:
            raise ValueError("The pilot expects one final validation pass.")
        self.val_started = cuda_time()

    def on_validation_batch_end(
        self,
        trainer: Any,
        pl_module: Any,
        outputs: Any,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        ids = batch["sample_id"]
        if any(key.startswith("B00:") for key in ids):
            if not all(key.startswith("B00:") for key in ids):
                raise ValueError(
                    "A validation probe batch mixed synthetic and real data."
                )
            return
        self.val_ids.extend(ids)
        self.validation_batches.append([len(ids), cuda_time() - self.val_started])

    def on_validation_end(self, trainer: Any, pl_module: Any) -> None:
        self.val_finished = cuda_time()

    def checkpoint_written(self, checkpoint: dict[str, Any]) -> None:
        self.checkpoints.append(checkpoint)


class SpeedRunner(CourtDetectionTrainingRunner):
    def __init__(self, timings: Timings, val_batches: int | None) -> None:
        super().__init__()
        self.timings = timings
        self.val_batches = val_batches

    def build_trainer(self, *args: Any, **kwargs: Any) -> pl.Trainer:
        trainer = super().build_trainer(*args, **kwargs)
        if self.val_batches is not None:
            trainer.limit_val_batches = self.val_batches
        trainer.callbacks.insert(0, self.timings)
        save = trainer.save_checkpoint

        def timed_save(filepath: Any, *args: Any, **kwargs: Any) -> None:
            started = perf_counter()
            save(filepath, *args, **kwargs)
            self.timings.checkpoint_written(
                {
                    "path": str(filepath),
                    "seconds": perf_counter() - started,
                    "bytes": Path(filepath).stat().st_size,
                    "step": trainer.global_step,
                }
            )

        trainer.save_checkpoint = timed_save
        return trainer


def compose_speed_config(
    campaign: Path,
    run_name: str,
    checkpoint_root: Path,
    external_asset_root: Path,
) -> DictConfig:
    inputs = campaign / "inputs"
    config_dir = Path.cwd() / "src/tasks/court_detection/configs"
    with initialize_config_dir(config_dir=str(config_dir), version_base="1.3"):
        return compose(
            config_name="train_data_scaling",
            overrides=[
                "data/source=synthetic_court_dataset_subset",
                "data.source.manifest=pool/A0.train.subset.json",
                "data.source.validation_manifest=pool/common.val.subset.json",
                "mixed.sources.tennis_court_detector.root=tcd",
                "mixed.sources.tennis_court_detector.registry=registry.json",
                f"paths.data_root={inputs}",
                f"paths.output_root={campaign}",
                f"paths.artifact_root={inputs}",
                f"paths.checkpoint_root={checkpoint_root}",
                f"paths.external_asset_root={external_asset_root}",
                f"training.step_schedule.max_steps={UPDATES}",
                f"training.step_schedule.validation_every_n_steps={UPDATES}",
                f"training.step_schedule.checkpoint_every_n_steps={UPDATES}",
                f"training.warmup_steps={WARMUP}",
                "training.compile.enabled=false",
                "training.checkpoint.save_top_k=0",
                "training.trainer.enable_progress_bar=false",
                "run.seed=42",
                f"run.output_dir=runs/{run_name}",
            ],
        )


def measure(
    campaign: Path,
    run_name: str,
    checkpoint_root: Path,
    external_asset_root: Path,
) -> dict[str, Any]:
    inputs = campaign / "inputs"
    foundation = read_json(inputs / "foundation.json")
    registry = read_json(inputs / "registry.json")
    if file_sha256(inputs / "registry.json") != foundation["real"]["registry_sha256"]:
        raise ValueError("The fixed real registry changed.")
    if file_sha256(inputs / "view-manifest.json") != foundation["view_manifest_sha256"]:
        raise ValueError("The frozen common view manifest changed.")
    for role in ("train", "fit_val"):
        ref = foundation["selection_files"][role]
        if file_sha256(inputs / ref["path"]) != ref["sha256"]:
            raise ValueError(f"Published {role} selection changed.")
    if foundation["counts"]["fit_val"]["images"] % BATCH_SIZE:
        raise ValueError("Synthetic fit validation must fill complete probe batches.")
    synthetic_batches = foundation["counts"]["fit_val"]["images"] // BATCH_SIZE
    run_dir = campaign / "runs" / run_name
    if run_dir.exists():
        raise FileExistsError(run_dir)
    config = compose_speed_config(
        campaign, run_name, checkpoint_root, external_asset_root
    )
    if not torch.cuda.is_available():
        raise RuntimeError("The speed probe requires CUDA.")
    torch.set_num_threads(1)
    started = perf_counter()
    timings = Timings(started)
    try:
        SpeedRunner(timings, synthetic_batches + REAL_VAL_BATCHES).run(config)
    except Exception:
        if run_dir.is_dir():
            (run_dir / "speed-partial.json").write_bytes(
                canonical_bytes(
                    {
                        "update_blocks": timings.update_blocks,
                        "completed_train_draws": len(timings.train_draws),
                        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
                        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
                    }
                )
            )
        raise
    wall = perf_counter() - started
    expected_real_ids = registry["splits"]["val"][: REAL_VAL_BATCHES * BATCH_SIZE]
    if (
        len(timings.train_draws) != UPDATES * BATCH_SIZE
        or timings.val_ids != expected_real_ids
        or len(timings.validation_batches) != REAL_VAL_BATCHES
        or len(timings.checkpoints) != 1
        or timings.checkpoints[0]["step"] != UPDATES
    ):
        raise ValueError(
            "The speed run did not cover the planned updates, val or checkpoint."
        )
    checkpoint = timings.checkpoints[0]
    checkpoint_path = Path(checkpoint["path"])
    checkpoint_start = perf_counter()
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    checkpoint_read_seconds = perf_counter() - checkpoint_start
    if payload["global_step"] != UPDATES:
        raise ValueError("Expected the exact update-100 checkpoint.")
    del payload
    checkpoint["sha256"] = file_sha256(checkpoint_path)
    steady = (
        statistics.mean(row["seconds"] for row in timings.update_blocks[1:])
        / MEASURE_EVERY
    )
    real_eval_batch_seconds = (
        timings.validation_batches[-1][1]
        - timings.validation_batches[VAL_WARMUP_BATCHES - 1][1]
    ) / (REAL_VAL_BATCHES - VAL_WARMUP_BATCHES)
    val_startup_and_synthetic = max(
        0.0,
        timings.validation_batches[VAL_WARMUP_BATCHES - 1][1]
        - VAL_WARMUP_BATCHES * real_eval_batch_seconds,
    )
    val_teardown = (
        timings.val_finished - timings.val_started - timings.validation_batches[-1][1]
    )
    eval_forward = {
        split: val_startup_and_synthetic
        + val_teardown
        + math.ceil(registry["summary"][split]["images"] / BATCH_SIZE)
        * real_eval_batch_seconds
        for split in ("val", "test")
    }
    return {
        "schema": "court_weather_sun_a0_speed_v1",
        "probe_only": True,
        "gpu": torch.cuda.get_device_name(),
        "device_total_bytes": torch.cuda.get_device_properties(0).total_memory,
        "torch": str(torch.__version__),
        "initial_state_sha256": timings.initial_weights,
        "train_draw_order_sha256": digest(timings.train_draws),
        "registry_sha256": foundation["real"]["registry_sha256"],
        "config_sha256": file_sha256(run_dir / "config.yaml"),
        "updates": UPDATES,
        "startup_seconds": timings.train_started - started,
        "fit_wall_seconds": wall,
        "steady_seconds_per_update": steady,
        "update_blocks": timings.update_blocks,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
        "real_validation_images_timed": len(timings.val_ids),
        "synthetic_validation_batches": synthetic_batches,
        "real_validation_order_sha256": digest(timings.val_ids),
        "validation_wall_seconds": timings.val_finished - timings.val_started,
        "validation_steady_seconds_per_batch": real_eval_batch_seconds,
        "full_pass_estimate_seconds_excluding_checkpoint_and_model_startup": eval_forward,
        "checkpoint_read_seconds": checkpoint_read_seconds,
        "checkpoint": checkpoint,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "checkpoint-root", "external-asset-root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--run-name", default="speed-a0-s42")
    args = parser.parse_args()
    campaign = args.campaign.resolve(strict=True)
    results = measure(
        campaign,
        args.run_name,
        args.checkpoint_root.resolve(strict=True),
        args.external_asset_root.resolve(strict=True),
    )
    report = campaign / "runs" / args.run_name / "speed.json"
    report.write_bytes(canonical_bytes(results))
    print(f"Speed receipt {report} {file_sha256(report)}", flush=True)


if __name__ == "__main__":
    main()
