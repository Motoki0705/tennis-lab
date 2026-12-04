"""Limit fit validation workers while reusing the standard Court loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytorch_lightning as pl
from checkpoint_io import CHECKPOINT_WRITER, DirectCheckpointIO
from speed import SpeedRunner, Timings
from torch.utils.data import DataLoader

from src.synthetic_data_generation.dataset.court.scale.publication import read_json
from src.tasks.base.training.artifact_store import PublishingCheckpointIO
from src.tasks.court_detection.data.datamodule import CourtDetectionDataModule
from src.utils.training_queue import read_completion

VALIDATION_WORKERS = 0
STANDARD_VALIDATION_WORKERS = 4
VALIDATION_WORKER_COUNTS = (STANDARD_VALIDATION_WORKERS, VALIDATION_WORKERS)
PROBE_BATCHES = 10
PROBE_SCHEMA = "court_weather_sun_validation_memory_probe_v2"
PROBE_CHECKPOINT = Path(
    "diagnostics/a0-validation-memory-serial/fit/logs/version_0/checkpoints/update-00000010.ckpt"
)
PROBE_CHECKPOINT_SHA = (
    "e24b8c2aa961be70e841fdeb5a0d46ee5d655372c85966c450a0296c56921286"
)


def probe_tag(mode: str) -> str:
    return f"a0-validation-memory-r4-{mode}"


class FitValidationDataModule(CourtDetectionDataModule):
    def val_dataloader(self) -> DataLoader[Any]:
        # Construct the same loader with a smaller validation worker pool. The
        # training and source-evaluation loaders retain their configured worker count.
        train_workers = self.num_workers
        self.num_workers = VALIDATION_WORKERS
        try:
            return super().val_dataloader()
        finally:
            self.num_workers = train_workers


class FitRunner(SpeedRunner):
    def __init__(
        self,
        timings: Timings,
        val_batches: int | None,
        *,
        validation_workers: int,
    ) -> None:
        super().__init__(timings, val_batches)
        if validation_workers not in VALIDATION_WORKER_COUNTS:
            raise ValueError("Fit validation requires the selected probe worker count.")
        self.validation_workers = validation_workers

    def build_datamodule(self, config: Any) -> CourtDetectionDataModule:
        if self.validation_workers == STANDARD_VALIDATION_WORKERS:
            if config.data.num_workers != STANDARD_VALIDATION_WORKERS:
                raise ValueError(
                    "The configured standard validation worker count changed."
                )
            return super().build_datamodule(config)
        return FitValidationDataModule(
            config, mixed_config=self._require_mixed_config()
        )

    def build_trainer(self, *args: Any, **kwargs: Any) -> pl.Trainer:
        trainer = super().build_trainer(*args, **kwargs)
        writer = trainer.strategy.checkpoint_io
        if isinstance(writer, PublishingCheckpointIO):
            writer.local = DirectCheckpointIO()
        else:
            trainer.strategy.checkpoint_io = DirectCheckpointIO()
        return trainer


def check_memory_probes(campaign: Path, queue: Path, jobs: list[str]) -> dict:
    reports = []
    eligible = {}
    for mode, job in zip(("control", "serial"), jobs, strict=True):
        completion = read_completion(queue, job)
        if completion is None:
            raise ValueError(
                f"The {mode} validation memory probe did not finish: {job}"
            )
        tag = probe_tag(mode)
        report = read_json(campaign / "diagnostics" / tag / "probe.json")
        if (
            report.get("schema") != PROBE_SCHEMA
            or report.get("completed") is not True
            or report.get("job") != job
            or report.get("checkpoint_writer") != CHECKPOINT_WRITER
            or report.get("source_checkpoint_sha256") != PROBE_CHECKPOINT_SHA
            or len(report.get("validation_batch_sha256", [])) != PROBE_BATCHES
        ):
            raise ValueError(f"Incomplete validation memory probe: {job}")
        resources = read_json(campaign / "telemetry" / f"{tag}.json")
        if resources["job"] != job:
            raise ValueError(f"Resource receipt belongs to a different job: {job}")
        eligible[mode] = (
            completion["state"] == "done"
            and resources["exit_code"] == 0
            and resources["samples"] > 0
            and resources["peak_sampled_gpu_used_bytes"] <= 13 * 1024**3
            and max(
                resources["peak_sampled_scope_anon_plus_mapped_bytes"],
                resources["peak_sampled_process_high_water_rss_bytes"],
                *(
                    scope["anon_bytes"] + scope["file_mapped_bytes"]
                    for scope in report["snapshots"].values()
                ),
            )
            <= 8 * 1024**3
        )
        reports.append(report)

    control, serial = reports
    if (
        control["validation_workers"] != STANDARD_VALIDATION_WORKERS
        or serial["validation_workers"] != VALIDATION_WORKERS
        or any(
            control[key] != serial[key]
            for key in (
                "model_weight_sha256",
                "validation_batch_sha256",
            )
        )
    ):
        raise ValueError("The short validation probes disagree on their inputs.")
    if not control["metrics"] or control["metrics"] != serial["metrics"]:
        raise ValueError("The short validation probes disagree on measured metrics.")

    def validation_peak(report: dict) -> int:
        return max(
            scope["anon_bytes"] + scope["file_mapped_bytes"]
            for name, scope in report["snapshots"].items()
            if name.startswith("validation_")
        )

    control_peak = validation_peak(control)
    serial_peak = validation_peak(serial)
    if not any(eligible.values()):
        raise ValueError(
            "Neither validation worker setting stayed within the resource limits."
        )
    return {
        "control_job": control["job"],
        "serial_job": serial["job"],
        "validation_batches_with_matching_inputs": PROBE_BATCHES,
        "control_validation_peak_host_bytes": control_peak,
        "serial_validation_peak_host_bytes": serial_peak,
        "validation_metrics_match": True,
        "source_checkpoint_sha256": PROBE_CHECKPOINT_SHA,
        "selected_validation_workers": (
            STANDARD_VALIDATION_WORKERS if eligible["control"] else VALIDATION_WORKERS
        ),
    }
