"""Limit fit validation workers while reusing the standard Court loader."""

from __future__ import annotations

import json
from math import isfinite
from pathlib import Path
from typing import Any

import pytorch_lightning as pl
from checkpoint_io import CHECKPOINT_WRITER, DirectCheckpointIO
from resource_guard import CONTROL_PROBE_HOST_LIMIT, GPU_LIMIT, PRODUCTION_HOST_LIMIT
from speed import SpeedRunner
from torch.utils.data import DataLoader

from src.synthetic_data_generation.dataset.court.scale.publication import read_json
from src.tasks.base.training.artifact_store import PublishingCheckpointIO
from src.tasks.court_detection.data.datamodule import CourtDetectionDataModule
from src.utils.data.image_record_store import file_sha256
from src.utils.training_queue import read_completion

VALIDATION_WORKERS = 0
STANDARD_VALIDATION_WORKERS = 4
PROBE_BATCHES = 10
PROBE_SCHEMA = "court_weather_sun_validation_memory_probe_v2"
PROBE_CHECKPOINT = Path(
    "diagnostics/a0-validation-memory-serial/fit/logs/version_0/checkpoints/update-00000010.ckpt"
)
PROBE_CHECKPOINT_SHA = (
    "e24b8c2aa961be70e841fdeb5a0d46ee5d655372c85966c450a0296c56921286"
)
SERIAL_PROBE_JOB = (
    "0-8203594009113236961_2026-12-04T17-39-50-886763038Z_3232215_"
    "i2710-a0-validation-memory-r4-serial.job"
)
SERIAL_PROBE_SHA = "5ae8d1a2ad02153118fffd2dae27d0da64422f2872a1a58fd05efea9eb3bbd46"
SERIAL_TELEMETRY_SHA = (
    "c671b361ffea10c2f73309ce5f1b0516a85756f983de5cde7086f8dbab5b2f70"
)


def probe_tag(mode: str) -> str:
    return {
        "control": "a0-validation-memory-r5-control",
        "serial": "a0-validation-memory-r4-serial",
    }[mode]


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
    def build_datamodule(self, config: Any) -> CourtDetectionDataModule:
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


def read_memory_probe(campaign: Path, queue: Path, mode: str, job: str) -> dict:
    completion = read_completion(queue, job)
    if completion is None or completion["state"] != "done":
        raise ValueError(f"The {mode} validation memory probe did not succeed: {job}")
    tag = probe_tag(mode)
    probe_path = campaign / "diagnostics" / tag / "probe.json"
    telemetry_path = campaign / "telemetry" / f"{tag}.json"
    serial = mode == "serial"
    if serial and (
        job != SERIAL_PROBE_JOB
        or file_sha256(probe_path) != SERIAL_PROBE_SHA
        or file_sha256(telemetry_path) != SERIAL_TELEMETRY_SHA
    ):
        raise ValueError("The frozen 0-worker probe receipts do not match.")
    report = read_json(probe_path)
    workers = VALIDATION_WORKERS if serial else STANDARD_VALIDATION_WORKERS
    metrics = report.get("metrics", {})
    if (
        report.get("schema") != PROBE_SCHEMA
        or report.get("completed") is not True
        or report.get("job") != job
        or report.get("validation_workers") != workers
        or report.get("checkpoint_writer") != CHECKPOINT_WRITER
        or report.get("source_checkpoint_sha256") != PROBE_CHECKPOINT_SHA
        or len(report.get("validation_batch_sha256", [])) != PROBE_BATCHES
        or not metrics
        or not all(isfinite(value) for value in metrics.values())
    ):
        raise ValueError(f"Incomplete validation memory probe: {job}")
    resources = read_json(telemetry_path)
    host_limit = PRODUCTION_HOST_LIMIT if serial else CONTROL_PROBE_HOST_LIMIT
    if resources["job"] != job or (
        not serial
        and (
            resources.get("host_limit_bytes") != host_limit
            or resources.get("gpu_limit_bytes") != GPU_LIMIT
        )
    ):
        raise ValueError(
            f"Resource receipt does not identify the expected probe: {job}"
        )
    peak_host = max(
        resources["peak_sampled_scope_anon_plus_mapped_bytes"],
        resources["peak_sampled_process_high_water_rss_bytes"],
        *(
            scope["anon_bytes"] + scope["file_mapped_bytes"]
            for scope in report["snapshots"].values()
        ),
    )
    peak_gpu = resources["peak_sampled_gpu_used_bytes"]
    if (
        resources["exit_code"] != 0
        or resources["samples"] <= 0
        or peak_host > host_limit
        or peak_gpu > GPU_LIMIT
    ):
        raise ValueError(
            f"The {mode} validation probe is outside its resource limits: "
            f"host {peak_host}/{host_limit}, GPU {peak_gpu}/{GPU_LIMIT} bytes."
        )
    return report


def validation_peak(report: dict) -> int:
    return max(
        scope["anon_bytes"] + scope["file_mapped_bytes"]
        for name, scope in report["snapshots"].items()
        if name.startswith("validation_")
    )


def check_memory_probes(campaign: Path, queue: Path, jobs: list[str]) -> dict:
    control_job, serial_job = jobs
    control = read_memory_probe(campaign, queue, "control", control_job)
    serial = read_memory_probe(campaign, queue, "serial", serial_job)
    differences: dict[str, Any] = {}
    if control["model_weight_sha256"] != serial["model_weight_sha256"]:
        differences["model_weight_sha256"] = [
            control["model_weight_sha256"],
            serial["model_weight_sha256"],
        ]
    inputs = {
        index: [lhs, rhs]
        for index, (lhs, rhs) in enumerate(
            zip(
                control["validation_batch_sha256"],
                serial["validation_batch_sha256"],
                strict=True,
            )
        )
        if lhs != rhs
    }
    if inputs:
        differences["validation_batch_sha256"] = inputs
    control_metrics, serial_metrics = control["metrics"], serial["metrics"]
    metrics = {
        key: [control_metrics.get(key), serial_metrics.get(key)]
        for key in control_metrics.keys() | serial_metrics.keys()
        if control_metrics.get(key) != serial_metrics.get(key)
    }
    if metrics:
        differences["metrics"] = metrics
    if differences:
        raise ValueError(
            "Validation probe differences (4 workers, 0 workers): "
            + json.dumps(differences, sort_keys=True)
        )
    return {
        "control_job": control["job"],
        "serial_job": serial["job"],
        "validation_batches_with_matching_inputs": PROBE_BATCHES,
        "control_validation_peak_host_bytes": validation_peak(control),
        "serial_validation_peak_host_bytes": validation_peak(serial),
        "validation_metrics_match": True,
        "source_checkpoint_sha256": PROBE_CHECKPOINT_SHA,
        "selected_validation_workers": VALIDATION_WORKERS,
    }
