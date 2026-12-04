"""Limit fit validation workers while reusing the standard Court loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from speed import SpeedRunner, Timings
from torch.utils.data import DataLoader

from src.synthetic_data_generation.dataset.court.scale.publication import read_json
from src.tasks.court_detection.data.datamodule import CourtDetectionDataModule
from src.utils.training_queue import read_completion

VALIDATION_WORKERS = 0
PROBE_BATCHES = 10
PROBE_SCHEMA = "court_weather_sun_validation_memory_probe_v1"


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
        serial_validation: bool = True,
    ) -> None:
        super().__init__(timings, val_batches)
        self.serial_validation = serial_validation

    def build_datamodule(self, config: Any) -> CourtDetectionDataModule:
        if not self.serial_validation:
            return super().build_datamodule(config)
        return FitValidationDataModule(
            config, mixed_config=self._require_mixed_config()
        )


def check_memory_probes(campaign: Path, queue: Path, jobs: list[str]) -> dict:
    reports = []
    for mode, job in zip(("control", "serial"), jobs, strict=True):
        completion = read_completion(queue, job)
        if completion is None or completion["state"] != "done":
            raise ValueError(
                f"The {mode} validation memory probe did not succeed: {job}"
            )
        tag = f"a0-validation-memory-{mode}"
        report = read_json(campaign / "diagnostics" / tag / "probe.json")
        if (
            report.get("schema") != PROBE_SCHEMA
            or report.get("completed") is not True
            or report.get("job") != job
            or len(report.get("validation_batch_sha256", [])) != PROBE_BATCHES
        ):
            raise ValueError(f"Incomplete validation memory probe: {job}")
        reports.append(report)

    control, serial = reports
    if (
        control["validation_workers"] != 4
        or serial["validation_workers"] != VALIDATION_WORKERS
        or any(
            control[key] != serial[key]
            for key in (
                "initial_weight_sha256",
                "draw_order_sha256",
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
    if serial_peak >= control_peak or serial_peak > 8 * 1024**3:
        raise ValueError(
            "The serial validation probe did not lower host memory within the limit."
        )
    return {
        "control_job": control["job"],
        "serial_job": serial["job"],
        "validation_batches_with_matching_inputs": PROBE_BATCHES,
        "control_validation_peak_host_bytes": control_peak,
        "serial_validation_peak_host_bytes": serial_peak,
        "validation_metrics_match": True,
    }
