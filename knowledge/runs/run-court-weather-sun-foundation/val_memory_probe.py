"""Trace the final fit validation boundary on a short pair of fresh A0 fits."""

from __future__ import annotations

import argparse
import hashlib
from collections.abc import Mapping
from pathlib import Path
from time import perf_counter

import torch
from fit_validation import VALIDATION_WORKERS, FitRunner
from production import check_environment, check_inputs, cuda_init, job_filename
from resource_guard import host_snapshot, scope_path
from speed import Timings

from src.synthetic_data_generation.dataset.court.scale.core import (
    canonical_bytes,
    digest,
)
from src.utils.io import save_json_atomic

UPDATES = 10
WARMUP = 1
VAL_BATCHES = 10


def batch_sha256(batch: Mapping) -> str:
    h = hashlib.sha256()

    def update(value):
        if isinstance(value, torch.Tensor):
            data = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
            h.update(canonical_bytes(["tensor", list(value.shape), str(value.dtype)]))
            h.update(memoryview(data.numpy()))
        elif isinstance(value, Mapping):
            h.update(canonical_bytes(["mapping", sorted(value)]))
            for key in sorted(value):
                update(value[key])
        elif isinstance(value, (list, tuple)):
            h.update(canonical_bytes(["sequence", len(value)]))
            for item in value:
                update(item)
        else:
            h.update(canonical_bytes(["scalar", value]))

    update(batch)
    return h.hexdigest()


class ProbeAudit(Timings):
    def __init__(self, output: Path, workers: int) -> None:
        super().__init__(perf_counter())
        self.output = output
        self.scope = scope_path()
        self.report = {
            "schema": "court_weather_sun_validation_memory_probe_v1",
            "job": job_filename(),
            "validation_workers": workers,
            "snapshots": {},
            "validation_batch_sha256": [],
        }

    def snapshot(self, name: str) -> None:
        self.report["snapshots"][name] = host_snapshot(self.scope)
        save_json_atomic(self.report, self.output)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)
        if trainer.global_step == UPDATES:
            self.report["initial_weight_sha256"] = self.initial_weights
            self.report["draw_order_sha256"] = digest(self.train_draws)
            self.snapshot("last_train_batch")

    def on_validation_start(self, trainer, pl_module):
        super().on_validation_start(trainer, pl_module)
        self.snapshot("validation_start")

    def on_validation_batch_end(
        self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0
    ):
        self.report["validation_batch_sha256"].append(batch_sha256(batch))
        if batch_idx in (0, VAL_BATCHES - 1):
            self.snapshot(f"validation_batch_{batch_idx}")

    def on_validation_end(self, trainer, pl_module):
        super().on_validation_end(trainer, pl_module)
        self.report["val_seconds"] = self.val_finished - self.val_started
        self.report["metrics"] = {
            key: float(value)
            for key, value in trainer.callback_metrics.items()
            if key.startswith("val/")
        }
        self.snapshot("validation_end")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("control", "serial"))
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--checkpoint-root", required=True, type=Path)
    parser.add_argument("--external-asset-root", required=True, type=Path)
    parser.add_argument("--queue", required=True, type=Path)
    args = parser.parse_args()
    args.condition = "A0"
    check_environment(args)
    _, _, config = check_inputs(args)
    tag = f"a0-validation-memory-{args.mode}"
    scope = args.campaign / "diagnostics" / tag
    scope.mkdir(parents=True)
    config.run.output_dir = f"diagnostics/{tag}/fit"
    schedule = config.training.step_schedule
    schedule.max_steps = UPDATES
    schedule.validation_every_n_steps = UPDATES
    schedule.checkpoint_every_n_steps = UPDATES
    config.training.warmup_steps = WARMUP

    cuda_init()
    serial = args.mode == "serial"
    workers = VALIDATION_WORKERS if serial else config.data.num_workers
    audit = ProbeAudit(scope / "probe.json", workers)
    FitRunner(audit, VAL_BATCHES, serial_validation=serial).run(config)
    if (
        len(audit.report["validation_batch_sha256"]) != VAL_BATCHES
        or not audit.val_finished
    ):
        raise ValueError("Short validation did not complete.")
    audit.report["completed"] = True
    save_json_atomic(audit.report, audit.output)


if __name__ == "__main__":
    main()
