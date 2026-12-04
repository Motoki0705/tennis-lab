"""Compare validation worker counts with identical frozen A0 model weights."""

from __future__ import annotations

import argparse
import hashlib
from collections.abc import Mapping
from pathlib import Path
from time import perf_counter

import pytorch_lightning as pl
import torch
from checkpoint_io import CHECKPOINT_WRITER, DirectCheckpointIO
from fit_validation import (
    PROBE_BATCHES,
    PROBE_CHECKPOINT,
    PROBE_CHECKPOINT_SHA,
    PROBE_SCHEMA,
    STANDARD_VALIDATION_WORKERS,
    VALIDATION_WORKERS,
    FitValidationDataModule,
    probe_tag,
)
from production import (
    SEED,
    check_environment,
    check_inputs,
    check_sha,
    cuda_init,
    job_filename,
)
from resource_guard import host_snapshot, scope_path
from speed import initial_state_sha256

from src.synthetic_data_generation.dataset.court.scale.core import canonical_bytes
from src.tasks.court_detection.data.datamodule import CourtDetectionDataModule
from src.tasks.court_detection.scaling.provenance import data_condition
from src.tasks.court_detection.training.lightning_module import (
    CourtDetectionLightningModule,
)
from src.utils.io import save_json_atomic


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


class ProbeAudit(pl.Callback):
    def __init__(self, output: Path, workers: int) -> None:
        self.output = output
        self.scope = scope_path()
        self.report = {
            "schema": PROBE_SCHEMA,
            "job": job_filename(),
            "validation_workers": workers,
            "source_checkpoint_sha256": PROBE_CHECKPOINT_SHA,
            "checkpoint_writer": CHECKPOINT_WRITER,
            "snapshots": {},
            "validation_batch_sha256": [],
        }
        self.val_started = 0.0

    def snapshot(self, name: str) -> None:
        self.report["snapshots"][name] = host_snapshot(self.scope)
        save_json_atomic(self.report, self.output)

    def on_validation_start(self, trainer, pl_module):
        self.val_started = perf_counter()
        self.snapshot("validation_start")

    def on_validation_batch_end(
        self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0
    ):
        self.report["validation_batch_sha256"].append(batch_sha256(batch))
        if batch_idx in (0, PROBE_BATCHES - 1):
            self.snapshot(f"validation_batch_{batch_idx}")

    def on_validation_end(self, trainer, pl_module):
        self.report["val_seconds"] = perf_counter() - self.val_started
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
    source = args.campaign / PROBE_CHECKPOINT
    check_sha(source, PROBE_CHECKPOINT_SHA)
    directory = args.campaign / "diagnostics" / probe_tag(args.mode)
    directory.mkdir(parents=True)

    cuda_init()
    pl.seed_everything(SEED, workers=True)
    torch.set_float32_matmul_precision(config.training.matmul_precision)
    serial = args.mode == "serial"
    if config.data.num_workers != STANDARD_VALIDATION_WORKERS:
        raise ValueError("The standard Court worker count changed.")
    workers = VALIDATION_WORKERS if serial else STANDARD_VALIDATION_WORKERS
    audit = ProbeAudit(directory / "probe.json", workers)
    data = (FitValidationDataModule if serial else CourtDetectionDataModule)(config)
    data.setup("fit")

    # Keep the training loader's workers and prefetch resident during validation,
    # as in a fit. Both probes use the same model with no additional optimizer step.
    training = iter(data.train_dataloader())
    try:
        audit.snapshot("before_checkpoint_write")
        writer = DirectCheckpointIO()
        payload = torch.load(source, map_location="cpu", weights_only=False, mmap=True)
        if payload["global_step"] != 10 or payload["hyper_parameters"][
            "data_condition"
        ] != data_condition(data):
            raise ValueError("The frozen probe checkpoint and Court inputs disagree.")
        saved = directory / "diagnostic.ckpt"
        writer.save_checkpoint(payload, saved)
        del payload
        audit.report["checkpoint_bytes"] = saved.stat().st_size
        audit.snapshot("after_checkpoint_write")
        payload = torch.load(saved, map_location="cpu", weights_only=False, mmap=True)
        model = CourtDetectionLightningModule(
            config,
            target_bundle_state=payload["hyper_parameters"]["target_bundle_state"],
        )
        model.load_state_dict(payload["state_dict"], strict=True)
        del payload
        audit.report["model_weight_sha256"] = initial_state_sha256(model.model)
        trainer = pl.Trainer(
            accelerator="gpu",
            devices=1,
            precision=config.training.trainer.precision,
            deterministic=config.training.trainer.deterministic,
            benchmark=config.training.trainer.benchmark,
            limit_val_batches=PROBE_BATCHES,
            enable_checkpointing=False,
            enable_progress_bar=False,
            logger=False,
            callbacks=[audit],
            inference_mode=False,
        )
        trainer.validate(model, dataloaders=data.val_dataloader(), verbose=False)
    finally:
        del training
    if len(
        audit.report["validation_batch_sha256"]
    ) != PROBE_BATCHES or not audit.report.get("metrics"):
        raise ValueError("Short validation did not complete.")
    audit.report["completed"] = True
    save_json_atomic(audit.report, audit.output)


if __name__ == "__main__":
    main()
