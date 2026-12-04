"""Run the frozen #2710 fit or its dependent real-val evaluation."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from time import perf_counter
from typing import Any

import torch
from checkpoint_io import CHECKPOINT_WRITER
from fit_validation import (
    STANDARD_VALIDATION_WORKERS,
    VALIDATION_WORKERS,
    FitRunner,
    check_memory_probes,
)
from speed import (
    BATCH_SIZE,
    Timings,
    compose_speed_config,
    cuda_time,
    model_state_sha256,
)

from src.synthetic_data_generation.dataset.court.scale.core import (
    canonical_bytes,
    digest,
)
from src.synthetic_data_generation.dataset.court.scale.publication import read_json
from src.tasks.court_detection.ablation.evaluation import evaluate_checkpoint
from src.tasks.court_detection.training.runner import resolve_training_config
from src.utils.data.image_record_store import file_sha256
from src.utils.io import save_json_atomic
from src.utils.training_queue import read_completion

SERIES = "weather-sun-ablation-v1"
UPDATES = 1200
WARMUP = 120
SEED = 42
A0_ATTEMPT = 5
CONDITIONS = ("A0", "W1", "W2", "S1", "S2")
VIEW_SHA = "a253af5aff4927cc5dabdca095149e8bf7662e4d3136222637333ac89504494b"
FOUNDATION_SHA = "3cdf7b274b9fbbe68f391c8e41ea994504d617b419b0beb5dc51dbc374881b8d"
CHECKPOINT = f"update-{UPDATES:08d}.ckpt"
A0_PREVIOUS_SHA = "7b98a5ce21a12fc337efbb953f6062ef50bf4d684b64b67767f79c9ba24e41df"


def run_name(condition: str) -> str:
    # The original A0 run and its checkpoint remain available for comparison.
    return f"A0-s{SEED}-r{A0_ATTEMPT}" if condition == "A0" else f"{condition}-s{SEED}"


class FitAudit(Timings):
    def __init__(
        self,
        started: float,
        allowed: set[str],
        baseline: tuple[dict[str, str], list[str]] | None,
        run: Path,
        identity: dict[str, Any],
    ) -> None:
        super().__init__(started)
        self.allowed = allowed
        self.baseline = baseline
        self.run = run
        self.identity = identity
        self.checkpoint_audit: dict[str, Any] | None = None
        self.synthetic_val_ids: list[str] = []
        self.train_finished = 0.0

    def on_train_start(self, trainer, pl_module):
        super().on_train_start(trainer, pl_module)
        if trainer.global_step != 0:
            raise ValueError("Production must start at update zero.")
        if self.baseline is not None and self.initial_weights != self.baseline[0]:
            raise ValueError("Initial model state differs from A0.")
        save_json_atomic(
            {
                "schema": "court_weather_sun_fit_start_v1",
                **self.identity,
                "initial_weight_sha256": self.initial_weights,
                "train_draws": 0,
                "ordered_train_draws_sha256": digest([]),
            },
            self.run / "fit-start.json",
        )

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        if self.baseline is not None:
            offset = len(self.train_draws)
            if batch["sample_id"] != self.baseline[1][offset : offset + BATCH_SIZE]:
                raise ValueError(f"Draw order differs from A0 at offset {offset}.")

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not self.allowed.issuperset(batch["sample_id"]):
            raise ValueError("Training drew an ID outside the frozen B00 subset.")
        super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)

    def on_validation_start(self, trainer, pl_module):
        if trainer.global_step != UPDATES or self.checkpoint_audit is None:
            raise ValueError("Fit validation requires the recorded final checkpoint.")
        self.train_finished = cuda_time()
        super().on_validation_start(trainer, pl_module)

    def on_validation_batch_end(
        self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0
    ):
        for key in batch["sample_id"]:
            if key in self.allowed:
                raise ValueError("Training ID appeared in fit validation.")
            if key.startswith("B00:"):
                self.synthetic_val_ids.append(key)
            else:
                self.val_ids.append(key)

    def checkpoint_written(self, checkpoint: dict[str, Any]) -> None:
        super().checkpoint_written(checkpoint)
        path = Path(checkpoint["path"]).resolve(strict=True)
        if (
            len(self.checkpoints) != 1
            or checkpoint["step"] != UPDATES
            or len(self.train_draws) != UPDATES * BATCH_SIZE
            or path.name != CHECKPOINT
            or not path.is_relative_to(self.run)
        ):
            raise ValueError(
                "Unexpected final checkpoint or incomplete training draws."
            )
        checkpoint["path"] = str(path)
        checkpoint["sha256"] = file_sha256(path)
        (self.run / "train-draws.json").write_bytes(canonical_bytes(self.train_draws))
        self.checkpoint_audit = {
            "schema": "court_weather_sun_fit_checkpoint_v1",
            **self.identity,
            "initial_weight_sha256": self.initial_weights,
            "train_draws": len(self.train_draws),
            "ordered_train_draws_sha256": digest(self.train_draws),
            "checkpoint": checkpoint,
        }
        save_json_atomic(self.checkpoint_audit, self.run / "fit-checkpoint.json")


def check_sha(path: Path, expected: str) -> None:
    if file_sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def check_inputs(args: argparse.Namespace) -> tuple[dict, list[str], Any]:
    inputs = args.campaign / "inputs"
    check_sha(inputs / "foundation.json", FOUNDATION_SHA)
    foundation = read_json(inputs / "foundation.json")
    check_sha(inputs / "view-manifest.json", VIEW_SHA)
    views = read_json(inputs / "view-manifest.json")["samples"]
    check_sha(inputs / "registry.json", foundation["real"]["registry_sha256"])
    real_val = read_json(inputs / "registry.json")["splits"]["val"]
    for role in ("train", "fit_val"):
        selection = foundation["selection_files"][role]
        check_sha(inputs / selection["path"], selection["sha256"])
    for name, expected in foundation["real"]["store_sha256"].items():
        check_sha(inputs / "tcd" / name, expected)
    for path in (
        args.checkpoint_root / "dinov3/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth",
        args.external_asset_root / "dinov3/hubconf.py",
    ):
        if not path.is_file() or not os.access(path, os.R_OK):
            raise FileNotFoundError(path)
    config = compose_speed_config(
        args.campaign,
        run_name(args.condition),
        args.checkpoint_root,
        args.external_asset_root,
    )
    if config.data.num_workers != STANDARD_VALIDATION_WORKERS:
        raise ValueError("The frozen production training worker count changed.")
    schedule = config.training.step_schedule
    schedule.max_steps = UPDATES
    schedule.validation_every_n_steps = UPDATES
    schedule.checkpoint_every_n_steps = UPDATES
    config.training.warmup_steps = WARMUP
    if args.condition != "A0":
        from readiness import check_ready

        check_ready(
            inputs,
            args.condition,
            views,
            foundation,
            args.variant_sha256,
            args.qa_sha256,
        )
        config.data.source.appearance_manifest = (
            f"pool/appearance/{args.condition}/variant.json"
        )
    resolve_training_config(config)
    return views, real_val, config


def job_filename() -> str:
    return os.environ["TENNIS_RUN_ID"].removesuffix(".job") + ".job"


def check_environment(args: argparse.Namespace) -> None:
    if not args.campaign.is_absolute() or not args.campaign.is_dir():
        raise ValueError("Provide the absolute campaign directory.")
    args.campaign = args.campaign.resolve(strict=True)
    if not os.access(args.campaign, os.W_OK):
        raise PermissionError(args.campaign)
    queue_dir = os.environ.get("TRAINING_QUEUE_DIR")
    if (
        not args.queue.is_absolute()
        or not (args.queue / "control/completions").is_dir()
        or not queue_dir
        or args.queue.resolve() != Path(queue_dir).resolve()
    ):
        raise ValueError("The shared training queue must be configured explicitly.")


def cuda_init() -> None:
    job_filename()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Production requires the shared queue's single CUDA device.")
    torch.set_num_threads(1)
    device_bytes = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, 12 * 1024**3 / device_bytes))
    torch.cuda.reset_peak_memory_stats()


def memory_counters() -> dict[str, int]:
    return {
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
    }


def input_identity(args: argparse.Namespace) -> dict:
    return {
        "view_manifest_sha256": VIEW_SHA,
        "foundation_sha256": FOUNDATION_SHA,
        "variant_sha256": args.variant_sha256,
        "qa_receipt_sha256": args.qa_sha256,
    }


def read_baseline(campaign: Path, queue: Path) -> tuple[dict[str, str], list[str]]:
    directory = campaign / "runs" / run_name("A0")
    receipt = read_json(directory / "fit-receipt.json")
    completion = read_completion(queue, receipt["job"])
    if (
        completion is None
        or completion["state"] != "done"
        or receipt["condition"] != "A0"
        or receipt["schema"] != "court_weather_sun_fit_v1"
        or receipt["updates"] != UPDATES
        or receipt["warmup"] != WARMUP
        or receipt["seed"] != SEED
        or receipt["view_manifest_sha256"] != VIEW_SHA
        or receipt["foundation_sha256"] != FOUNDATION_SHA
        or receipt["variant_sha256"] is not None
        or receipt["checkpoint_writer"] != CHECKPOINT_WRITER
        or receipt["fit_validation_workers"] != VALIDATION_WORKERS
    ):
        raise ValueError("The frozen A0 fit must have succeeded before a variant fit.")
    check_fit_audit(directory, receipt)
    draw_path = directory / "train-draws.json"
    check_sha(draw_path, receipt["ordered_train_draws_sha256"])
    draws = json.loads(draw_path.read_bytes())
    if len(draws) != receipt["train_draws"] or len(draws) != UPDATES * BATCH_SIZE:
        raise ValueError("A0 draw sequence is incomplete.")
    return receipt["initial_weight_sha256"], draws


def check_fit_audit(run: Path, receipt: dict) -> None:
    start = run / "fit-start.json"
    checkpoint = run / "fit-checkpoint.json"
    check_sha(start, receipt["fit_start_sha256"])
    check_sha(checkpoint, receipt["fit_checkpoint_sha256"])
    for path in (start, checkpoint):
        observed = read_json(path)
        if (
            observed["job"] != receipt["job"]
            or observed["condition"] != receipt["condition"]
            or observed["initial_weight_sha256"] != receipt["initial_weight_sha256"]
            or observed["checkpoint_writer"] != receipt["checkpoint_writer"]
            or observed["fit_validation_workers"] != receipt["fit_validation_workers"]
        ):
            raise ValueError("The fit audit does not identify the requested run.")
    checkpoint_audit = read_json(checkpoint)
    for key in ("checkpoint", "ordered_train_draws_sha256", "train_draws"):
        if checkpoint_audit[key] != receipt[key]:
            raise ValueError("The saved checkpoint audit and fit receipt disagree.")


def checkpoint_weights(path: Path) -> dict[str, str]:
    payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if payload["global_step"] != UPDATES:
        raise ValueError("Checkpoint global step differs from the fixed update count.")
    return model_state_sha256(
        {
            name.removeprefix("model."): tensor
            for name, tensor in payload["state_dict"].items()
            if name.startswith("model.")
        }
    )


def compare_a0_checkpoints(campaign: Path, checkpoint: dict) -> dict:
    earlier = campaign / f"runs/A0-s{SEED}/logs/version_0/checkpoints" / CHECKPOINT
    check_sha(earlier, A0_PREVIOUS_SHA)
    earlier_weights = checkpoint_weights(earlier)
    current_weights = checkpoint_weights(Path(checkpoint["path"]))
    return {
        "earlier_checkpoint_sha256": A0_PREVIOUS_SHA,
        "current_checkpoint_sha256": checkpoint["sha256"],
        "checkpoint_bytes_match": checkpoint["sha256"] == A0_PREVIOUS_SHA,
        "earlier_weight_sha256": earlier_weights,
        "current_weight_sha256": current_weights,
        "weight_hashes_match": {
            part: earlier_weights[part] == current_weights[part]
            for part in earlier_weights
        },
    }


def fit(
    args: argparse.Namespace, run: Path, views: dict, real_val: list, config: Any
) -> None:
    if run.exists():
        raise FileExistsError(run)
    if args.condition == "A0":
        memory_probe = check_memory_probes(args.campaign, args.queue, args.after_probes)
        baseline = None
    else:
        memory_probe = None
        baseline = read_baseline(args.campaign, args.queue)
    started = perf_counter()
    cuda_init()
    identity = {
        "job": job_filename(),
        "condition": args.condition,
        "seed": SEED,
        "updates": UPDATES,
        "warmup": WARMUP,
        "train_workers": config.data.num_workers,
        "fit_validation_workers": VALIDATION_WORKERS,
        "checkpoint_writer": CHECKPOINT_WRITER,
        "validation_memory_probe": memory_probe,
        **input_identity(args),
    }
    audit = FitAudit(
        started, {row["sample_id"] for row in views["train"]}, baseline, run, identity
    )
    FitRunner(audit, None).run(config)
    elapsed = cuda_time() - started
    if (
        len(audit.train_draws) != UPDATES * BATCH_SIZE
        or audit.synthetic_val_ids != [row["sample_id"] for row in views["fit_val"]]
        or audit.val_ids != real_val
        or not audit.val_finished
        or audit.checkpoint_audit is None
    ):
        raise ValueError("Fit did not cover the fixed draws, validation or checkpoint.")
    receipt = {
        **audit.checkpoint_audit,
        "schema": "court_weather_sun_fit_v1",
        "fit_start_sha256": file_sha256(run / "fit-start.json"),
        "fit_checkpoint_sha256": file_sha256(run / "fit-checkpoint.json"),
        "validation": {
            "synthetic": len(audit.synthetic_val_ids),
            "real": len(real_val),
            "seconds": audit.val_finished - audit.val_started,
            "ordered_real_ids_sha256": digest(real_val),
        },
        "seconds": {
            "fit": elapsed,
            "startup": audit.train_started - started,
            "train_until_validation": audit.train_finished - audit.train_started,
        },
        **memory_counters(),
    }
    save_json_atomic(receipt, run / "fit-receipt.json")


def evaluate(args: argparse.Namespace, run: Path, output: Path, real_val: list) -> None:
    completion = read_completion(args.queue, args.after_fit)
    if completion is None or completion["state"] != "done":
        raise ValueError(f"Required fit job did not succeed: {args.after_fit}")
    receipt = read_json(run / "fit-receipt.json")
    if (
        receipt["schema"] != "court_weather_sun_fit_v1"
        or receipt["job"] != args.after_fit
        or receipt["condition"] != args.condition
        or receipt["seed"] != SEED
        or receipt["updates"] != UPDATES
        or receipt["warmup"] != WARMUP
        or receipt["fit_validation_workers"] != VALIDATION_WORKERS
        or receipt["checkpoint_writer"] != CHECKPOINT_WRITER
        or any(receipt[key] != value for key, value in input_identity(args).items())
    ):
        raise ValueError(
            "Fit receipt does not identify the requested same-condition run."
        )
    check_fit_audit(run, receipt)
    checkpoint = Path(receipt["checkpoint"]["path"]).resolve(strict=True)
    if checkpoint.name != CHECKPOINT or not checkpoint.is_relative_to(run):
        raise ValueError("Invalid fit checkpoint path.")
    check_sha(checkpoint, receipt["checkpoint"]["sha256"])
    if output.exists():
        raise FileExistsError(output)
    started = perf_counter()
    comparison = (
        compare_a0_checkpoints(args.campaign, receipt["checkpoint"])
        if args.condition == "A0"
        else None
    )
    cuda_init()
    evaluation = evaluate_checkpoint(
        checkpoint,
        output,
        expected_step=UPDATES,
        real_split="val",
        series=SERIES,
    )
    scored = evaluation["splits"]["tennis_court_detector-val"]
    if scored["sample_ids"] != real_val or scored["count"] != len(real_val):
        raise ValueError("Evaluation did not score the frozen real-val IDs in order.")
    (output / "val-receipt.json").write_bytes(
        canonical_bytes(
            {
                "schema": "court_weather_sun_val_v1",
                "job": job_filename(),
                "after_fit": args.after_fit,
                "condition": args.condition,
                "seed": SEED,
                "updates": UPDATES,
                **input_identity(args),
                "checkpoint_sha256": receipt["checkpoint"]["sha256"],
                "checkpoint_comparison": comparison,
                "evaluation_sha256": file_sha256(output / "evaluation.json"),
                "val_count": scored["count"],
                "ordered_val_ids_sha256": scored["ordered_sample_ids_sha256"],
                "metrics": scored["metrics"],
                "seconds": cuda_time() - started,
                **memory_counters(),
            }
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "fit", "val"))
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--checkpoint-root", required=True, type=Path)
    parser.add_argument("--external-asset-root", required=True, type=Path)
    parser.add_argument("--queue", required=True, type=Path)
    parser.add_argument("--condition", required=True, choices=CONDITIONS)
    parser.add_argument("--variant-sha256")
    parser.add_argument("--qa-sha256")
    parser.add_argument("--after-fit")
    parser.add_argument("--after-probes", nargs=2)
    args = parser.parse_args()
    if bool(args.after_fit) != (args.stage == "val"):
        parser.error("Exactly the val stage requires --after-fit.")
    if bool(args.after_probes) != (args.condition == "A0" and args.stage == "fit"):
        parser.error("Exactly the A0 fit stage requires --after-probes CONTROL SERIAL.")
    if args.condition == "A0" and any((args.variant_sha256, args.qa_sha256)):
        parser.error("A0 uses the original published JPEGs.")
    check_environment(args)
    views, real_val, config = check_inputs(args)
    name = run_name(args.condition)
    run = args.campaign / "runs" / name
    output = args.campaign / "evaluation" / name / "val"
    if args.stage == "preflight":
        for path in (
            run,
            output,
            *(
                args.campaign / "telemetry" / f"{name}-{stage}.json"
                for stage in ("fit", "val")
            ),
        ):
            if path.exists():
                raise FileExistsError(path)
        print(
            f"{args.condition} ready: {len(views['train'])} train, {len(real_val)} real val"
        )
    elif args.stage == "fit":
        fit(args, run, views, real_val, config)
    else:
        evaluate(args, run, output, real_val)


if __name__ == "__main__":
    main()
