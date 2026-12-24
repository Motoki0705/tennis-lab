"""Continue the 4-court model on one frozen image subset (run through the training queue)."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch
import yaml
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from src.tasks.court_detection.data.inputs.factory import build_court_input
from src.tasks.court_detection.data.inputs.synthetic_court_dataset_subset import (
    read_subset,
)
from src.tasks.court_detection.scaling.real_split import canonical_sha256
from src.tasks.court_detection.training.runner import resolve_training_config
from src.utils.data.image_record_store import file_sha256
from src.utils.io import write_json_atomic

BASE_SHA256 = "4519cf00d083de3c64f0ed48995668bb08cad9c82c94a23b2db5cc10aab2a5d4"
BASE_CONFIG = Path(
    "knowledge/runs/run-court-scene-diversity-colab-scene-4-s42/resolved-config.yaml"
)
COMMAND = (sys.executable, "-m", "src.tasks.court_detection.scripts.train",
           "--config-name", "train_data_scaling")  # fmt: skip
CONFIGS = Path("src/tasks/court_detection/configs")
# Everything that defines the model, its targets and its loss must equal the base run.
SAME_AS_BASE = (("model",), ("loss",), ("data", "processing"), ("data", "augmentation"),
                ("data", "batch_size"))  # fmt: skip


def validation_subset(subset: str) -> str:
    """Return the validation list with the same sources and seed as the training list."""
    condition, _, seed = subset.split("-")
    return f"val-far-{seed}" if condition == "far" else f"val-{seed}"


def overrides(args: argparse.Namespace, campaign: Path, main_root: Path) -> list[str]:
    updates = args.updates
    return [
        "data/source=synthetic_court_dataset_subset",
        f"data.source.manifest=pool/{args.subset}.subset.json",
        f"data.source.validation_manifest=pool/{validation_subset(args.subset)}.subset.json",
        "mixed.sources.tennis_court_detector.root=tcd",
        "mixed.sources.tennis_court_detector.registry=registry.json",
        f"paths.data_root={campaign / 'inputs'}",
        f"paths.output_root={campaign}",
        f"paths.artifact_root={campaign}",
        f"paths.checkpoint_root={main_root / 'ckpt'}",
        f"paths.external_asset_root={main_root / 'third_party'}",
        "data.batch_size=8",
        "model.encoder.backbone_name=dinov3_vits16",
        "model.encoder.checkpoint_path=dinov3/dinov3_vits16_pretrain_lvd1689m-08c60483.pth",
        "model.transformer_encoder.dim=384",
        "model.transformer_encoder.num_heads=6",
        "model.transformer_encoder.ffn_dim=1024",
        "run.init_weights={role:artifact,path:base.ckpt}",
        f"training.learning_rate={args.learning_rate}",
        f"training.warmup_steps={args.warmup}",
        f"training.step_schedule.max_steps={updates}",
        f"training.step_schedule.validation_every_n_steps={updates}",
        f"training.step_schedule.checkpoint_every_n_steps={updates}",
        "training.trainer.enable_progress_bar=false",
        f"run.seed={args.seed}",
        f"run.output_dir=runs/{args.name}",
    ]


def pick(config: dict[str, Any], path: tuple[str, ...]) -> Any:
    for key in path:
        config = config[key]
    return config


def same_as_base(config: dict[str, Any]) -> None:
    base = yaml.safe_load(BASE_CONFIG.read_text())
    for path in SAME_AS_BASE:
        if canonical_sha256(pick(base, path)) != canonical_sha256(pick(config, path)):
            raise ValueError(f"{'.'.join(path)} differs from the base run.")


def check(values: list[str]) -> None:
    """Fail before queueing: opening the pool takes minutes, everything else seconds."""
    with initialize_config_dir(config_dir=str(CONFIGS.resolve()), version_base="1.3"):
        config = compose(config_name="train_data_scaling", overrides=values)
    same_as_base(OmegaConf.to_container(config, resolve=True))
    _, mixed = resolve_training_config(config)
    source = mixed.sources["synthetic_court"]
    train, _ = read_subset(source.manifest, "train")
    val, _ = read_subset(source.validation_manifest, "val")
    if train["selection_seed"] != val["selection_seed"]:
        raise ValueError("The training and validation subsets do not belong together.")
    real = build_court_input(mixed.sources["tennis_court_detector"])
    print(len(train["samples"]), len(val["samples"]), len(real.records("val")))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--main-root", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--subset", required=True)
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--warmup", type=int, required=True)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--check-config", action="store_true")
    args = parser.parse_args()
    if args.check_config:
        check(overrides(args, args.campaign.resolve(), args.main_root.resolve()))
        return
    # One run keeps one CPU thread busy and the GPU about 60 %, so two may share it.
    if os.environ.get("TENNIS_RUN_ID") is None:
        raise RuntimeError("Training must run through the training queue.")
    campaign, main_root = (
        args.campaign.resolve(strict=True),
        args.main_root.resolve(strict=True),
    )
    run_dir = campaign / "runs" / args.name
    if run_dir.exists():
        raise FileExistsError(run_dir)
    if file_sha256(campaign / "base.ckpt") != BASE_SHA256:
        raise ValueError("The base checkpoint is not the agreed 4-court model.")
    subprocess.run([*COMMAND, *overrides(args, campaign, main_root)], check=True)
    (checkpoint,) = run_dir.glob(
        f"logs/version_*/checkpoints/update-{args.updates:08d}.ckpt"
    )
    payload = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    saved = OmegaConf.create(payload["hyper_parameters"]["config"])
    same_as_base(OmegaConf.to_container(saved, resolve=True))
    if payload["global_step"] != args.updates:
        raise ValueError(f"Stopped at update {payload['global_step']}.")
    del payload
    # Keep the final weights once; the runner's numbered copy would only duplicate them.
    final = campaign / "runs" / f"{args.name}.ckpt"
    shutil.move(checkpoint, final)
    write_json_atomic(
        campaign / "runs" / f"{args.name}.json",
        {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
         "checkpoint_sha256": file_sha256(final), "queue_run_id": os.environ["TENNIS_RUN_ID"],
         "subset_sha256": file_sha256(campaign / f"inputs/pool/{args.subset}.subset.json")},
    )  # fmt: skip


if __name__ == "__main__":
    main()
