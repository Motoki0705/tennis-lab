"""Continue one agreed model on one frozen image subset (run through the training queue)."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from src.tasks.court_detection.configuration import CourtTrainingConfig
from src.tasks.court_detection.data.bundle_state import (
    deserialize_target_bundle,
    same_model_outputs,
)
from src.tasks.court_detection.data.contracts import CourtTargetBundleSpec
from src.tasks.court_detection.data.inputs.factory import build_court_input
from src.tasks.court_detection.data.inputs.synthetic_court import (
    SYNTHETIC_COURT_INPUT_SPEC,
)
from src.tasks.court_detection.data.inputs.synthetic_court_dataset_subset import (
    read_subset,
)
from src.tasks.court_detection.data.processing.targets import build_target_builder
from src.tasks.court_detection.scaling.real_split import canonical_sha256
from src.tasks.court_detection.training.runner import resolve_training_config
from src.utils.data.image_record_store import file_sha256
from src.utils.io import write_json_atomic


@dataclass(frozen=True)
class Base:
    """Weights that a run starts from, and the settings that rebuild their model."""

    role: str
    path: str
    sha256: str
    overrides: tuple[str, ...]


BASES = {
    "scene-4": Base(
        "artifact",
        "base.ckpt",
        "4519cf00d083de3c64f0ed48995668bb08cad9c82c94a23b2db5cc10aab2a5d4",
        (
            "model.encoder.backbone_name=dinov3_vits16",
            "model.encoder.checkpoint_path=dinov3/dinov3_vits16_pretrain_lvd1689m-08c60483.pth",
            "model.transformer_encoder.dim=384",
            "model.transformer_encoder.num_heads=6",
            "model.transformer_encoder.ffn_dim=1024",
        ),
    ),
    # The model that scene reconstruction uses. Its dense targets are the older ones.
    "deployed": Base(
        "checkpoint",
        "court_detection/multiscale_depth3/b863df1f01f0.ckpt",
        "b863df1f01f00d2ff00a21d56a461879e3c5af193a9f32cec47a88d2842f8383",
        (
            "model.encoder.backbone_name=dinov3_vitb16",
            "model.encoder.checkpoint_path=dinov3/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth",
            *(
                f"model.dense_head.{h}.depth=3"
                for h in ("kp", "seg", "line", "semantic_line")
            ),
            "data.processing.targets=[{kind:kp,sigma_ratio:0.01},"
            "{kind:seg,target_schema:court_cell_segmentation_single_court_v2},"
            "{kind:line,target_schema:court_line_binary_75mm_150mm_single_court_v3},"
            "{kind:semantic_line,target_schema:court_line_semantic_camera_view_75mm_150mm_single_court_v1}]",
        ),
    ),
}
COMMAND = (sys.executable, "-m", "src.tasks.court_detection.scripts.train",
           "--config-name", "train_data_scaling")  # fmt: skip
CONFIGS = Path("src/tasks/court_detection/configs")
# Everything that defines the model, its targets and its loss must equal the base run.
# Only the image size may differ: the deployed model saw several, now one is allowed.
SAME_AS_BASE = (("model",), ("loss",), ("data", "processing", "targets"),
                ("data", "augmentation"), ("data", "batch_size"))  # fmt: skip


def validation_subset(subset: str) -> str:
    """Return the validation list with the same sources and seed as the training list."""
    condition, _, seed = subset.split("-")
    own = condition in {"far", "timing"}
    return f"val-{condition}-{seed}" if own else f"val-{seed}"


def overrides(args: argparse.Namespace, campaign: Path, main_root: Path) -> list[str]:
    updates, base = args.updates, BASES[args.base]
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
        *base.overrides,
        f"run.init_weights={{role:{base.role},path:{base.path}}}",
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


def base_path(name: str, campaign: Path, main_root: Path) -> Path:
    """Return the agreed weights, never another file at the same place."""
    base = BASES[name]
    path = (campaign if base.role == "artifact" else main_root / "ckpt") / base.path
    if file_sha256(path) != base.sha256:
        raise ValueError(f"{path} is not the agreed {name} model.")
    return path


def same_as_base(config: dict[str, Any], base: Path) -> None:
    payload = torch.load(base, map_location="cpu", mmap=True, weights_only=False)
    saved: Any = OmegaConf.to_container(
        OmegaConf.create(payload["hyper_parameters"]["config"]), resolve=True
    )
    # The backbone file has moved since; its name carries the hash of its content.
    encoder = saved["model"]["encoder"]
    encoder["checkpoint_path"] = encoder["checkpoint_path"].replace(
        "/checkpoints/", "/"
    )
    saved["data"]["augmentation"]["train_scales"] = config["data"]["augmentation"][
        "train_scales"
    ]
    for path in SAME_AS_BASE:
        if canonical_sha256(pick(saved, path)) != canonical_sha256(pick(config, path)):
            raise ValueError(f"{'.'.join(path)} differs from the base run.")


def same_targets_as_base(config: CourtTrainingConfig, base: Path) -> None:
    """Refuse now what the runner would refuse only after opening the whole pool."""
    payload = torch.load(base, map_location="cpu", mmap=True, weights_only=False)
    specs = [
        build_target_builder(target, input_spec=SYNTHETIC_COURT_INPUT_SPEC).spec
        for target in config.data.processing.targets
    ]
    if not same_model_outputs(
        deserialize_target_bundle(payload["hyper_parameters"]["target_bundle_state"]),
        CourtTargetBundleSpec({spec.kind: spec for spec in specs}),
    ):
        raise ValueError("The base model predicts other targets.")


def check(values: list[str], base: Path) -> None:
    """Fail before queueing: opening the pool takes minutes, everything else seconds."""
    with initialize_config_dir(config_dir=str(CONFIGS.resolve()), version_base="1.3"):
        config = compose(config_name="train_data_scaling", overrides=values)
    same_as_base(OmegaConf.to_container(config, resolve=True), base)
    standard, mixed = resolve_training_config(config)
    same_targets_as_base(CourtTrainingConfig.from_config(standard), base)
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
    parser.add_argument("--base", choices=BASES, required=True)
    parser.add_argument("--subset", required=True)
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--warmup", type=int, required=True)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--check-config", action="store_true")
    args = parser.parse_args()
    campaign, main_root = (
        args.campaign.resolve(strict=True),
        args.main_root.resolve(strict=True),
    )
    base = base_path(args.base, campaign, main_root)
    if args.check_config:
        check(overrides(args, campaign, main_root), base)
        return
    # One run keeps one CPU thread busy and the GPU about 60 %, so two may share it.
    if os.environ.get("TENNIS_RUN_ID") is None:
        raise RuntimeError("Training must run through the training queue.")
    run_dir = campaign / "runs" / args.name
    if run_dir.exists():
        raise FileExistsError(run_dir)
    subprocess.run([*COMMAND, *overrides(args, campaign, main_root)], check=True)
    (checkpoint,) = run_dir.glob(
        f"logs/version_*/checkpoints/update-{args.updates:08d}.ckpt"
    )
    payload = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    saved = OmegaConf.create(payload["hyper_parameters"]["config"])
    same_as_base(OmegaConf.to_container(saved, resolve=True), base)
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
