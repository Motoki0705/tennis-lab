"""CPU annotation preview of RGB augmentation; no model predictions are fabricated."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw

from src.tasks.ball_detection.configuration import require_external_outputs
from src.tasks.ball_detection.configuration import research_path_resolver as resolver
from src.tasks.ball_detection.data.augmentation.video import (
    AugmentationConfig,
    VideoAugmenter,
)
from src.tasks.ball_detection.data.datasets.reader import BallDataset, open_dataset
from src.tasks.ball_detection.data.selection import SelectedClip
from src.tasks.ball_detection.data.teacher import preview_pseudo_labels
from src.tasks.ball_detection.data.windows.all_frames import LABEL_KINDS
from src.tasks.ball_detection.data.windows.plan import clip_targets, window_uv
from src.utils.configuration import (
    BoundaryPathField,
    NonHydraPathBoundary,
    PathDirection,
    PathKind,
    PathRole,
)

PATH_BOUNDARY = NonHydraPathBoundary(
    name="ball_detection.preview_posttraining_augmentation",
    fields=(
        BoundaryPathField(
            "dataset",
            PathRole.DATA,
            PathDirection.INPUT,
            PathKind.DIRECTORY,
            must_exist=True,
        ),
        BoundaryPathField(
            "augmentation_config",
            PathRole.PROJECT,
            PathDirection.INPUT,
            PathKind.FILE,
            must_exist=True,
        ),
        BoundaryPathField(
            "output", PathRole.OUTPUT, PathDirection.OUTPUT, PathKind.DIRECTORY
        ),
    ),
)


def window_batch(dataset: BallDataset, clip_id: str, start: int) -> dict[str, Any]:
    """Read one 32-frame window with the targets the long-sequence reader trains on."""
    clip = dataset.read_clip(clip_id)
    if not 0 <= start <= len(clip) - 32:
        raise ValueError("Expected a complete 32-frame clip window")
    dataset.verify_shard(clip_id)
    selected = SelectedClip(
        clip.metadata,
        clip.split,
        first_row=0,
        pseudo_labels=preview_pseudo_labels(clip.metadata.dataset),
    )
    targets = clip_targets(clip, selected, "observed_only")
    window = slice(start, start + 32)
    codes = targets.codes[window]
    valid = codes == LABEL_KINDS.index("observed")
    uv = window_uv(
        targets.uv[window], clip.metadata.native_size, endpoints=selected.endpoints
    )
    rgb_frames = np.stack(
        [clip[i].image.read_bgr()[:, :, ::-1] for i in range(start, start + 32)]
    )
    return dict(
        clip_id=[clip_id],
        start=[start],
        frame_step=[1],
        rgb=torch.from_numpy(rgb_frames).permute(0, 3, 1, 2)[None],
        uv=torch.from_numpy(uv)[None],
        position_valid=torch.from_numpy(valid)[None],
        label_kind=torch.from_numpy(codes)[None],
        timestamps=torch.from_numpy(targets.axis.times[window])[None],
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--augmentation-config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--clip-id", required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--targeted-demo",
        action="store_true",
        help="Force a ball-near mask for annotation review only",
    )
    args = p.parse_args()
    names = ("dataset", "augmentation_config", "output")
    paths = PATH_BOUNDARY.validate(
        {k: getattr(args, k) for k in names},
        resolver=resolver(
            args.augmentation_config.parent,
            (args.dataset,),
            (args.output,),
            args.output.parent,
        ),
    )
    for key in names:
        setattr(args, key, paths.declared(key).path)
    require_external_outputs(
        [args.dataset],
        args.output,
        *(args.output / name for name in ("augmentation.gif", "augmentation.png", "trace.json")),
    )
    torch.set_num_threads(2)
    dataset = open_dataset(args.dataset)
    start = args.start
    batch = window_batch(dataset, args.clip_id, start)
    config = AugmentationConfig.load(args.augmentation_config)
    if args.targeted_demo:
        config = replace(config, targeted_probability=1.0)
    rgb, transformed, audit = VideoAugmenter(config, args.seed)(
        batch["rgb"], batch, epoch=0, profile="combined"
    )
    frames = []
    for t in range(32):
        canvas = Image.new("RGB", (960, 294), "white")
        for panel, (images, labels) in enumerate(
            ((batch["rgb"], batch), (rgb, transformed))
        ):
            image = Image.fromarray(images[0, t].permute(1, 2, 0).numpy()).resize(
                (480, 270)
            )
            if bool(labels["position_valid"][0, t]):
                x, y = labels["uv"][0, t].tolist()
                ImageDraw.Draw(image).ellipse(
                    (x * 479 - 4, y * 269 - 4, x * 479 + 4, y * 269 + 4),
                    outline="lime",
                    width=2,
                )
            canvas.paste(image, (panel * 480, 24))
        hidden = bool(audit["artificially_occluded"][0, t])
        ImageDraw.Draw(canvas).text(
            (5, 5),
            f"Original (left) / augmented (right) | green = GT | synthetic occlusion = {hidden}",
            fill="black",
        )
        frames.append(canvas)
    args.output.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        args.output / "augmentation.gif",
        save_all=True,
        append_images=frames[1:],
        duration=100,
        loop=0,
    )
    covered = audit["artificially_occluded"][0].nonzero().flatten().tolist()
    frame_index = covered[0] if covered else 16
    frames[frame_index].save(args.output / "augmentation.png")
    (args.output / "trace.json").write_text(
        json.dumps(
            dict(
                dataset_digest=dataset.digest,
                start=start,
                clip_id=batch["clip_id"][0],
                decoder="opencv CPU preview only",
                seed=args.seed,
                preview_override_targeted=args.targeted_demo,
                augmentation=asdict(config),
                timestamps=batch["timestamps"].tolist(),
                original_position_valid=batch["position_valid"].tolist(),
                transformed_position_valid=transformed["position_valid"].tolist(),
                original_uv=batch["uv"].tolist(),
                transformed_uv=transformed["uv"].tolist(),
                **{key: value.tolist() for key, value in audit.items()},
            ),
            indent=2,
        )
    )
