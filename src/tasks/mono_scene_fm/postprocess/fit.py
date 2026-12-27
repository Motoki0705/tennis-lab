"""Rebuild the fixed post2 ankle ensemble from match001 train only (CPU)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256
from src.utils.io import save_json

from ..ball.audit import TEACHER
from ..evaluation.metrics import correspondence
from ..features.inputs import INPUT_SHA, VideoInputs
from ..generate_dataset.dataset import publish
from ..skeleton.store import MANIFEST_SHA, SkeletonStore
from ..training.data import Example, read_teacher
from .ankles import SEEDS, WEIGHTS_SHA, features, network, normalize

EPOCHS = 12
BATCH = 2048


def samples(example: Example) -> tuple[np.ndarray, np.ndarray]:
    if example.row["split"] != "train" or example.pose is None:
        raise ValueError("Ankle fitting requires train skeletons")
    f = features(example.camera(), example.pose.joints.numpy())
    pelvis = example.teacher["player_position"][..., :2]
    valid = example.teacher["player_smpl_valid"]
    order, _ = correspondence(f.xy, pelvis, valid)
    keep = valid & f.seen[order][None]
    residual = pelvis - f.xy[:, order]
    target = np.stack(
        [(residual * axis[:, order]).sum(-1) for axis in (f.radial, f.transverse)], -1
    )
    return f.values[:, order][keep], target[keep]


def training_data(
    source: VideoInputs, poses: SkeletonStore
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    teacher = source.inputs.parent / "teacher"
    labels = FileRef(teacher / "manifest.json", TEACHER).read_json()
    records = {r["file"]: r for r in labels["examples"] if r["split"] == "train"}
    rows = [r for r in source.rows if r["split"] == "train"]
    if len(rows) != 176 or len({r["clip"] for r in rows}) != 44:
        raise ValueError("Expected 44 train clips and all four views")
    inputs, targets, names = [], [], []
    for row in rows:
        table = source.read(row)
        t = read_teacher(teacher, records[row["file"]], row, table)
        e = Example(row, table, t, (), poses.read(row, table))
        x, y = samples(e)
        inputs.append(x)
        targets.append(y)
        names.append(e.name)
    return np.concatenate(inputs), np.concatenate(targets), names


def fit(x: Tensor, y: Tensor, seed: int) -> nn.Sequential:
    torch.manual_seed(seed)
    model = network()
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    optimizer = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=0.05)
    steps = EPOCHS * ((len(x) + BATCH - 1) // BATCH)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 2e-3, total_steps=steps)
    for _ in range(EPOCHS):
        for i in torch.randperm(len(x)).split(BATCH):
            loss = nn.functional.smooth_l1_loss(model(x[i]), y[i], beta=0.1)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
    return model.eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--skeleton-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    source = VideoInputs(args.data)
    with publish(args.output) as directory:
        values, labels, names = training_data(
            source, SkeletonStore(source, args.skeleton_dir)
        )
        mu, sd = np.nanmean(values, 0), np.nanstd(values, 0) + 1e-3
        x, y = normalize(values, mu, sd), torch.from_numpy(labels.astype(np.float32))
        nets = [fit(x, y, seed).state_dict() for seed in SEEDS]
        path = directory / "nets.pt"
        torch.save(
            dict(nets=nets, mu=torch.from_numpy(mu), sd=torch.from_numpy(sd)), path
        )
        digest = file_sha256(path)
        if digest != WEIGHTS_SHA:
            raise ValueError(f"Rebuilt weights differ from post2: {digest}")
        save_json(
            dict(
                weights_sha256=digest,
                inputs_sha256=INPUT_SHA,
                skeleton_sha256=MANIFEST_SHA,
                teacher_sha256=TEACHER,
                seeds=SEEDS,
                epochs=EPOCHS,
                batch=BATCH,
                train=names,
                samples=len(x),
                torch=torch.__version__,
                numpy=np.__version__,
            ),
            directory / "manifest.json",
        )


if __name__ == "__main__":
    main()
