"""Validation selection and paired CPU evaluation preserve training contracts."""

from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from src.tasks.slcs.evaluation.run_evaluation import (
    MONITOR,
)
from tests.support.tasks.slcs.dataset import (
    DEFAULT_FIXTURE_DINO_SPEC,
)


def checkpoints(root: Path) -> Path:
    directory = root / "logs/version_0/checkpoints"
    directory.mkdir(parents=True)
    best, other = directory / "epoch=2.ckpt", directory / "epoch=9.ckpt"
    torch.save({"epoch": 2, "test_error": 99}, best)
    torch.save({"epoch": 9, "test_error": 0}, other)
    os.utime(best, (1, 1))
    torch.save(
        {
            "epoch": 59,
            "callbacks": {
                "validation": {
                    "monitor": MONITOR,
                    "best_k_models": {
                        str(other): torch.tensor(4.0),
                        str(best): torch.tensor(2.0),
                    },
                    "best_model_path": str(
                        other
                    ),  # Stale convenience field is not a score.
                },
                "test": {"monitor": "test/error", "best_model_path": str(other)},
            },
        },
        directory / "last.ckpt",
    )
    return best


def evaluation_fixture_config(tmp_path: Path) -> DictConfig:
    config_dir = Path(__file__).resolve().parents[4] / "src/tasks/slcs/configs"
    with initialize_config_dir(config_dir=str(config_dir), version_base="1.3"):
        cfg = compose(config_name="train_real_rgb_pilot")
    cfg.paths = {
        "project_root": str(tmp_path),
        "data_root": str(tmp_path / "data"),
        "checkpoint_root": str(tmp_path / "ckpt"),
        "artifact_root": str(tmp_path / "outputs"),
        "output_root": str(tmp_path / "outputs"),
        "cache_root": str(tmp_path / "cache"),
        "external_asset_root": str(tmp_path / "external"),
    }
    cfg.data.dataset_root = "scene"
    cfg.data.split_file = "scene/splits.json"
    cfg.data.window_size = 8
    cfg.data.train_stride = 3
    cfg.data.eval_stride = 8
    cfg.data.quality.min_window_label_ratio = 0.37
    cfg.data.dino = asdict(DEFAULT_FIXTURE_DINO_SPEC)
    cfg.model.hidden_dim = 32
    cfg.model.num_shared_layers = 1
    cfg.model.ffn_dim = 64
    cfg.model.rope_dim = 8
    cfg.model.dino_patch_downsample_factor = 1
    cfg.run.output_dir = "slcs/train/example/run-001"
    return cfg
