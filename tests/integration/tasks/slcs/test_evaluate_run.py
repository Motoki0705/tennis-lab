"""Validation selection and paired CPU evaluation preserve training contracts."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf

from src.tasks.slcs.data.splits import save_split_file
from src.tasks.slcs.evaluation.run_evaluation import (
    evaluate_training_run,
)
from src.tasks.slcs.training.lightning_module import SLCSLightningModule
from src.utils.schema.court import COURT_COORD_SCALE_XYZ
from tests.support.tasks.slcs.dataset import (
    SLCSFixtureDatasetConfig,
    build_slcs_dataset_fixture,
)
from tests.support.tasks.slcs.evaluation import (
    checkpoints as _checkpoints,
)
from tests.support.tasks.slcs.evaluation import (
    evaluation_fixture_config as _config,
)

MODULES = (
    "evaluate_run",
)


@pytest.mark.parametrize("name", MODULES)
def test_cpu_module_help(name: str) -> None:
    result = subprocess.run(
        [sys.executable, "-m", f"src.tasks.slcs.scripts.{name}", "--help"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "--output" in result.stdout


@pytest.mark.parametrize("symlink_roots", [False, True])
@pytest.mark.parametrize("gap_no_rgb", [False, True])
def test_paired_cpu_run_exports_mixed_fps_and_defaults_to_val(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    symlink_roots: bool,
    gap_no_rgb: bool,
) -> None:
    if symlink_roots:
        project = tmp_path / "project"
        project.mkdir()
        for name in ("data", "ckpt", ".cache", "third_party"):
            target = tmp_path / name
            target.mkdir()
            (project / name).symlink_to(target, target_is_directory=True)
        monkeypatch.setattr(
            "src.tasks.slcs.evaluation.run_evaluation.PROJECT_ROOT", project
        )
        unrelated_cwd = tmp_path / "unrelated-cwd"
        unrelated_cwd.mkdir()
        monkeypatch.chdir(unrelated_cwd)
    dataset = tmp_path / "data/scene"
    for video, fps in (("match_001", 25.0), ("match_002", 50.0)):
        build_slcs_dataset_fixture(
            dataset, SLCSFixtureDatasetConfig(videos=(video,), num_frames=8, fps=fps)
        )
    assignments = {"match_001": "val", "match_002": "val"}
    if symlink_roots:
        build_slcs_dataset_fixture(
            dataset, SLCSFixtureDatasetConfig(videos=("match_003",), num_frames=8)
        )
        assignments["match_003"] = "train"
    save_split_file(
        dataset / "splits.json",
        assignments,
        seed=0,
        val_ratio=1.0,
        test_ratio=0.0,
    )
    cfg = _config(tmp_path)
    output_root = tmp_path / "outputs"
    run = output_root / "slcs/train/example/run-001"
    best = _checkpoints(run)
    OmegaConf.save(cfg, run / "config.yaml", resolve=True)
    module = SLCSLightningModule(cfg)
    checkpoint = {
        "epoch": 2,
        "state_dict": module.state_dict(),
        "hyper_parameters": dict(module.hparams),
        "pytorch-lightning_version": pl.__version__,
    }
    module.on_save_checkpoint(checkpoint)
    torch.save(checkpoint, best)
    out = evaluate_training_run(
        training_run=run.relative_to(output_root),
        output_root=output_root,
        output="slcs/evaluate/example/run-001",
        domain_prefixes=[("match_001", "meiji")],
        default_domain="broadcast",
        batch_size=2,
        ball_train_mean=symlink_roots,
        gap_no_rgb=gap_no_rgb,
        last_checkpoint="logs/version_0/checkpoints/last.ckpt" if gap_no_rgb else None,
    )
    receipt = json.loads((out / "selection.json").read_text())
    assert receipt["selected"]["path"] == str(best)
    assert receipt.get("requested_last_checkpoint") == ("logs/version_0/checkpoints/last.ckpt" if gap_no_rgb else None)
    assert not (out / "test").exists()
    assert (out / "ball_train_mean_fit.json").exists() == symlink_roots
    if symlink_roots:
        fit = json.loads((out / "ball_train_mean_fit.json").read_text())
        assert fit["train_video_ids"] == ["match_003"]
    comparison = json.loads((out / "val/comparison/comparison.json").read_text())
    assert comparison["domain_mapping"] == {
        "match_001": "meiji",
        "match_002": "broadcast",
    }
    conditions: tuple[str, ...] = ("full", "no_rgb", "rgb_only", "detector_gap")
    assert {row["condition"] for row in comparison["rows"]} == set(conditions)
    assert (out / "val/gap_rgb_comparison").exists() == gap_no_rgb
    assert (out / "val/detector_gap_no_rgb").exists() == gap_no_rgb
    if gap_no_rgb:
        conditions += ("detector_gap_no_rgb",)
        gap = json.loads((out / "val/gap_rgb_comparison/comparison.json").read_text())
        assert {row["condition"] for row in gap["rows"]} == {"detector_gap", "detector_gap_no_rgb"}
        assert (out / "val/gap_rgb_comparison/comparison.csv").is_file()
    for mode in conditions:
        folder = out / "val" / mode
        metrics = json.loads((folder / "metrics.json").read_text())
        assert metrics["num_windows"] == 4  # two videos x two cameras
        assert metrics["context"]["input_mode"] == mode
        saved_config = OmegaConf.load(folder / "evaluation_config.yaml")
        assert saved_config.evaluate.input_mode == mode
        assert (folder / "ball_train_mean_comparison.json").exists() == symlink_roots
        if symlink_roots:
            baseline = json.loads(
                (folder / "ball_train_mean_comparison.json").read_text()
            )
            assert not baseline["in_sample"]
            assert baseline["rows"][0]["model_error_m"] == pytest.approx(
                metrics["ball_position_error_m"]
            )
            assert {row["group_type"] for row in baseline["rows"]} == {
                "all",
                "domain",
                "video",
            }
        assert metrics["context"]["selection"]["selected"]["epoch_zero_based"] == 2
        assert (
            metrics["context"]["evaluation_config"]["data"]["quality"][
                "min_window_label_ratio"
            ]
            == 0.37
        )
        motion = json.loads((folder / "motion.json").read_text())
        assert {item["fps"] for item in motion["fps_by_clip"]} == {25, 50}
        with np.load(folder / "eval_arrays.npz") as arrays:
            pred = arrays["pred_ball_position"] * np.asarray(COURT_COORD_SCALE_XYZ)
            for row in motion["rows"]:
                if row["group_type"] != "video":
                    continue
                fps = 25 if row["video_id"] == "match_001" else 50
                # One window per camera; the video row pools all of them.
                speeds = [
                    np.linalg.norm(np.diff(pred[index], axis=0)[keep] * fps, axis=-1)
                    for index in np.flatnonzero(arrays["video_ids"] == row["video_id"])
                    for keep in [arrays["ball_mask"][index, 1:] & arrays["ball_mask"][index, :-1]]
                ]
                expected = np.concatenate(speeds).mean()
                assert row["entities"]["ball"]["velocity"]["pred_norm"][
                    "mean"
                ] == pytest.approx(expected)
