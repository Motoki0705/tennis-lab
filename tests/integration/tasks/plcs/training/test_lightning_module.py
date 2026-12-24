from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import pytorch_lightning as pl
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf, open_dict

from src.tasks.base.model_io import ModelCall
from src.tasks.plcs.configuration import PLCSTrainingConfig
from src.tasks.plcs.model_io import PLCSDecodedPrediction, PLCSPreparedBatch
from src.tasks.plcs.position_target import PositionTargetError
from src.tasks.plcs.training.lightning_module import (
    PLCSLightningModule,
)
from src.tasks.plcs.training.runner import PLCSTrainingRunner
from src.utils.geometry.court_pose import canonical_pose_to_world_pose
from src.utils.schema.court import COURT_COORD_SCALE_XYZ
from tests.integration.tasks.plcs.model_contracts import AXIAL, MONOCULAR_GVHMR
from tests.support.model_contracts.registry import ModelFamily


def test_loss_with_per_angle_weights_can_be_used_for_training(tmp_path: Path) -> None:
    config_dir = Path("src/tasks/plcs/configs").resolve()
    with initialize_config_dir(config_dir=str(config_dir), version_base="1.3"):
        config = compose(
            config_name="train",
            overrides=["loss=canonical_rot_vel", f"paths.project_root={tmp_path}"],
        )

    loss = PLCSLightningModule(config).loss_fn.config

    expected = OmegaConf.load(config_dir / "loss/canonical_rot_vel.yaml")
    for name in ("joint_angle_velocity_angle_weights", "torsion_angle_velocity_angle_weights"):
        assert getattr(loss, name) == tuple(expected[name])


def test_canonical_test_payload_persists_prediction_and_physical_target() -> None:
    position = torch.tensor([[[0.25, -0.10, 0.20], [-0.15, 0.05, 0.30]]])
    rotation = torch.tensor([[[0.0, 1.0], [0.6, 0.8]]])
    canonical_target = torch.randn(1, 2, 17, 3)
    world_pose = canonical_pose_to_world_pose(
        canonical_target,
        position,
        rotation,
    )
    prediction = torch.randn_like(world_pose)
    prepared = PLCSPreparedBatch(
        call=ModelCall(),
        target_position=position,
        target_rotation=rotation,
        target_human_kp_3d=world_pose,
    )
    result = {
        "outputs": PLCSDecodedPrediction(
            position=position,
            rotation=rotation,
            canonical_pose=prediction,
        ),
        "prepared": prepared,
    }
    module = cast("PLCSLightningModule", object())

    payload = PLCSLightningModule.test_prediction_payload(module, {}, result)

    torch.testing.assert_close(payload["pred_canonical_pose"], prediction)
    torch.testing.assert_close(payload["target_canonical_pose"], canonical_target)


@pytest.mark.parametrize(
    "family", [AXIAL, MONOCULAR_GVHMR], ids=["multiview", "monocular"]
)
def test_recorded_metrics_can_be_recomputed_from_the_saved_predictions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    family: ModelFamily,
) -> None:
    """The mixed-precision test run records what its own saved arrays show."""
    monkeypatch.setenv("TENNIS_REPRO_DIR", str(tmp_path / "repro"))
    config = family.compose(tmp_path, False)
    with open_dict(config):
        config.paths.output_root = str(tmp_path / "outputs")
    module, datamodule = family.build(config)
    trainer = pl.Trainer(
        default_root_dir=tmp_path,
        accelerator="cpu",
        devices=1,
        precision="bf16-mixed",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )

    trainer.test(module, datamodule=datamodule, verbose=False)

    folder = tmp_path / "repro" / "predictions"
    with np.load(folder / "pred_test.npz") as saved:
        arrays = dict(saved)
    recorded = json.loads((folder / "metrics.json").read_text()) | json.loads(
        (folder / "diagnostic_metrics.json").read_text()
    )
    real = ~arrays["padding_mask"]
    monocular = family is MONOCULAR_GVHMR
    assert ("frame_observed" in arrays) == monocular
    scored = real & arrays["frame_observed"] if monocular else real
    offset_m = (
        arrays["pred_position"].astype(np.float64) - arrays["target_position"]
    )[scored] * COURT_COORD_SCALE_XYZ
    predicted, target = (
        np.arctan2(values[..., 1], values[..., 0])[scored]
        for values in (
            arrays["pred_rotation"].astype(np.float64),
            arrays["target_rotation"].astype(np.float64),
        )
    )
    turn = np.angle(np.exp(1j * (predicted - target)), deg=True)

    recomputed = {
        "position_error_m": np.linalg.norm(offset_m, axis=-1).mean(),
        "y_error_m": np.abs(offset_m[:, 1]).mean(),
        "angular_error_deg": np.abs(turn).mean(),
    }
    assert {name: recorded[name] for name in recomputed} == pytest.approx(
        recomputed, rel=1e-5
    )
    assert recorded["evaluated_frame_count"] == scored.sum() > 0
    assert recorded["excluded_unobserved_frame_count"] == (real & ~scored).sum()
    if monocular:
        assert arrays["frame_rate_hz"].tolist() == [30.0] * len(real)


def test_checkpoint_without_a_position_target_is_readable_but_not_resumable(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    config = AXIAL.compose(tmp_path, False)
    module, _ = AXIAL.build(config)
    trainer = pl.Trainer(
        default_root_dir=tmp_path,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.strategy.connect(module)
    path = tmp_path / "saved.ckpt"
    trainer.save_checkpoint(path)

    def load() -> None:
        PLCSLightningModule.load_from_checkpoint(
            path, map_location="cpu", weights_only=False
        )

    def resume() -> str | None:
        runtime = PLCSTrainingConfig.from_config(config).shared
        runtime = replace(runtime, run=replace(runtime.run, resume=path))
        return PLCSTrainingRunner().resolve_resume(runtime, tmp_path)

    load()
    assert "position_target" not in caplog.text
    assert resume() == str(path)

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    assert checkpoint.pop("position_target") == "smpl_pelvis_joint"
    torch.save(checkpoint, path)
    load()
    assert "PLCS checkpoint does not record 'position_target'" in caplog.text
    with pytest.raises(PositionTargetError, match="run.resume"):
        resume()
