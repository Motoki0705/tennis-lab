"""Which scenes the BLCS dataset samples, and at what length."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from omegaconf import DictConfig

from src.tasks.blcs.data.dataset import BallTrajectoryDataset
from src.tasks.blcs.generate_dataset.io.dataset_io import BLCSDatasetWriter
from src.tasks.blcs.generate_dataset.scene_generator import BLCSSceneData, CameraData
from src.utils.schema.court_normalization import (
    normalize_court_position,
    normalize_court_velocity,
)
from tests.support.model_contracts.inputs import camera_observations, compose_tiny
from tests.support.physics.ball_record import simulated_record

pytestmark = pytest.mark.unit

_FRAMES = {"short": 3, "long": 8}


def _write_scene(writer: BLCSDatasetWriter, name: str, frames: int) -> None:
    position, record = simulated_record(frames)
    observation = camera_observations(frames, index=0, joints=1)
    world = torch.from_numpy(position)
    velocity = torch.from_numpy(record.velocity)
    writer.save_scene(
        BLCSSceneData(
            scene_id=name,
            initial_from_cell=0,
            initial_from_side="near",
            rally_length=1,
            end_reason="finished",
            winner_side=None,
            shots=[],
            ball_pos_world=world,
            ball_pos_norm=normalize_court_position(world),
            ball_vel_world=velocity,
            ball_vel_norm=normalize_court_velocity(velocity),
            cameras=[
                CameraData(
                    camera_params=observation["camera_params"],
                    ball_uv=observation["uv"][:, 0],
                    ball_vis=observation["vis"][:, 0],
                    ball_visibility_ratio=1.0 - 1.0 / frames,
                    court_kp_uv=observation["court_kp_uv"],
                    court_kp_vis=observation["court_kp_vis"],
                    court_visibility_count=19.0,
                )
            ],
            num_cameras_sampled=1,
            physics_record=record,
            fps_out=30,
            sim_fps=120,
            physics_config_dict={},
            court_config_dict={},
            num_balls=1,
        )
    )


@pytest.fixture
def dataset_config(tmp_path: Path) -> DictConfig:
    """Scenes of 3 and 8 frames, sampled with windows of 5 to 6 frames."""
    root = tmp_path / "sceneset"
    writer = BLCSDatasetWriter(root)
    for name, frames in _FRAMES.items():
        _write_scene(writer, name, frames)
    writer.save_meta_json()
    (root / "scenes.txt").write_text("\n".join(_FRAMES) + "\n", encoding="utf-8")
    return compose_tiny(
        "blcs",
        tmp_path,
        False,
        ["data.seq_len_range=[5,6]", "data.num_views_range=[1,1]"],
    )


def _dataset(config: DictConfig, *, augment: bool) -> BallTrajectoryDataset:
    return BallTrajectoryDataset(
        scene_dir=Path(config.paths.data_root) / "sceneset",
        split_file="scenes.txt",
        config=config,
        augment=augment,
    )


def test_evaluation_scores_every_scene_and_keeps_short_ones_whole(
    dataset_config: DictConfig,
) -> None:
    dataset = _dataset(dataset_config, augment=False)

    samples = {
        sample["scene_id"]: sample
        for sample in map(dataset.__getitem__, range(len(dataset)))
    }

    assert {name: len(sample["position_3d"]) for name, sample in samples.items()} == {
        "short": 3,
        "long": 6,
    }
    position, _ = simulated_record(_FRAMES["short"])
    torch.testing.assert_close(
        samples["short"]["position_3d"],
        normalize_court_position(torch.from_numpy(position)).float(),
    )


def test_training_leaves_out_scenes_shorter_than_its_window(
    dataset_config: DictConfig,
) -> None:
    dataset = _dataset(dataset_config, augment=True)

    assert [path.name for path in dataset.scenes] == ["long"]
    assert [header.path.name for header in dataset.excluded_scene_headers] == ["short"]
