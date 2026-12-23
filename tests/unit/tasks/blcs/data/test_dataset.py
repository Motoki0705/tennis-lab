"""Which scenes the BLCS dataset samples, and at what length."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from omegaconf import DictConfig

from src.tasks.blcs.data.dataset import BallTrajectoryDataset
from src.tasks.blcs.generate_dataset.io.dataset_io import BLCSDatasetWriter
from src.utils.schema.court_normalization import normalize_court_position
from tests.support.model_contracts.inputs import compose_tiny
from tests.support.physics.ball_record import simulated_record
from tests.support.tasks.blcs.scenes import write_scene

pytestmark = pytest.mark.unit

_FRAMES = {"short": 3, "long": 8}


@pytest.fixture
def dataset_config(tmp_path: Path) -> DictConfig:
    """Scenes of 3 and 8 frames, sampled with windows of 5 to 6 frames."""
    root = tmp_path / "sceneset"
    writer = BLCSDatasetWriter(root)
    for name, frames in _FRAMES.items():
        write_scene(writer, name, frames)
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
