"""The augmentation preview shows each split as training or evaluation reads it."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol, cast

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

import src.tasks.blcs.scripts.preview_augmentation as preview_script
from src.tasks.blcs.data.dataset import BallTrajectoryDataset
from src.tasks.blcs.generate_dataset.io.dataset_io import BLCSDatasetWriter
from src.utils.paths import PROJECT_ROOT
from tests.support.tasks.blcs.scenes import write_scene

pytestmark = pytest.mark.integration


class _WrappedEntrypoint(Protocol):
    __wrapped__: Callable[[DictConfig], int]


def _preview_config(root: Path, split: str) -> DictConfig:
    """Scenes of 3 and 8 frames, a 5 to 6 frame window, and every ball dropped."""
    with initialize_config_dir(
        config_dir=str(PROJECT_ROOT / "src/tasks/blcs/configs"), version_base="1.3"
    ):
        return compose(
            "preview_augmentation",
            overrides=[
                f"paths.data_root={root}",
                f"paths.output_root={root / 'outputs'}",
                "data.scene_dir=sceneset",
                "data.seq_len_range=[5,6]",
                "data.num_views_range=[1,1]",
                "data.augmentation.visibility_dropout.prob=1.0",
                "data.augmentation.visibility_dropout.drop_prob=1.0",
                "data.augmentation.false_positive.prob=0.0",
                f"preview.split={split}",
                "preview.output_dir=preview",
                "preview.num_augmented=1",
                "preview.figure.dpi=30",
            ],
        )


@pytest.mark.parametrize(
    ("split", "augment", "expected"),
    [("train", True, ["long"]), ("val", False, ["short", "long"])],
)
def test_preview_shows_the_scenes_of_the_matching_stage(
    tmp_path: Path, split: str, augment: bool, expected: list[str]
) -> None:
    root = tmp_path / "sceneset"
    writer = BLCSDatasetWriter(root)
    write_scene(writer, "short", 3)
    write_scene(writer, "long", 8)
    writer.save_meta_json()
    (root / f"{split}.txt").write_text("short\nlong\n", encoding="utf-8")
    config = _preview_config(tmp_path, split)

    assert cast(_WrappedEntrypoint, preview_script.main).__wrapped__(config) == 0

    manifest: list[dict[str, Any]] = json.loads(
        (tmp_path / "outputs/preview/manifest.json").read_text(encoding="utf-8")
    )
    stage = BallTrajectoryDataset(
        scene_dir=root,
        split_file=f"{split}.txt",
        config=config,
        seed=0,
        augment=augment,
    )
    assert [path.name for path in stage.scenes] == expected
    assert [(row["sample_index"], row["scene"]) for row in manifest] == list(
        enumerate(expected)
    )
    for row in manifest:
        assert row["seq_len"] in ({3} if row["scene"] == "short" else {5, 6})
        # Only the rows below the first one are augmented.
        assert row["ball_vis_fraction"]["original"] > 0
        assert row["ball_vis_fraction"]["augmented"] == [0.0]
