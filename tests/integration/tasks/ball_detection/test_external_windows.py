"""External datasets through both training entries: real windows, packs and edge positions,
stored at native size and downscaled."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from src.tasks.ball_detection.data.datamodule import BallDataModule
from src.tasks.ball_detection.data.datasets.reader import open_dataset
from src.tasks.ball_detection.data.selection import Selection, TrainingInputs
from src.tasks.ball_detection.data.windows.all_frames import AllFrameWindowConfig
from src.tasks.ball_detection.data.windows.dataset import (
    FrozenBallPackDataset,
    FrozenBallWindowDataset,
)
from src.tasks.ball_detection.data.windows.plan import prepare_windows
from src.tasks.ball_detection.training.temporal.packs import PackSampler
from src.utils.configuration.errors import SemanticConfigurationError
from tests.support.tasks.ball_detection.external_sources import (
    EDGES,
    SIZE,
    build_external,
)
from tests.support.tasks.ball_detection.training_data import training_config

EXTERNAL = ("tta", "tthq", "ball_yolo", "latte_mv")
EDGE_CLIP = "ball_yolo/tennis/rally/part1/000000-000006"
# 48x36 stored at 40x30. With a width-ratio mapping the last pixel centre would land
# past the last stored one: u = 1.0000001 in float32 (as 3071 of 3072 stored at 1280),
# and 47 * 32 / 48 / 31 > 1 for a 32-pixel-wide model input (a zero heatmap).
SCALED_NATIVE, SCALED_HEIGHT = (48, 36), 30
SCALED_STORED = (40, 30)
WINDOWS = AllFrameWindowConfig(2, max_window_length=2, pack_length=2, pack_stride=1)


def _spec(name: str, pseudo_labels: str = "positive") -> dict[str, str]:
    spec = {"name": name, "root": f"ball_detection/{name}"}
    return {**spec, "pseudo_labels": pseudo_labels} if name == "latte_mv" else spec


@pytest.fixture(scope="module")
def external_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root: Path = tmp_path_factory.mktemp("external")
    for name in EXTERNAL:
        build_external(root, name)
    return root


def _prepare(root: Path, output: Path) -> Path:
    selection = Selection.model_validate(
        dict(
            datasets=[_spec(name) for name in EXTERNAL],
            teacher="observed_only",
            source_weights={name: 1.0 for name in EXTERNAL},
        )
    )
    prepare_windows(TrainingInputs(selection, root.joinpath), output, configs=[WINDOWS])
    return output


@pytest.fixture(scope="module")
def prepared(external_root: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _prepare(external_root, tmp_path_factory.mktemp("windows") / "prepared")


@pytest.fixture(scope="module")
def scaled_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root: Path = tmp_path_factory.mktemp("scaled")
    for name in EXTERNAL:
        build_external(root, name, size=SCALED_NATIVE, max_height=SCALED_HEIGHT)
    return root


def test_downscaled_edge_positions_are_the_last_stored_pixel_centre(scaled_root: Path) -> None:
    for name, (clip_id, frame) in EDGES.items():
        clip = open_dataset(scaled_root / "ball_detection" / name).read_clip(clip_id)
        assert (clip.metadata.native_size, clip.metadata.image_size) == (SCALED_NATIVE, SCALED_STORED)
        (ball,) = clip[frame].balls
        assert ball.xy_native is not None and ball.xy_image is not None
        assert ball.xy_native[0] == SCALED_NATIVE[0] - 1, name
        assert ball.xy_image[0] == SCALED_STORED[0] - 1, name


def test_downscaled_edge_positions_read_in_long_windows_at_u_one(
    scaled_root: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    prepared = _prepare(scaled_root, tmp_path_factory.mktemp("scaled_windows") / "prepared")
    packs = FrozenBallPackDataset(prepared / "train_T2.json", split="train")
    found = set()
    for i in range(len(packs)):
        for sample in packs[i]:
            for name, (clip_id, frame) in EDGES.items():
                indices = sample["frame_indices"].tolist()
                if sample["clip_id"] == clip_id and frame in indices:
                    assert bool(sample["position_valid"][indices.index(frame)]), name
                    assert float(sample["uv"][indices.index(frame), 0]) == 1.0, name
                    found.add(name)
    assert found == set(EXTERNAL)


def test_downscaled_edge_positives_peak_inside_a_smaller_convnext_input(scaled_root: Path) -> None:
    cfg = training_config(scaled_root, names=EXTERNAL)
    cfg.data.datasets = [_spec(name) for name in EXTERNAL]
    cfg.data.train_sampling.source_weights = {name: 1 for name in EXTERNAL}
    cfg.data.image_size = [24, 32]
    cfg.data.heatmap_size = [12, 16]
    module = BallDataModule(cfg)
    module.setup()
    dataset = module.train_dataset
    assert dataset is not None
    found = set()
    for index, window in enumerate(dataset.windows):  # type: ignore[attr-defined]
        for name, (clip_id, frame) in EDGES.items():
            if window.clip_id == clip_id and window.start <= frame < window.start + 2:
                t = frame - window.start
                sample = dataset[index]
                assert bool(sample["supervised"][t]), name
                heatmap = sample["heatmaps"][t].numpy()
                # A Gaussian peaked on the last column (its row lies between two heatmap
                # rows), not the all-zero target of a centre normalised past 1.
                assert heatmap.max() > 0, name
                assert np.unravel_index(heatmap.argmax(), heatmap.shape)[1] == heatmap.shape[1] - 1, name
                found.add(name)
    assert found == set(EXTERNAL)


def test_weighted_packs_of_every_external_dataset_load_including_edge_positions(
    prepared: Path,
) -> None:
    packs = FrozenBallPackDataset(prepared / "train_T2.json", split="train")
    windows = packs.window_dataset
    assert set(windows.pack_sources) == set(EXTERNAL)
    sampler = PackSampler(
        len(packs),
        sources=windows.pack_sources,
        weights=windows.inputs.selection.source_weights,
        seed=0,
        position=0,
        count=4 * len(packs),
    )
    assert {windows.pack_sources[i] for i in sampler} == set(EXTERNAL)
    # Every window of every pack reads, which checks each position against the endpoint grid.
    samples = [sample for i in range(len(packs)) for sample in packs[i]]
    edge = [s for s in samples if s["clip_id"] == EDGE_CLIP and 3 in s["frame_indices"].tolist()]
    assert edge
    for sample in edge:
        frame = sample["frame_indices"].tolist().index(3)
        assert bool(sample["position_valid"][frame])
        # A one-pixel box touching the right edge sits on the last pixel centre: u is 1.
        assert float(sample["uv"][frame, 0]) == 1.0
        assert float(sample["uv"][frame, 1]) == pytest.approx(12 / (SIZE[1] - 1))


def test_evaluation_windows_score_the_edge_position_once(prepared: Path) -> None:
    # The tiny val/test splits hold no two-frame interval; evaluation windows read the same way.
    windows = FrozenBallWindowDataset(prepared / "evaluation_T2.json", split="train")
    rows = [windows[i] for i in range(len(windows))]
    assert {row["source"] for row in rows} == set(EXTERNAL)
    owned = [
        float(row["uv"][list(row["frame_indices"]).index(3), 0])
        for row in rows
        if row["clip_id"] == EDGE_CLIP and bool(row["score_mask"][row["frame_indices"] == 3].any())
    ]
    assert owned == [1.0]


def test_convnext_entry_mixes_every_external_dataset(external_root: Path) -> None:
    cfg = training_config(external_root, names=EXTERNAL)
    cfg.data.datasets = [_spec(name) for name in EXTERNAL]
    cfg.data.train_sampling.source_weights = {name: 1 for name in EXTERNAL}
    cfg.data.train_sampling.windows_per_epoch = 64
    module = BallDataModule(cfg)
    module.setup()
    assert module.train_dataset is not None and module.val_dataset is not None
    drawn = Counter(name for batch in module.train_dataloader() for name in batch["source"])
    assert set(drawn) == set(EXTERNAL)
    assert {module.val_dataset.source_of(i) for i in range(len(module.val_dataset))} == {"tta"}
    batch = next(iter(module.val_dataloader()))
    assert batch["images"].shape[-2:] == (SIZE[1], SIZE[0])


@pytest.mark.parametrize("pseudo_labels", ["masked", None])
def test_latte_mv_without_positive_fails_configuration_for_both_entries(
    external_root: Path, pseudo_labels: str | None
) -> None:
    """Masking LATTE-MV would leave it nothing to train or evaluate: refused before any sampler."""
    reason = "leave latte_mv out" if pseudo_labels else "latte_mv needs pseudo_labels: positive"
    spec = {**_spec("latte_mv"), "pseudo_labels": pseudo_labels}
    cfg = training_config(external_root, names=EXTERNAL)
    cfg.data.datasets = [_spec("tta"), spec]
    cfg.data.train_sampling.source_weights = {"tta": 1, "latte_mv": 1}
    with pytest.raises(SemanticConfigurationError, match=reason):
        BallDataModule(cfg).setup()
    with pytest.raises(ValidationError, match=reason):
        Selection.model_validate(
            dict(datasets=[_spec("tta"), spec], teacher="observed_only", source_weights=None)
        )
