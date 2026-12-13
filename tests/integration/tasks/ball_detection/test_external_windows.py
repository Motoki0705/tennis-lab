"""External datasets through both training entries: real windows, packs and edge positions."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.tasks.ball_detection.data.datamodule import BallDataModule
from src.tasks.ball_detection.data.selection import Selection, TrainingInputs
from src.tasks.ball_detection.data.windows.all_frames import AllFrameWindowConfig
from src.tasks.ball_detection.data.windows.dataset import (
    FrozenBallPackDataset,
    FrozenBallWindowDataset,
)
from src.tasks.ball_detection.data.windows.plan import prepare_windows
from src.tasks.ball_detection.training.temporal.packs import PackSampler
from src.utils.configuration.errors import SemanticConfigurationError
from tests.support.tasks.ball_detection.external_sources import SIZE, build_external
from tests.support.tasks.ball_detection.training_data import training_config

EXTERNAL = ("tta", "tthq", "ball_yolo", "latte_mv")
EDGE_CLIP = "ball_yolo/tennis/rally/part1/000000-000006"


def _spec(name: str, pseudo_labels: str = "positive") -> dict[str, str]:
    spec = {"name": name, "root": f"ball_detection/{name}"}
    return {**spec, "pseudo_labels": pseudo_labels} if name == "latte_mv" else spec


@pytest.fixture(scope="module")
def external_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root: Path = tmp_path_factory.mktemp("external")
    for name in EXTERNAL:
        build_external(root, name)
    return root


@pytest.fixture(scope="module")
def prepared(external_root: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    selection = Selection.model_validate(
        dict(
            datasets=[_spec(name) for name in EXTERNAL],
            teacher="observed_only",
            source_weights={name: 1.0 for name in EXTERNAL},
        )
    )
    output: Path = tmp_path_factory.mktemp("windows") / "prepared"
    prepare_windows(
        TrainingInputs(selection, external_root.joinpath),
        output,
        configs=[AllFrameWindowConfig(2, max_window_length=2, pack_length=2, pack_stride=1)],
    )
    return output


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
