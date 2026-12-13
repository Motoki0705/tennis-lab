"""External datasets in training: explicit pseudo-label decision, masked unknowns, both entries."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.tasks.ball_detection.data.datamodule import BallDataModule
from src.tasks.ball_detection.data.datasets.observations import scored
from src.tasks.ball_detection.data.datasets.reader import (
    BallDataset,
    BallSample,
    open_dataset,
)
from src.tasks.ball_detection.data.selection import (
    DatasetSpec,
    Selection,
    TrainingInputs,
)
from src.tasks.ball_detection.data.teacher import teacher
from src.tasks.ball_detection.data.windows.all_frames import AllFrameWindowConfig
from src.tasks.ball_detection.data.windows.plan import build_records
from tests.support.tasks.ball_detection.external_sources import build_external
from tests.support.tasks.ball_detection.training_data import training_config

EXTERNAL = ("tta", "tthq", "ball_yolo", "latte_mv")


def _spec(name: str) -> dict[str, str]:
    spec = {"name": name, "root": f"ball_detection/{name}"}
    return {**spec, "pseudo_labels": "positive"} if name == "latte_mv" else spec


def _dataset(root: Path, name: str) -> BallDataset:
    """Generate each tiny external dataset once per test directory."""
    path = root / "ball_detection" / name
    return open_dataset(path) if path.exists() else build_external(root, name)


def _sample(root: Path, name: str, clip_id: str, frame: int) -> BallSample:
    return _dataset(root, name).read_clip(clip_id)[frame]


def test_pseudo_labels_need_an_explicit_decision_for_latte_mv_only(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="pseudo_labels"):
        DatasetSpec(name="latte_mv", root="ball_detection/latte_mv")
    with pytest.raises(ValidationError, match="pseudo_labels"):
        DatasetSpec(name="tta", root="ball_detection/tta", pseudo_labels="masked")
    sample = _sample(tmp_path, "latte_mv", "latte_mv/match1/match1_3/000000-000003", 1)
    kwargs = dict(entry="convnext", policy="observed_only", endpoints=False)
    with pytest.raises(ValueError, match="explicit"):
        teacher(sample, **kwargs, pseudo_labels=None)  # type: ignore[arg-type]
    assert teacher(sample, **kwargs, pseudo_labels="masked").heatmap == "masked"  # type: ignore[arg-type]
    positive = teacher(sample, **kwargs, pseudo_labels="positive")  # type: ignore[arg-type]
    assert positive.heatmap == "positive" and positive.observed_xy == (11.0, 21.0)
    # The decision applies in every split: validation and test frames follow it too.
    held_out = replace(sample, split="test")
    assert teacher(held_out, **kwargs, pseudo_labels="masked").heatmap == "masked"  # type: ignore[arg-type]
    tta = _sample(tmp_path, "tta", "tta/train_a/000000-000007", 1)
    with pytest.raises(ValueError, match="LATTE-MV"):
        teacher(tta, **kwargs, pseudo_labels="positive")  # type: ignore[arg-type]


@pytest.mark.parametrize("entry", ["convnext", "temporal"])
def test_unknown_or_unidentified_balls_are_masked_never_negative(
    tmp_path: Path, entry: str
) -> None:
    def label(sample: BallSample, policy: str = "observed_only") -> str:
        pseudo = "positive" if sample.dataset == "latte_mv" else None
        heatmap: str = teacher(
            sample, entry=entry, policy=policy, endpoints=False, pseudo_labels=pseudo  # type: ignore[arg-type]
        ).heatmap
        return heatmap

    for name in EXTERNAL:
        dataset = _dataset(tmp_path, name)
        empty = [s for c in dataset.clips for s in dataset.read_clip(c.clip_id) if not s.balls]
        assert empty and {label(s) for s in empty} == {"masked"}
    tta = _dataset(tmp_path, "tta").read_clip("tta/train_a/000000-000007")
    # V1, V2 (occluded but observed), V3 (estimate), V0 (unresolved).
    assert [label(tta[i]) for i in (1, 2, 3, 4)] == ["positive", "positive", "masked", "masked"]
    assert label(tta[3], "located") == "positive" and label(tta[4], "located") == "masked"
    yolo = _dataset(tmp_path, "ball_yolo").read_clip(
        "ball_yolo/tennis/rally/part2/000000-000004"
    )
    assert len(yolo[2].balls) == 2 and label(yolo[2], "located") == "masked"
    assert label(yolo[1]) == "positive"
    # Review and statistics share the rule: unidentified boxes are a reference, not scored.
    assert not scored(yolo[2]) and scored(yolo[1])
    tthq = _dataset(tmp_path, "tthq").read_clip("tthq/01/000010-000016")
    assert [label(tthq[i]) for i in (2, 3, 4)] == ["positive", "masked", "masked"]
    # A dataset without an empty-frame rule fails instead of guessing.
    bogus = replace(tta[1], dataset="bogus", balls=())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="empty-frame rule"):
        label(bogus)


def test_convnext_and_temporal_entries_load_all_external_datasets(tmp_path: Path) -> None:
    for name in EXTERNAL:
        build_external(tmp_path, name)
    cfg = training_config(tmp_path, names=EXTERNAL)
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
    assert batch["images"].shape[-2:] == (48, 64)

    selection = Selection.model_validate(
        dict(datasets=[_spec(n) for n in EXTERNAL], teacher="observed_only", source_weights=None)
    )
    records = build_records(
        TrainingInputs(selection, tmp_path.joinpath),
        AllFrameWindowConfig(window_length=2, max_window_length=2, pack_length=2, pack_stride=1),
    )
    # Clips with at least two target frames give intervals; observed positions are code 1.
    by_clip = {record["clip"]["clip_id"]: record for record in records}
    assert {record["clip"]["source"] for record in records} == set(EXTERNAL)
    assert by_clip["tta/train_a/000000-000007"]["codes"].tolist() == [0, 1, 1, 0, 0, 0, 0]
    assert by_clip["tthq/01/000010-000016"]["codes"].tolist() == [0, 0, 1, 0, 0, 0]
    assert by_clip["ball_yolo/tennis/rally/part1/000000-000006"]["codes"].tolist() == [0, 0, 1, 1, 0, 0]
    assert by_clip["latte_mv/match2/match2_5/000000-000004"]["codes"].tolist() == [1, 0, 1, 1]


def test_recorded_selection_names_pseudo_labels_only_where_decided(tmp_path: Path) -> None:
    # Existing runs recorded these exact keys; resuming them must see the same identity.
    assert DatasetSpec(name="web", root="ball_detection/web").model_dump(mode="json") == {
        "name": "web",
        "root": "ball_detection/web",
        "recording_kinds": None,
        "recording_ids": None,
        "clip_ids": None,
        "clip_limit": None,
    }
    _dataset(tmp_path, "latte_mv")
    _dataset(tmp_path, "tta")
    selection = Selection.model_validate(
        dict(datasets=[_spec("latte_mv"), _spec("tta")], teacher="observed_only", source_weights=None)
    )
    inputs = TrainingInputs(selection, tmp_path.joinpath)
    snapshot = inputs.snapshot()
    assert snapshot["selection"]["datasets"][0]["pseudo_labels"] == "positive"
    reopened = TrainingInputs.reopen(snapshot)
    assert {c.pseudo_labels for c in reopened.clips.values()} == {"positive", None}
