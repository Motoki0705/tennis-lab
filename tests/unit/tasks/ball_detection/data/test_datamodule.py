"""Teacher semantics, deterministic mixing, split coverage and resume identity."""

from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch

from src.tasks.ball_detection.configuration import validate_data
from src.tasks.ball_detection.data.datamodule import BallDataModule
from src.tasks.ball_detection.data.datasets.contracts import SPLITS
from src.tasks.ball_detection.data.teacher import teacher
from src.tasks.ball_detection.training.temporal.packs import PackSampler
from tests.support.tasks.ball_detection.training_data import (
    inputs,
    meiji,
    point,
    tracknet,
    training_config,
    web,
    web_frame,
)


def test_supervision_does_not_turn_unknown_or_estimated_balls_into_negatives(
    tmp_path: Path,
) -> None:
    web(
        tmp_path,
        [
            (
                "train",
                "facts",
                [
                    web_frame(0, point()),
                    web_frame(1, notes="  "),
                    web_frame(2, point("out_of_frame")),
                    web_frame(3, notes="uncertain"),
                    web_frame(4, point("occlusion_estimated")),
                    web_frame(5, point("unresolved")),
                    web_frame(6, reviewed=False),
                    web_frame(7, point(), point("unresolved", "b2")),
                    web_frame(8, point(), point(track="b2", xy=(40.0, 10.0))),
                    web_frame(9, point(), point("out_of_frame", "b2")),
                    web_frame(10, target=False),
                    web_frame(11, point(), target=False),
                ],
            )
        ],
    )
    data = inputs(tmp_path, "web")
    samples = list(data.read_clip("chat_annotation/train__facts"))
    temporal = [
        teacher(s, entry="temporal", policy="observed_only", endpoints=False, pseudo_labels=None)
        for s in samples
    ]
    conv = [
        teacher(s, entry="convnext", policy="observed_only", endpoints=False, pseudo_labels=None)
        for s in samples
    ]
    assert [t.heatmap for t in temporal] == ["positive", "negative", "negative"] + [
        "masked"
    ] * 9
    assert [t.heatmap for t in conv] == [
        "positive",
        "negative",
        "negative",
        "negative",
    ] + ["masked"] * 4 + ["positive", "positive", "negative", "positive"]
    assert conv[8].points == ((10.0, 20.0), (40.0, 10.0)) and not conv[8].position_valid
    assert conv[9].points == ((10.0, 20.0),) and conv[9].observed_xy is None
    assert [(t.position_weight, t.heatmap_weight) for t in temporal[:4]] == [
        (1, 1),
        (0, 1),
        (0, 1),
        (0, 0),
    ]
    cfg = training_config(tmp_path, names=("web",))
    module = BallDataModule(cfg)
    train = module.create_dataset("train", augmentation=None)
    assert [w.start for w in train.windows] == [0, 1, 2, 3, 7, 8, 9, 10]
    assert train.stats["chat_annotation"]["windows_without_supervision"] == 3
    cfg.data.teacher = "located"
    updated = BallDataModule(cfg).create_dataset("train", augmentation=None)
    assert updated.read_window(3).frames[1].points == ((10.0, 20.0),)
    assert updated.read_window(3).frames[1].observed_xy is None
    assert not updated.read_window(4).frames[1].supervised


def test_mixed_loader_split_isolation_and_masked_targets(tmp_path: Path) -> None:
    tracknet(tmp_path, SPLITS, ["observed", "occlusion_estimated", "", "observed"])
    meiji(tmp_path, SPLITS, 4)
    cfg = training_config(tmp_path, names=("tracknet", "meiji"))
    module = BallDataModule(cfg)
    module.setup()
    for split, ds in zip(
        SPLITS,
        (module.train_dataset, module.val_dataset, module.test_dataset),
        strict=True,
    ):
        assert ds is not None
        assert {ds.inputs.clips[w.clip_id].split for w in ds.windows} == {split}
    batches = list(module.train_dataloader())
    assert len(batches[-1]["source"]) == 1
    assert Counter(name for batch in batches for name in batch["source"]) == {
        "tracknet": 4,
        "meiji": 5,
    }
    assert module.val_dataset is not None
    sample = module.val_dataset[0]
    assert sample["supervised"].tolist() == [True, False]
    assert sample["visibility"].sum(dim=1).tolist() == [1, 0]
    assert sample["heatmaps"][0].max() > 0.5 and not sample["heatmaps"][1].any()
    torch.testing.assert_close(sample["coords"][0, 0], torch.tensor([10.0, 20.0]))
    assert sample["images"].shape == (2, 3, 48, 64)
    assert module.val_dataset[1]["supervised"].tolist() == [True, True]
    assert not module.val_dataset[1]["heatmaps"][0].any()
    with pytest.raises(TypeError, match="integer"):
        module.val_dataset[0, 1]  # type: ignore[index]
    cfg.data.train_sampling.source_weights = {"tracknet": 8, "meiji": 1}
    cfg.data.num_workers = 2
    weighted = BallDataModule(cfg)
    weighted.setup()
    assert weighted.train_dataset is not None and weighted.test_dataset is not None and module.test_dataset is not None
    assert Counter(
        weighted.train_dataset.source_of(i) for i in weighted.train_sampler()
    ) == {"tracknet": 8, "meiji": 1}
    for a, b in zip(weighted.val_dataloader(), module.val_dataloader(), strict=True):
        torch.testing.assert_close(a["images"], b["images"])
        assert a["window_id"] == b["window_id"]
    assert weighted.test_dataset.windows == module.test_dataset.windows


def test_absent_source_and_empty_split_fail_explicitly(tmp_path: Path) -> None:
    tracknet(tmp_path, ["train"], ["", ""])
    cfg = training_config(tmp_path, names=("tracknet", "web"))
    with pytest.raises(ValueError, match="missing"):
        BallDataModule(cfg)
    cfg.data.datasets = [cfg.data.datasets[0]]
    with pytest.raises(RuntimeError, match="No supervised val windows"):
        BallDataModule(cfg).setup("validate")


def test_validation_covers_tail_and_unknown_windows_without_padding(
    tmp_path: Path,
) -> None:
    tracknet(tmp_path, ["train", "val", "test"], ["occlusion_estimated"] * 9)
    cfg = training_config(tmp_path, frames=4)
    cfg.data.eval_stride = 3
    module = BallDataModule(cfg)
    ds = module.create_dataset("val", augmentation=None)
    assert [w.start for w in ds.windows] == [0, 3, 5]
    assert ds.stats["tracknet"]["windows_without_supervision"] == 3
    for split in ("test", "train"):
        with pytest.raises(RuntimeError, match="No supervised"):
            module.create_dataset(split, augmentation=None)
    cfg.data.eval_stride = 5
    with pytest.raises(ValueError, match="gaps"):
        BallDataModule(cfg).setup("validate")
    cfg.model.num_frames = 10
    with pytest.raises(ValueError, match="shorter"):
        BallDataModule(cfg).setup("validate")


def test_candidate_reference_uses_raw_single_observed_and_source_scale(
    tmp_path: Path,
) -> None:
    meiji(tmp_path, ["val"], 4, scale=2)
    cfg = training_config(tmp_path, frames=4, names=("meiji",))
    cfg.data.datasets = [
        dict(
            name="meiji",
            root="ball_detection/meiji",
            recording_kinds=["3cam"],
            recording_ids=["video_000"],
        )
    ]
    ds = BallDataModule(cfg).create_dataset("val", augmentation=None)
    ref = ds[0]["candidate_reference"]
    assert (
        ref["observed"].all()
        and ref["source_scale"].item() == ref["source_scale_y"].item() == 0.5
    )
    assert ref["camera"] == "cam0" and ref["frame_id"].tolist() == [0, 1, 2, 3]
    torch.testing.assert_close(ref["xy"][0], torch.tensor([10.0, 20.0]))
    cfg.data.datasets[0].recording_kinds = ["4cam"]
    with pytest.raises(ValueError, match="insufficient"):
        BallDataModule(cfg)


def test_offscreen_observations_and_estimates_never_become_negatives(
    tmp_path: Path,
) -> None:
    meiji(tmp_path, ["train"], 1)
    sample = inputs(tmp_path, "meiji").read_clip("meiji/video_002/clip_000/cam0")[0]
    for xy in ((63.01, 20.0), (-0.1, 5.0), (2.0, 47.1)):
        outside = replace(sample, balls=(point(xy=xy),))
        assert (
            teacher(
                outside,
                entry="temporal",
                policy="observed_only",
                endpoints=True,
                pseudo_labels=None,
            ).heatmap
            == "masked"
        )
        assert (
            teacher(
                outside,
                entry="convnext",
                policy="located",
                endpoints=True,
                pseudo_labels=None,
            ).observed_xy
            is None
        )
    point4 = sample.balls[0].model_copy(
        update={"kind": "estimated", "reported_visibility": "out_of_frame"}
    )
    assert (
        teacher(
            replace(sample, balls=(point4,)),
            entry="convnext",
            policy="located",
            endpoints=True,
            pseudo_labels=None,
        ).heatmap
        == "masked"
    )


@pytest.mark.parametrize(
    "change",
    [
        {"teacher": "unknown"},
        {"teacher": {"absent": ["unresolved"]}},
        {"datasets": []},
        {"datasets": [{"name": "web", "root": "../escape"}]},
        {"datasets": [{"name": "tracknet", "root": "x", "recording_kinds": ["3cam"]}]},
        {"datasets": [{"name": "meiji", "root": "x", "recording_kinds": ["5cam"]}]},
        {"datasets": [{"name": "web", "root": "x", "clip_limit": 0}]},
        {
            "train_sampling": {
                "windows_per_epoch": 1,
                "seed": 0,
                "source_weights": {"web": 1},
            }
        },
    ],
)
def test_invalid_label_policy_fails_at_configuration_boundary(
    tmp_path: Path, change: dict
) -> None:
    cfg = training_config(tmp_path)
    for key, value in change.items():
        cfg.data[key] = value
    with pytest.raises(ValueError):
        validate_data(cfg)


def test_resume_rejects_changed_dataset_digest_for_identical_clip_ids(
    tmp_path: Path,
) -> None:
    for root, x in ((tmp_path / "one", 10), (tmp_path / "two", 30)):
        tracknet(root, ["train"], ["observed", ""], xy=(x, 20))
    cfg = training_config(tmp_path / "one")
    first = BallDataModule(cfg)
    state = first.state_dict()
    BallDataModule(cfg).load_state_dict(state)
    cfg.paths.data_root = str(tmp_path / "two")
    changed = BallDataModule(cfg)
    assert (
        changed.inputs.identity["clip_splits_sha256"]
        == first.inputs.identity["clip_splits_sha256"]
    )
    with pytest.raises(ValueError, match="digest"):
        changed.load_state_dict(state)


def test_pack_weights_keep_resume_counter_and_unweighted_draws() -> None:
    options: dict[str, Any] = dict(
        seed=42, sources=["meiji", "web", "web"], weights={"meiji": 9.0, "web": 1.0}
    )
    draws = list(PackSampler(3, position=0, count=100, **options))
    assert 80 <= draws.count(0) < 100 and set(draws) == {0, 1, 2}
    assert list(PackSampler(3, position=60, count=40, **options)) == draws[60:]
    assert list(PackSampler(3, seed=42, position=0, count=100)).count(0) < 50


def test_temporal_policy_changes_pack_eligibility_without_changing_validation(tmp_path: Path) -> None:
    from src.tasks.ball_detection.data.selection import Selection, TrainingInputs
    from src.tasks.ball_detection.data.windows.all_frames import AllFrameWindowConfig
    from src.tasks.ball_detection.data.windows.plan import build_records

    tracknet(tmp_path, ["train", "val"], ["occlusion_estimated", ""]*64)
    data = inputs(tmp_path, "tracknet")
    standard = build_records(data, AllFrameWindowConfig(32))
    assert standard[0]["packs"] == []
    selection = Selection(datasets=data.selection.datasets, teacher="located", source_weights=None)
    custom = build_records(TrainingInputs(selection, tmp_path.joinpath), AllFrameWindowConfig(32))
    assert custom[0]["packs"] == [{"start":0,"interval_index":0}]
    assert custom[0]["codes"].tolist() == [4,2]*64
    assert custom[1]["codes"].tolist() == standard[1]["codes"].tolist() == [0,2]*64


def test_interpolation_policy_does_not_adopt_occlusion_estimates(tmp_path: Path) -> None:
    web(tmp_path, [("train", "support", [
        web_frame(0, point()), web_frame(1, point("interpolated", support=(0, 2))),
        web_frame(2, point()), web_frame(3, point("occlusion_estimated")),
    ])])
    cfg = training_config(tmp_path, frames=4, names=("web",))
    cfg.data.teacher = "observed_and_interpolated"
    sample = BallDataModule(cfg).create_dataset("train", augmentation=None)[0]
    assert sample["supervised"].tolist() == [True, True, True, False]
    assert sample["candidate_reference"]["observed"].tolist() == [True, False, True, False]
