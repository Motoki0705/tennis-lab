from pathlib import Path

import pytest

from src.tasks.ball_detection.data.datasets.reader import BallDataset
from src.tasks.ball_detection.dataset_statistics.counts import summarize_dataset
from src.tasks.ball_detection.generate_dataset.generation import Generation, TrackNet
from tests.support.tasks.ball_detection.tracknet import write_tracknet


def test_release_facts_and_original_jpegs(tmp_path: Path) -> None:
    source = tmp_path / "raw"
    write_tracknet(source)
    label = source / "game1/Clip1/Label.csv"
    label.write_text(
        label.read_text().replace("0000.jpg,1,10,12,0", "0000.jpg,1,10,48,0")
    )
    cfg = TrackNet(
        dataset="tracknet",
        root="raw",
        fps=30,
        split={"train": ["game1"], "val": ["game2"], "test": ["game3"]},
    )
    target = tmp_path / "tracknet"
    build = Generation(cfg, source, target)
    dataset = build.build()
    clip = dataset.read_clip("tracknet/game1/Clip1")
    assert [r.event for r in clip] == ["none", "hit", "unlabeled", "bounce"]
    assert [r.pts for r in clip] == [0, 1, 2, 3]
    assert [r.image.read_jpeg() for r in clip] == [
        (label.parent / f"{j:04d}.jpg").read_bytes() for j in range(4)
    ]
    assert clip[0].balls[0].xy_native == (10.0, 48.0) and clip[0].balls[0].xy_image == (
        10.0,
        47.0,
    )
    assert (
        clip[1].balls[0].reported_visibility == 2
        and clip[2].absence_reason == "not_visible"
    )
    summary = summarize_dataset(dataset)
    assert (
        summary["counts"]["frames"] == 12 and summary["point_counts"]["observed"] == 6
    )
    assert summary["point_counts"]["occlusion_estimated"] == 3
    assert dataset.split_of("tracknet/game3/Clip1") == "test"
    with pytest.raises(FileExistsError):
        build.build()
    BallDataset(target, "tracknet", expected_digest=dataset.digest).verify()
