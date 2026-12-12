"""Relocation preserves camera identity, annotations, and JPEG byte ranges."""

from pathlib import Path

import pytest

from src.tasks.ball_detection.data.datasets.contracts import DatasetName
from src.tasks.ball_detection.data.datasets.reader import BallDataset
from src.tasks.ball_detection.data.distribution import prepare_distribution
from src.tasks.ball_detection.dataset_statistics.counts import summarize_dataset
from tests.unit.tasks.ball_detection.data.datasets.test_dataset import (  # noqa: F401
    meiji_3cam_root,
    meiji_4cam_root,
    tracknet_root,
    web_root,
)


@pytest.mark.parametrize(
    ("fixture", "source"),
    [
        ("web_root", "web"),
        ("tracknet_root", "tracknet"),
        ("meiji_3cam_root", "meiji"),
        ("meiji_4cam_root", "meiji"),
    ],
)
def test_portable_source(
    request: pytest.FixtureRequest, tmp_path: Path, fixture: str, source: DatasetName
) -> None:
    root = request.getfixturevalue(fixture)
    dataset = BallDataset(root, source)
    output = tmp_path / "distribution" / source
    digest = prepare_distribution(dataset, output)
    assert digest == dataset.digest
    moved = tmp_path / "moved"
    output.rename(moved)
    other = BallDataset(moved, source, expected_digest=digest)
    other.verify()
    assert summarize_dataset(dataset) == summarize_dataset(other)
    for meta in other.clips:
        assert (moved / meta.shard).read_bytes() == (root / meta.shard).read_bytes()
        assert not (moved / meta.shard).samefile(root / meta.shard)
    if source == "meiji":
        with pytest.raises(ValueError, match="All cameras"):
            prepare_distribution(dataset, output, clip_ids=[dataset.clips[0].clip_id])


@pytest.mark.parametrize(
    "fault", ["empty", "duplicate", "unknown", "overlap", "changed"]
)
def test_invalid_distribution_not_published(
    request: pytest.FixtureRequest, tmp_path: Path, fault: str
) -> None:
    root = request.getfixturevalue("web_root")
    dataset = BallDataset(root, "web")
    clip = dataset.clips[0]
    ids = {"empty": [], "duplicate": [clip.clip_id] * 2, "unknown": ["unknown"]}.get(
        fault, [clip.clip_id]
    )
    output = (root if fault == "overlap" else tmp_path) / "subset"
    if fault == "changed":
        path = root / clip.shard
        path.write_bytes(path.read_bytes()[:-1] + b"x")
    with pytest.raises(ValueError):
        prepare_distribution(dataset, output, clip_ids=ids)
    assert not output.exists()
