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
from tests.unit.utils.configuration.test_paths import migrated_storage  # noqa: F401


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


@pytest.mark.parametrize("operation", ["generate", "distribute"])
def test_archived_dataset_blocks_generation_and_distribution(
    request: pytest.FixtureRequest, operation: str,
) -> None:
    from src.tasks.ball_detection.generate_dataset.generation import (
        Generation,
        TrackNet,
    )
    from src.utils.configuration.errors import PathContractError
    from tests.support.tasks.ball_detection.tracknet import write_tracknet

    _, repository, mount = request.getfixturevalue("migrated_storage")
    destination = repository / "data/ball_detection/tracknet"
    archived = mount / destination.relative_to("/")
    archived.parent.mkdir(parents=True)
    request.getfixturevalue("tracknet_root").rename(archived)
    source = BallDataset(archived, "tracknet")
    if operation == "generate":
        raw = repository / "data/raw"
        write_tracknet(raw, ("game1",))
        release = TrackNet(
            dataset="tracknet",
            root="raw",
            fps=30,
            split={"train": ["game1"], "val": [], "test": []},
        )
        with pytest.raises(PathContractError, match="archived on E:"):
            Generation(release, raw, destination).build()
    else:
        with pytest.raises(PathContractError, match="archived on E:"):
            prepare_distribution(source, destination, clip_ids=[source.clips[0].clip_id])
    assert not destination.exists()
    source.verify()


def test_external_datasets_travel_by_whole_recordings(tmp_path: Path) -> None:
    from tests.support.tasks.ball_detection.external_sources import build_external

    dataset = build_external(tmp_path / "data", "ball_yolo")
    assert dataset.source is not None
    whole = tmp_path / "distribution" / "whole"
    assert prepare_distribution(dataset, whole) == dataset.digest
    assert (whole / "source.json").read_bytes() == (dataset.root / "source.json").read_bytes()
    # The rally's parts keep their rows outside clips, also of part 3 without clips.
    rally = [meta.clip_id for meta in dataset.clips if meta.recording_id == "rally"]
    output = tmp_path / "distribution" / "rally"
    subset = BallDataset(output, "ball_yolo", expected_digest=prepare_distribution(dataset, output, clip_ids=rally))
    subset.verify()
    assert [meta.clip_id for meta in subset.clips] == rally
    assert subset.source == dataset.source
    # The serve has no rows outside clips: none of the rally's travel with it.
    serve = [meta.clip_id for meta in dataset.clips if meta.recording_id == "serve"]
    output = tmp_path / "distribution" / "serve"
    subset = BallDataset(output, "ball_yolo", expected_digest=prepare_distribution(dataset, output, clip_ids=serve))
    subset.verify()
    assert subset.source == dataset.source.model_copy(update={"outside_clips": ()})
    with pytest.raises(ValueError, match=r"whole recordings; select every clip of \['rally'\]"):
        prepare_distribution(dataset, tmp_path / "distribution" / "part", clip_ids=rally[:1])
