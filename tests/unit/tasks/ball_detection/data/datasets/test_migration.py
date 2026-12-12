"""Use the old builder and TrackNet release fixture for full legacy readback."""

from __future__ import annotations

import os
from contextlib import ExitStack
from pathlib import Path

import pytest

from src.tasks.ball_detection.data.datasets.migration.legacy import (
    TrackNetOriginals,
    _matches_native,
    legacy_identity,
    migrate_legacy,
)
from src.tasks.ball_detection.data.datasets.migration.verify import compare_legacy
from src.tasks.ball_detection.data.datasets.reader import BallDataset
from src.tasks.ball_detection.data.datasets.writer import dataset_writer
from src.tasks.ball_detection.data.store import BallFrameStore
from src.tasks.ball_detection.generate_dataset.frame_store.builder import build_dataset
from tests.support.tasks.ball_detection.frame_sources import (
    TRACKNET_SOURCE,
    SourceRoots,
    write_tracknet,
)


@pytest.fixture(scope="module")
def release(tmp_path_factory: pytest.TempPathFactory) -> tuple[BallFrameStore, Path]:
    roots = SourceRoots(tmp_path_factory.mktemp("legacy-tracknet"))
    raw = roots.data / "tennis" / "tracknet"
    write_tracknet(raw)
    return BallFrameStore(
        build_dataset(roots.config({"tracknet": TRACKNET_SOURCE}))
    ), raw


def test_legacy_tracknet_reuses_inodes_and_preserves_all_frames(
    release: tuple[BallFrameStore, Path], tmp_path: Path
) -> None:
    old, raw = release
    destination = tmp_path / "tracknet"
    with ExitStack() as stack:
        originals = TrackNetOriginals(tmp_path, raw, stack)
        with dataset_writer(destination, "tracknet") as writer:
            clips, evidence = migrate_legacy(
                old, writer, web=None, tracknet=originals, meiji_root=None
            )
            digest = writer.publish(clips)
    reader = BallDataset(destination, "tracknet")
    result = compare_legacy(
        old,
        reader,
        {
            "dataset_digest": digest,
            "legacy_sha256": legacy_identity(old),
            "legacy_clips": evidence,
        },
        workers=2,
    )
    compared = result["compared_and_added_facts"]
    assert isinstance(compared, dict) and compared["frames"] == 12
    assert result["matched_original_annotations"] == {"tracknet_drive": 3}
    assert result["shared_inodes"] == 3 and result["differences"] == 0
    # A complete scan must leave the legacy mmap cache empty. One retained
    # descriptor per clip exhausted the host's limit during the 1,534-clip scan.
    assert not old._shards
    path = reader.read_clip("tracknet/game1/Clip1")[0].image.path
    assert os.path.samestat(path.stat(), old.image_path(old.clips[0]).stat())


def test_changed_tracknet_original_is_a_hard_failure(
    release: tuple[BallFrameStore, Path], tmp_path: Path
) -> None:
    old, raw = release
    relative_label = Path("game1/Clip1/Label.csv")
    corrupt_release = tmp_path / "release"
    label = corrupt_release / relative_label
    label.parent.mkdir(parents=True)
    label.write_bytes((raw / relative_label).read_bytes() + b"\n")
    destination = tmp_path / "tracknet"
    with (
        pytest.raises(ValueError, match=r"tracknet/game1/Clip1 .*original SHA-256"),
        ExitStack() as stack,
        dataset_writer(destination, "tracknet") as writer,
    ):
        originals = TrackNetOriginals(tmp_path, corrupt_release, stack)
        migrate_legacy(old, writer, web=None, tracknet=originals, meiji_root=None)
    assert not destination.exists()


def test_web_coordinate_provenance_matches_the_measured_float32_resize() -> None:
    # Original native pixel, old 1080p float32 and measured 720p float32.
    native = (869.8, 46.1)
    stored = (579.8666381835938, 30.73333168029785)
    assert _matches_native(stored, native, 2 / 3, previously_stored=True)
    assert not _matches_native(stored, native, 2 / 3)
