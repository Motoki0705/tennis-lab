from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from src.tasks.annotation.prepared.contracts import (
    read_json,
)
from src.tasks.player_detection.data.store import (
    BBOX_SOURCE_CODES,
    PlayerFrameStore,
)
from src.tasks.player_detection.generate_dataset.builder import build_dataset
from tests.support.tasks.player_detection.annotations import write_json
from tests.support.tasks.player_detection.chat_root import (
    SyntheticRoot,
    frame_pixels,
)
from tests.unit.tasks.player_detection.conftest import synthetic_root as synthetic_root


def test_build_retains_empty_frames_with_tracks_and_native_timing(synthetic_root: SyntheticRoot) -> None:
    destination = build_dataset(synthetic_root.config)
    store = PlayerFrameStore(destination)

    assert [clip.clip_id for clip in store.clips] == ["src_a__run__f000-006", "src_b__run__f010-016"]
    metadata = json.loads((destination / "metadata.json").read_text())
    assert metadata["clips_without_players"] == ["src_b__run__f010-016"]
    assert metadata["counts"]["stored_frames"] == 12
    assert metadata["counts"]["confirmed_empty_frames"] == 9
    assert store.frames["frame_index"].tolist() == list(range(6)) * 2
    expected_pts = [f.clip_pts for f in synthetic_root.manifest.frames]
    assert store.frames["clip_pts"][:6].tolist() == expected_pts
    clip = store.clips[0]
    assert clip.track_ids == ("p1", "p2")
    assert clip.split == "train"  # fewer than three source groups
    assert store.clip_frames(clip).tolist() == list(range(6))

    first = store.instances_of(1)
    assert [clip.track_ids[i] for i in first.track_index] == ["p2", "p1"]
    np.testing.assert_allclose(first.boxes_xyxy[1], [50, 10, 70, 60])
    second = store.instances_of(2)
    assert second.bbox_source.tolist() == [BBOX_SOURCE_CODES["observed"], BBOX_SOURCE_CODES["unresolved"]]
    assert np.isnan(second.boxes_xyxy[1]).all()
    assert store.instances_of(4).truncated.tolist() == [True]
    assert store.instances_of(0).boxes_xyxy.shape == (0, 4)
    assert store.clips[1].track_ids == ()

    for row, frame_index in enumerate(list(range(6)) * 2):
        expected_bgr = cv2.cvtColor(frame_pixels(frame_index), cv2.COLOR_RGB2BGR).astype(np.int16)
        # Lossless clip -> JPEG q95: only small chroma/quantization error.
        assert np.abs(store.read_bgr(row).astype(np.int16) - expected_bgr).mean() < 4.0


def test_build_refuses_existing_version_and_invalid_annotations(synthetic_root: SyntheticRoot) -> None:
    build_dataset(synthetic_root.config)
    with pytest.raises(FileExistsError):
        build_dataset(synthetic_root.config)

    path = synthetic_root.root / "annotated/processed/player/src_a__run__f000-006.json"
    annotation = read_json(path)
    annotation["frames"].pop()
    write_json(path, annotation)
    config = synthetic_root.config
    other = type(config)(**{**{f: getattr(config, f) for f in config.__slots__}, "dataset_dir": config.dataset_dir.parent / "v2"})
    with pytest.raises(ValueError, match="invalid annotation"):
        build_dataset(other)
    assert not other.dataset_dir.exists()
