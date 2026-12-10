from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from src.tasks.ball_refiner_3d.inference.segmentation import DEFAULT_PICKING
from src.tasks.event_vlm.dataset import _load_upstream_manifest
from src.tasks.event_vlm.upstream import (
    BASE_SHA256,
    FUSION_SHA256,
    PREDICTION_SCHEMA,
    PREPARED_SHA256,
    RUN_NAME,
    TRAINING_SOURCE_SHA256,
    _verify_held_out_peaks,
    read_scores,
    sha256_file,
)
from src.utils.io import write_json_atomic


@pytest.mark.parametrize("change", [None, "frames", "classes", "sha256"])
def test_read_scores_requires_published_frame_and_class_axes(
    tmp_path: Path, change: str | None
) -> None:
    path = tmp_path / "scores.npz"
    probability = np.asarray([[0.1, 0.6, 0.2], [0.3, 0.2, 0.9]], dtype=np.float32)
    np.savez(
        path,
        clip_id="clip",
        fps=60.0,
        frame=[0, 2] if change == "frames" else [0, 1],
        manifest_sha256=TRAINING_SOURCE_SHA256,
        prepared_sha256=PREPARED_SHA256,
        event_classes=["bounce", "shot", "net"]
        if change == "classes"
        else ["shot", "bounce", "net"],
        event_probability=probability,
    )
    pin = "0" * 64 if change == "sha256" else sha256_file(path)
    if change is None:
        np.testing.assert_array_equal(
            read_scores(path, pin, clip_id="clip", frames=2, fps=60.0), probability
        )
    else:
        with pytest.raises(ValueError, match="SHA-256 mismatch|probability grid"):
            read_scores(path, pin, clip_id="clip", frames=2, fps=60.0)


def test_replay_must_preserve_archived_peaks() -> None:
    original = np.asarray([[0.4, 0.6, 0.3]], dtype=np.float32)
    assert _verify_held_out_peaks(original + 0.01, original, "clip") == pytest.approx(
        0.01
    )
    with pytest.raises(ValueError, match="held-out peaks"):
        _verify_held_out_peaks(original - 0.2, original, "clip")


def test_archived_prediction_inventory_joins_match_splits(tmp_path: Path) -> None:
    path = tmp_path / "predictions.json"
    write_json_atomic(path, {
        "schema": PREDICTION_SCHEMA, "run": RUN_NAME, "prepared_manifest_sha256": TRAINING_SOURCE_SHA256,
        "prepared_sha256": PREPARED_SHA256, "base_sha256": BASE_SHA256, "fusion_sha256": FUSION_SHA256,
        "picking": asdict(DEFAULT_PICKING),
        "splits": {"train": ["video_000/clip_000"], "val": [], "test": ["video_000/clip_002"]},
        "clips": {
            "video_000/clip_000": {"path": "scores/000.npz", "sha256": "a" * 64},
            "video_000/clip_002": {"path": "scores/002.npz", "sha256": "b" * 64},
        },
        "archived_test_peak_replay_max_abs_delta": {"video_000/clip_002": 0.0},
    })
    digest = sha256_file(path)
    splits = {"train": ["match_001/clip_000"], "val": [], "test": ["match_001/clip_002"]}
    predictions = _load_upstream_manifest(path, digest, splits)
    assert predictions["match_001/clip_002"].path == "scores/002.npz"
    assert predictions["match_001/clip_000"].sha256 == "a" * 64
    with pytest.raises(ValueError, match="fixed Coverage R2"):
        _load_upstream_manifest(
            path, digest, {**splits, "train": splits["test"], "test": splits["train"]}
        )
    for clip_id in ("match_002/clip_000", "match_001/clip_069"):
        with pytest.raises(ValueError, match="No fixed Meiji clip mapping"):
            _load_upstream_manifest(path, digest, {**splits, "train": [clip_id]})
