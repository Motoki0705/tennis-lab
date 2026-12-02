from pathlib import Path

import numpy as np
import pytest

from src.tasks.event_vlm.upstream import (
    MEIJI_V3_MANIFEST_SHA256,
    PREPARED_SHA256,
    _verify_held_out_peaks,
    read_scores,
    sha256_file,
)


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
        manifest_sha256=MEIJI_V3_MANIFEST_SHA256,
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
