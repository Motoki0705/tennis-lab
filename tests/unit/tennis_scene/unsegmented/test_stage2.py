"""Check release resumption against the current media and phase receipts."""

from dataclasses import replace
from pathlib import Path
from time import perf_counter

import pytest

from src.tennis_scene.pipeline.orchestration.clip_inputs import (
    PreparedDatasetClip,
    resolve_dataset_clip,
)
from src.tennis_scene.unsegmented import media, stage2
from src.tennis_scene.unsegmented.release import publish_release
from src.utils.checksum import dual_sha256
from src.utils.io import load_json, write_json_atomic
from tests.support.tennis_scene.window_release import (
    CAMERAS,
    DATASET_ID,
    detector_window_media,
)


@pytest.fixture
def completed_phases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[stage2.WindowInputs, PreparedDatasetClip]:
    clip = detector_window_media(tmp_path)
    dataset = tmp_path / "media-dataset"
    write_json_atomic(
        dataset / media.MEDIA_BINDING,
        {
            "schema": "unsegmented_media_v1",
            "dataset_id": DATASET_ID,
            "video_id": "video_000",
            "kind": "window",
            "frame_origin_sec": 0,
            "recording": {
                "fps": 30.0,
                "crf": 17,
                "cameras": [
                    {"camera_id": camera, "offset_sec": 0.0, "source_fps": 30.0}
                    for camera in CAMERAS
                ],
            },
        },
    )

    def prepare(
        _dataset: Path, _video_id: str
    ) -> tuple[str, tuple[PreparedDatasetClip, ...]]:
        current = resolve_dataset_clip(_dataset, clip.inputs.record)
        return DATASET_ID, (replace(clip, inputs=current),)

    monkeypatch.setattr(stage2, "prepare_video_inputs", prepare)
    inputs = stage2.WindowInputs.open(dataset, "video_000", tmp_path / "phases")
    began = perf_counter()
    inputs.complete("court", began, artifact_digest="a" * 64)
    for phase, parent in (
        ("observations", "court"),
        ("tracks", "observations"),
        ("body", "tracks"),
    ):
        inputs.complete(
            phase, began, upstream_sha256=dual_sha256(inputs.root / f"{parent}.json")
        )
    assert inputs.receipt("body")[0]["status"] == "complete"
    return inputs, clip


def test_release_rejects_a_shifted_window_with_an_unchanged_dataset_index(
    completed_phases: tuple[stage2.WindowInputs, PreparedDatasetClip],
) -> None:
    inputs, clip = completed_phases
    manifest = load_json(clip.inputs.manifest_path)
    for key in ("global_start_sec", "global_end_sec"):
        manifest[key] += 1 / 30
    for camera in manifest["cameras"]:
        camera["source_frame_start"] += 1
        camera["source_frame_end"] += 1
    write_json_atomic(clip.inputs.manifest_path, manifest)
    assert dual_sha256(inputs.dataset / "dataset.json") == inputs.dataset_sha256

    with pytest.raises(ValueError, match="body must complete on this version"):
        publish_release(inputs.dataset, inputs.video_id, inputs.root, "test")
    assert not (inputs.root / "release.json").exists()


def test_release_rejects_a_superseded_court_receipt(
    completed_phases: tuple[stage2.WindowInputs, PreparedDatasetClip],
) -> None:
    inputs, _ = completed_phases
    inputs.complete("court", perf_counter(), artifact_digest="b" * 64)

    with pytest.raises(
        ValueError, match="observations refers to a superseded court receipt"
    ):
        publish_release(inputs.dataset, inputs.video_id, inputs.root, "test")
    assert not (inputs.root / "release.json").exists()
