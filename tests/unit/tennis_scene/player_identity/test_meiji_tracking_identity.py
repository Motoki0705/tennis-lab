"""The GT remap reads only the exact archived scenes from the frozen releases."""

from hashlib import sha256
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tennis_scene.pipeline.contracts import ClipSource, SourceVideo
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.storage.codec import encode_value
from src.tennis_scene.player_identity.meiji_tracking_inputs import (
    SCENE_INPUTS_NODE,
    MeijiTrackingClip,
)
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.io import json_value, write_json_atomic

identity = import_module("knowledge.runs.run-i3114-meiji-t2-identity-review.tracking_identity")


def _ref(root: Path, path: Path) -> dict[str, str]:
    return {
        "path": path.relative_to(root).as_posix(),
        "sha256": sha256(path.read_bytes()).hexdigest(),
    }


@pytest.mark.parametrize("swapped_version", ["v4", "v5"])
def test_legacy_selected_rejects_swapped_scene_with_same_p_axis(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    swapped_version: str,
) -> None:
    clip_id = "video_000/clip_003"
    v4, v5 = tmp_path / "v4", tmp_path / "v5"
    v4.mkdir()
    v5.mkdir()
    ids = np.array([0, 1, 2, 6], dtype=np.int32)
    source = ClipSource(
        clip_id,
        tuple(
            SourceVideo(camera, tmp_path / f"{camera}.mp4", "a" * 64, 1, 60.0, 320, 240)
            for camera in ("cam0", "cam1")
        ),
    )
    source_doc = json_value(source)
    source_sha = document_digest(source_doc)
    detection_rows: NDArray[np.int64] = np.arange(8, dtype=np.int64).reshape(4, 2)
    tracks = SimpleNamespace(
        camera_ids=source.camera_ids,
        frame_offsets=np.array([0, 4], dtype=np.int64),
        track_ids=ids.astype(np.int64),
        source_rows=detection_rows,
        selection=SimpleNamespace(selected_track_ids=tuple(ids.tolist())),
    )
    track_ref = {"artifact_id": "b" * 64}
    candidate_ref = {"artifact_id": "c" * 64}
    old_store = SimpleNamespace(
        source=source_doc,
        source_sha256=source_sha,
        references={identity.TRACK_NODE: track_ref},
        descriptor=lambda _: {"provenance": {"frame_pose_candidates": candidate_ref}},
    )
    monkeypatch.setattr(identity, "StoreReader", lambda _: old_store)
    monkeypatch.setattr(identity, "read_tracks", lambda *args, **kwargs: tracks)

    tracked_ref = {"artifact_id": "d" * 64, "path": "inputs/descriptor.json"}
    index: dict[str, Any] = {
        "schema": "tennis_scene_index_v1",
        "source": source_doc,
        "source_sha256": source_sha,
        "artifacts": {SCENE_INPUTS_NODE: tracked_ref},
    }
    v4_index = v4 / "scene.json"
    write_json_atomic(v4_index, index)
    scene = StoreReader(v5 / "scene.json", document=index)
    arrays: dict[str, Any] = {}
    inputs = v5 / "inputs"
    inputs.mkdir()
    descriptor = {
        "payload": {
            "pins": {"tracking": track_ref, "candidates": candidate_ref},
            "people": {
                "source_rows": encode_value(detection_rows[:, :, None], inputs, arrays),
                "grouped": {"identities": encode_value(ids, inputs, arrays)},
            },
        },
        "arrays": arrays,
    }
    metadata = v5 / "scene.metadata.json"
    write_json_atomic(metadata, {"player_identities": {"per_player": []}})
    v4_archive, v5_archive = v4 / "scene.npz", v5 / "scene.npz"
    for archive, position in ((v4_archive, 4), (v5_archive, 5)):
        np.savez(
            archive, player_track_ids=ids, player_position=np.full((4, 1, 3), position)
        )
    v4_row = {
        "frames": 1,
        "scene": _ref(v4, v4_index),
        "exports": {"scene/scene": _ref(v4, v4_archive)},
    }
    v5_row = {
        "exports": {
            "scene/scene": _ref(v5, v5_archive),
            "scene/metadata": _ref(v5, metadata),
        }
    }
    clip = MeijiTrackingClip(
        v5_row, source, scene, descriptor, scene, 0.0, (v5, tmp_path)
    )
    checked = identity._legacy_selected(clip, v4, v4_row, v5, tmp_path / "tracking", [])
    np.testing.assert_array_equal(checked.track_ids, ids)

    other_clip = tmp_path / "clip_006.npz"
    np.savez(other_clip, player_track_ids=ids, player_position=np.full((4, 1, 3), 6))
    (v4_archive if swapped_version == "v4" else v5_archive).write_bytes(
        other_clip.read_bytes()
    )
    with pytest.raises(
        ValueError, match=rf"clip_003: {swapped_version} scene archive SHA-256 mismatch"
    ):
        identity._legacy_selected(clip, v4, v4_row, v5, tmp_path / "tracking", [])
