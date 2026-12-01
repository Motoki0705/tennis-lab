"""Content addresses bind the entire builder tracking inventory."""

from pathlib import Path

import pytest

from src.tennis_scene.ball_events.meiji_benchmark import CLIP_IDS
from src.tennis_scene.pipeline.storage.clip_store import ArtifactRef
from src.tennis_scene.player_identity.meiji_tracking_inputs import (
    read_tracking_manifest,
    tracking_manifest,
)
from src.utils.io import write_json_atomic


def test_tracking_manifest_rejects_a_changed_clip_reference(tmp_path: Path) -> None:
    refs = {
        clip: ArtifactRef(
            f"{i:064x}",
            f"components/track/{i}.json",
            "a" * 64,
            "multiview_pose_tracks",
            1,
            "b" * 64,
        )
        for i, clip in enumerate(CLIP_IDS)
    }
    path = tmp_path / "tracking_manifest.json"
    manifest = tracking_manifest(refs)
    write_json_atomic(path, manifest)
    assert read_tracking_manifest(path) == refs

    manifest["clips"][CLIP_IDS[4]]["sha256"] = "c" * 64
    write_json_atomic(path, manifest)
    with pytest.raises(ValueError, match="content digest disagrees"):
        read_tracking_manifest(path)
