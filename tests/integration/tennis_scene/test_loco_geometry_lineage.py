from __future__ import annotations

from pathlib import Path

import pytest

from src.tennis_scene.evaluation.ball3d.loco_geometry import _player_pin
from src.tennis_scene.pipeline.contracts import ClipSource, SourceVideo
from src.tennis_scene.pipeline.storage.clip_store import ArtifactRef, ClipStore
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.utils.io import json_value


@pytest.mark.parametrize("contamination", ["none", "transitive_ball", "import"])
def test_player_geometry_checks_transitive_ball_and_import_ancestry(
    tmp_path: Path,
    contamination: str,
) -> None:
    source = ClipSource(
        "video_000/clip_000",
        tuple(
            SourceVideo(
                f"cam{i}", tmp_path / f"cam{i}.mp4", str(i) * 64, 6, 50.0, 960, 540
            )
            for i in range(4)
        ),
    )
    store = ClipStore(tmp_path / "store", json_value(source))

    def add(
        node: str, deps: dict[str, ArtifactRef], *, origin: str = "component"
    ) -> ArtifactRef:
        return store.publish(
            node,
            {},
            ArtifactCodec(dict),
            schema="fixture",
            version=1,
            identity={"dependencies": json_value(deps)},
            dependencies=deps,
            provenance={"origin": origin},
        )

    ball = add("ball_detection/cam3", {})
    court = add("court_calibration", {})
    for camera in source.camera_ids:
        deps = (
            {"upstream": ball}
            if contamination == "transitive_ball" and camera == "cam3"
            else {}
        )
        tracks = add(
            f"person_tracking/{camera}",
            deps,
            origin="annotation" if contamination == "import" else "component",
        )
        add(f"player_selection/{camera}", {"calibration": court, "tracks": tracks})
    if contamination == "none":
        assert _player_pin(store.root).evidence == "player"
    else:
        with pytest.raises(ValueError, match="leakage|ancestry"):
            _player_pin(store.root)
