from __future__ import annotations

from pathlib import Path

import pytest

from src.tennis_scene.evaluation.ball3d.loco_geometry import _player_pin
from src.tennis_scene.pipeline.components.people.player_selection import (
    PlayerSelectionModule,
)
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
        node: str,
        deps: dict[str, ArtifactRef],
        *,
        schema: str = "fixture",
        version: int = 1,
        origin: str = "component",
    ) -> ArtifactRef:
        return store.publish(
            node,
            {},
            ArtifactCodec(dict),
            schema=schema,
            version=version,
            identity={"dependencies": json_value(deps)},
            dependencies=deps,
            provenance={"origin": origin},
        )

    ball = add("ball_detection/cam3", {})
    selection_io = PlayerSelectionModule.io
    calibration_port = selection_io.inputs["calibration"]
    court = add(
        "court_calibration", {},
        schema=calibration_port.schema, version=calibration_port.version,
    )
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
        add(
            f"player_selection/{camera}",
            {"calibration": court, "tracks": tracks},
            schema=selection_io.output_schema,
            version=selection_io.version,
        )
    if contamination == "none":
        assert _player_pin(store.root).evidence == "player"
    else:
        with pytest.raises(ValueError, match="leakage|ancestry"):
            _player_pin(store.root)
