"""Match orientation from annotated balls through the real court, side and camera stores."""

from __future__ import annotations

from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pytest

from src.tennis_scene.ball_positions import MatchBallPositions
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.match_pipeline.geometry import build_court_side
from src.tennis_scene.pipeline.imports.external_ball_geometry import (
    PinnedBallCourt,
    prepare_ball_geometry,
    read_prepared_geometry,
)
from src.tennis_scene.pipeline.orchestration.clip_inputs import (
    PreparedDatasetClip,
    prepare_video_inputs,
)
from src.tennis_scene.pipeline.runtime.errors import ReconstructionUnavailable
from src.tennis_scene.pipeline.video_court.store import VideoCourtArtifact
from src.utils.io import write_json_atomic
from tests.integration.tennis_scene.test_video_court import CAMERAS, CLIPS
from tests.integration.tennis_scene.test_video_court_side import prefix_stores
from tests.support.tennis_scene.pipeline.auto_pipeline import _camera

FRAMES = 24
CENTERS = ([-8.0, -16.0, 9.0], [8.0, -16.0, 9.0], [5.0, 16.0, 9.0])


class PreparedMatch(NamedTuple):
    layout: MatchLayout
    clips: list[PreparedDatasetClip]
    court: VideoCourtArtifact
    config: Any


def _annotate(match: MatchLayout, clip: PreparedDatasetClip, kind: str) -> None:
    """Project one known 3D ball path into the fixture cameras."""
    source = clip.media.source
    # A shorter contradicting clip leaves the match decision to the full rally.
    active = {"no_ball": 0, "opposite": 10}.get(kind, FRAMES)
    step = np.arange(FRAMES)
    xyz = np.c_[1 + step * 0.05, -8 + step * 0.3, np.full(FRAMES, 1.4)]
    if kind == "on_symmetry_axis":
        xyz = np.c_[np.zeros(FRAMES), np.zeros(FRAMES), np.linspace(0.4, 4.5, FRAMES)]
    cameras = {}
    for name, center in zip(CAMERAS, CENTERS, strict=True):
        camera = _camera(name, center).half_turned(
            kind == "opposite" and name == "cam2"
        )
        # One camera follows another ball, so no orientation explains the views.
        other_ball = kind == "inconsistent" and name == "cam2"
        pixels = camera.project(xyz[::-1] * [-1, 1, 2] if other_ball else xyz)[0]
        cameras[name] = {
            "input_file": f"{name}.mp4",
            "source": None,
            "target": None,
            "metadata": None,
            "frames": [
                {
                    "frame": frame,
                    "xy": pixels[frame].tolist() if frame < active else None,
                    "state": "observed" if frame < active else "no_active_ball",
                    "confidence": None,
                    "reported_visibility": None,
                    "support_frames": None,
                    "time_seconds": None,
                    "pts": None,
                    "occlusion": None,
                    "break_before": None,
                    "notes": None,
                }
                for frame in range(FRAMES)
            ],
        }
    document = {
        "schema_version": 1,
        "clip_id": source.clip_id,
        "created_by": "fixture",
        "coordinate_system": "native_pixels_top_left",
        "width": source.size[0],
        "height": source.size[1],
        "fps": source.fps,
        "num_frames": source.num_frames,
        "metadata": {"media_sha256": dict(clip.inputs.media_sha256)},
        "cameras": cameras,
    }
    write_json_atomic(
        match.ball_positions_json(clip.inputs.record.clip_name),
        MatchBallPositions.model_validate(document, strict=False).model_dump(
            mode="json"
        ),
    )


@pytest.fixture
def match(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> PreparedMatch:
    pipeline, _, _, court, _ = prefix_stores(
        tmp_path, monkeypatch, "agreement", registered=True
    )
    layout = MatchLayout(tmp_path / "match_001")
    return PreparedMatch(
        layout, prepare_video_inputs(layout.root), court, pipeline.config
    )


@pytest.mark.parametrize(
    ("kind", "reason"),
    [
        ("no_ball", "court_side_insufficient_frames"),
        ("on_symmetry_axis", "court_side_ambiguous_margin"),
    ],
)
def test_clip_without_its_own_decision_uses_the_match_decision_and_records_it(
    match: PreparedMatch, kind: str, reason: str
) -> None:
    first, second = match.clips
    _annotate(match.layout, first, "rally")
    _annotate(match.layout, second, kind)

    result = build_court_side(match.layout, match.clips, match.config, match.court, "code")

    assert result.details["view_half_turns"] == [False, False, True]
    assert result.details["clips_using_video_decision"] == {CLIPS[1]: reason}
    pinned = PinnedBallCourt.load(
        match.layout.court_side_store, result.details["side"], match.court.root, None
    )
    verdicts = {}
    for clip in match.clips:
        positions = match.layout.ball_positions_json(clip.inputs.record.clip_name)
        prepared = read_prepared_geometry(
            clip, prepare_ball_geometry(clip, pinned, "code", positions_path=positions)
        )
        assert prepared.camera_sides == {"cam0": -1, "cam1": -1, "cam2": 1}
        verdicts[clip.media.source.clip_id] = prepared.provenance[
            "shared_side_clip_verdict"
        ]
    assert verdicts == {
        CLIPS[0]: {"status": "ok", "reason": None},
        CLIPS[1]: {"status": "warning", "reason": reason},
    }


@pytest.mark.parametrize(
    ("kinds", "reason"),
    [
        (("rally", "opposite"), "court_side_video_shared_conflict"),
        (("rally", "inconsistent"), "court_side_no_consistent_hypothesis"),
        (("no_ball", "no_ball"), "court_side_video_shared_insufficient_frames"),
        (
            ("on_symmetry_axis", "on_symmetry_axis"),
            "court_side_video_shared_ambiguous_margin",
        ),
    ],
)
def test_unusable_clip_or_undecided_match_stops_the_build_and_the_cameras(
    match: PreparedMatch, kinds: tuple[str, str], reason: str
) -> None:
    for clip, kind in zip(match.clips, kinds, strict=True):
        _annotate(match.layout, clip, kind)

    with pytest.raises(ReconstructionUnavailable) as stopped:
        build_court_side(match.layout, match.clips, match.config, match.court, "code")

    assert stopped.value.reason == reason
    digest = stopped.value.diagnostics["artifact_digest"]
    stores = match.layout.court_side_store, digest, match.court.root, None
    if stopped.value.diagnostics["shared"]["reason"] is not None:
        with pytest.raises(ValueError, match="undecided video court side"):
            PinnedBallCourt.load(*stores)
        return
    clip = match.clips[1]
    positions = match.layout.ball_positions_json(clip.inputs.record.clip_name)
    with pytest.raises(ReconstructionUnavailable) as rejected:
        prepare_ball_geometry(
            clip, PinnedBallCourt.load(*stores), "code", positions_path=positions
        )
    assert rejected.value.reason == reason
