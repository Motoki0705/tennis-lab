from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.visualization.annotation_comparison import (
    __main__ as comparison_cli,
)
from src.utils.checksum import dual_sha256
from src.utils.io import write_json_atomic
from src.utils.video.writer import save_video_rgb
from tests.support.tennis_scene.video_dataset import write_clip_metadata

_CLIP = "clip_007"


_NAMES = ("legacy", "sol-1", "sol-2", "tera")


_POSITIONS = (
    ((52.0, 40.0), (72.0, 50.0), (41.0, 35.0), (40.0, 40.0), None),
    ((55.0, 44.0), (72.0, 50.0), None, (52.0, 49.0), (49.0, 37.0)),
    ((65.0, 47.0), (72.0, 50.0), None, None, (50.0, 40.0)),
    ((70.0, 54.0), (72.0, 50.0), None, (170.0, 21.0), (160.5, 22.0)),
)


_EVENTS = (
    ((0, "shot", "serve_overhead"), (4, "bounce", "bounce")),
    ((1, "shot", "smash"), (4, "net", "net_fault")),
    (),
    ((2, "bounce", "bounce"), (2, "net", "net_fault")),
)


@pytest.fixture
def match_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[MatchLayout, tuple[tuple[str, MatchLayout], ...]]:
    monkeypatch.setattr(comparison_cli, "PROJECT_ROOT", tmp_path)
    match = MatchLayout(tmp_path / "match_001")
    write_clip_metadata(
        match.root,
        match.clip_id(_CLIP),
        frames=5,
        cameras=1,
        width=160,
        height=120,
        fps=7.5,
    )
    video = match.clip_video(_CLIP, "cam0")
    frames = np.stack(
        [np.full((120, 160, 3), 28 * index, np.uint8) for index in range(5)]
    )
    save_video_rgb(frames, video, fps=7.5)
    digest = dual_sha256(video)

    sources = []
    for index, (name, coords, events) in enumerate(
        zip(_NAMES, _POSITIONS, _EVENTS, strict=True)
    ):
        layout = MatchLayout(tmp_path / name / "match_001")
        rows = []
        missing_state = ("unknown", "no_active_ball", "in_frame", "out_of_frame")[index]
        for frame, point in enumerate(coords):
            rows.append(
                {
                    "frame": frame,
                    "xy": point,
                    "state": "observed" if point is not None else missing_state,
                    "occlusion": "occluded" if point is None and index == 2 else None,
                    "confidence": None,
                    "reported_visibility": "out_of_frame"
                    if (index, frame) == (0, 4)
                    else None,
                    "support_frames": None,
                    "time_seconds": None,
                    "pts": None,
                    "break_before": None,
                    "notes": None,
                }
            )
        write_json_atomic(
            layout.ball_positions_json(_CLIP),
            {
                "schema_version": 1,
                "clip_id": match.clip_id(_CLIP),
                "created_by": "fixture",
                "width": 160,
                "height": 120,
                "fps": 7.5,
                "num_frames": 5,
                "metadata": None,
                "coordinate_system": "native_pixels_top_left",
                "cameras": {
                    "cam0": {
                        "input_file": "cam0.mp4",
                        "source": None,
                        "target": None,
                        "metadata": None,
                        "frames": rows,
                    }
                },
            },
        )
        write_json_atomic(
            layout.ball_events_json(_CLIP),
            {
                "schema_version": 1,
                "clip_id": match.clip_id(_CLIP),
                "created_by": "fixture",
                "fps": 7.5,
                "num_frames": 5,
                "media_sha256": {"cam0": digest},
                "player_hint_camera": None,
                "events": [
                    {
                        "id": str(i),
                        "kind": kind,
                        "subtype": subtype,
                        "frame": frame,
                        "frame_uncertainty": 0,
                        "status": "certain",
                        "cameras": ["cam0"],
                        "evidence": "fixture",
                    }
                    for i, (frame, kind, subtype) in enumerate(events)
                ],
                "excluded_events": [],
                "unlabelable": [],
                "point_outcome": {
                    "created_by": "fixture",
                    "terminal_cause": "net_error",
                    "terminal_frame": 4,
                    "cause_detail": None,
                    "winner_side": -1,
                    "winner_team": "fixture-private-team",
                    "serve_attempts": [],
                },
            },
        )
        sources.append((name, layout))
    return match, tuple(sources)


def _cli_args(
    match: MatchLayout,
    sources: tuple[tuple[str, MatchLayout], ...],
    output: Path,
) -> list[str]:
    args = ["--media-match", str(match.root), "--output", str(output), "--clip", _CLIP]
    for name, layout in sources:
        args += ["--source", f"{name}={layout.root}"]
    return args
