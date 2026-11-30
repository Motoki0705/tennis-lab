"""A/B score anchors reproduce the ambiguous serve sequence in clip_026."""

from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray
from sqlalchemy import RowMapping

from src.tennis_scene.analytics.db.identity import _Clip, _scoring_anchors
from src.tennis_scene.analytics.identity.pairs import (
    CourtSpan,
    IdentitySpan,
    resolve_teams,
)

_CLIP_026 = (
    ("e001", 100, "shot", "serve_overhead", -1),
    ("e002", 145, "bounce", "bounce", 0),
    ("e003", 172, "shot", "groundstroke_forehand", 1),
    ("e004", 225, "bounce", "bounce", 0),
    ("e005", 253, "shot", "groundstroke_forehand", -1),
    ("e006", 281, "net", "net_in", 0),
    ("e007", 298, "bounce", "bounce", 0),
    ("e008", 333, "bounce", "bounce", 0),
    ("e031", 852, "shot", "serve_overhead", -1),
    ("e032", 906, "bounce", "bounce", 0),
    ("e033", 950, "shot", "groundstroke_forehand", 1),
    ("e034", 1004, "bounce", "bounce", 0),
    ("e035", 1020, "shot", "groundstroke_backhand", -1),
    ("e036", 1119, "bounce", "bounce", 0),
)


@pytest.mark.parametrize("second_side", [-1, 1], ids=["clip_026", "opposite_restart"])
def test_serve_after_a_live_rally_cannot_anchor_the_confirmed_server(
    second_side: int,
) -> None:
    events = [
        {
            "id": i,
            "source_event_id": key,
            "frame": frame,
            "kind": kind,
            "subtype": subtype,
            "court_side": second_side if key == "e031" else side,
            "status": "certain",
            "frame_uncertainty": 4,
        }
        for i, (key, frame, kind, subtype, side) in enumerate(_CLIP_026, 1)
    ]
    coverage: NDArray[np.bool_] = np.ones(1262, dtype=np.bool_)
    coverage[494:531] = False
    coverage[551:606] = False
    point = {
        "id": 1,
        "score_status": "confirmed",
        "score_source": "projects_json",
        "start_frame": None,
        "end_frame": None,
        "completeness": "unknown",
        "terminal_cause": "unknown",
        "match_point_key": "clip_026-point",
        "score_before_json": {"games": [1, 2], "points": [3, 4]},
        "server_team": "B",
        "winner_team": "A",
    }
    identities = [
        IdentitySpan(i, i, 0, 1262, gid, {})
        for i, gid in enumerate(("player_01", "player_03", "player_02", "player_04"))
    ]
    span = CourtSpan(0, 1262, (0, 1), (2, 3))
    clip = SimpleNamespace(
        points=[point],
        events={1: events},
        row={"clip_id": "video_000/clip_026", "num_frames": 1262},
        spans=[span],
        identities=identities,
        source={},
        outside_events=(),
        scene=SimpleNamespace(ball_event_coverage=coverage),
    )
    match = cast(
        RowMapping,
        cast(object, {"first_server": "A", "side_a_name": "A", "side_b_name": "B"}),
    )
    run = cast(RowMapping, cast(object, {"projects_json_sha256": "a" * 64}))

    # A separate confirmed source interval anchors B on the same side.
    valid = cast(
        _Clip,
        cast(
            object,
            SimpleNamespace(
                **{
                    **vars(clip),
                    "row": {**clip.row, "clip_id": "video_000/control"},
                    "events": {1: events[:8]},
                }
            ),
        ),
    )
    correct, _ = _scoring_anchors(valid, match, run, {})
    observed, holds = _scoring_anchors(cast(_Clip, cast(object, clip)), match, run, {})
    assert all(anchor.evidence["source_event_id"] != "e031" for anchor in observed)
    assert holds["serve_after_live_play"] >= 1
    resolved = resolve_teams({span.partition(identities)}, (*correct, *observed))
    assert resolved.teams == {
        ("player_01", "player_03"): "B",
        ("player_02", "player_04"): "A",
    }
