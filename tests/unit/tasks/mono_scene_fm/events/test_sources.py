"""Recorded contacts: whose side, which ones are in play, and what was not judged."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.tasks.mono_scene_fm.events.inventory import counted
from src.tasks.mono_scene_fm.events.sources import RecordedContacts
from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256
from src.utils.io import save_json

CLIPS = {
    "match_001-clip_009": ("001", "clip_009", "match_001", 2),
    "match_007-clip_004": ("007", "clip_004", "match_007", 1),
    "video_000-clip_001": ("004", "clip_001", "match_004", 1),
}


def seen(id: str, kind: str, subtype: str, frame: int, **more: Any) -> dict[str, Any]:
    return dict(
        id=id,
        kind=kind,
        subtype=subtype,
        frame=frame,
        frame_uncertainty=1,
        status="certain",
        cameras=["cam0"],
        evidence="seen",
        **more,
    )


def listed(frame: int, kind: str, in_point: bool = True, **more: Any) -> dict[str, Any]:
    return dict(id=f"e{frame}", frame=frame, kind=kind, in_point=in_point, **more)


def write(root: Path) -> None:
    (root / "first").mkdir()
    save_json(
        dict(
            schema_version=1,
            clip_id="match_001/clip_009",
            created_by="an AI",
            fps=59.94,
            num_frames=600,
            media_sha256={"cam0": "0" * 64},
            player_hint_camera="cam0",
            events=[
                seen("e1", "shot", "serve_overhead", 100, player_hint="far"),
                seen("e2", "net", "service_let", 120),
                seen("e3", "bounce", "bounce", 140),  # after the let ended the play
            ],
            excluded_events=[],
            unlabelable=[dict(start=110, end=114, reason="hidden")],
            point_outcome=dict(
                created_by="an AI", terminal_cause="unknown", serve_attempts=[]
            ),
        ),
        root / "first/clip_009.json",
    )
    (root / "imports/match_007").mkdir(parents=True)
    save_json(
        dict(
            schema_version=1,
            clip="clip_004",
            model="an AI",
            effort="high",
            media_sha256={"cam0": "0" * 64},
            annotation=dict(
                reference_camera="cam2",
                ball={},
                events=[
                    seen("a", "shot", "smash", 50, player_hint="near", in_point=True),
                    seen("b", "bounce", "bounce", 70, player_hint=None, in_point=True),
                ],
                excluded_events=[],
                unlabelable=[],
                notes="",
                point_outcome=dict(
                    terminal_cause="unknown",
                    cause_detail=None,
                    undetermined_reason=None,
                    deciding_contact_event_id=None,
                    terminal_event_id=None,
                    terminal_frame=None,
                    confidence="low",
                    rationale="none",
                    evidence=dict(cameras=[], frames=[]),
                    serve_attempts=[],
                    winner=None,
                    winner_end=None,
                ),
            ),
        ),
        root / "imports/match_007/clip_004.json",
    )


EVENTS = {
    "match_001-clip_009": [
        listed(100, "shot", ignored=False),
        listed(105, "bounce", ignored=True),  # the ball of the fault before
        listed(120, "net", ignored=False),
    ],
    "match_007-clip_004": [listed(50, "shot"), listed(70, "bounce")],
    "video_000-clip_001": [
        listed(
            30,
            "shot",
            subtype=None,
            position_m=[1.0, -12.0, 1.0],
            seen_between=[24, 34],
            doubts=["gap"],
        ),
        listed(
            60,
            "bounce",
            subtype=None,
            position_m=[1.0, 5.0, 0.0],
            seen_between=None,
            doubts=[],
        ),
        listed(
            90,
            "shot",
            in_point=False,
            subtype=None,
            position_m=[1.0, 12.0, 1.0],
            seen_between=[89, 90],
            doubts=[],
        ),
    ],
}
PLAY = {
    "match_001-clip_009": [40, 120],
    "match_007-clip_004": [10, 70],
    "video_000-clip_001": [5, 60],
}


@pytest.fixture
def recorded(tmp_path: Path) -> Any:
    write(tmp_path)

    def build(events: dict[str, Any] = EVENTS) -> RecordedContacts:
        rows = [
            dict(
                clip=clip,
                camera=camera,
                match=match,
                split="train",
                num_frames=600,
                players_per_side=players,
            )
            for clip, (_, _, match, players) in CLIPS.items()
            for camera in ("cam0", "cam2")
        ]
        inventory = [
            dict(id=c, source_version=v[0], clip=v[1], events=events[c])
            for c, v in CLIPS.items()
        ]
        rallies = [dict(clip=c, safe_inclusive=p) for c, p in PLAY.items()]
        lock = {}
        for name, doc in (
            ("inventory", dict(clips=inventory)),
            ("intervals", dict(rallies=rallies)),
        ):
            save_json(doc, tmp_path / f"{name}.json")
            lock[name] = dict(
                path=str(tmp_path / f"{name}.json"),
                sha256=file_sha256(tmp_path / f"{name}.json"),
            )
        save_json(lock, tmp_path / "lock.json")
        inputs: Any = SimpleNamespace(
            rows=rows, read=lambda row: {"half_turn": row["camera"] == "cam2"}
        )
        return RecordedContacts(
            inputs,
            FileRef(tmp_path / "lock.json", file_sha256(tmp_path / "lock.json")),
            tmp_path / "first",
            tmp_path / "imports",
        )

    return build


def test_sides_are_those_of_cam0_whichever_camera_the_annotator_chose(
    recorded: Any,
) -> None:
    sides = {
        r.clip: [c.side for c in r.contacts if c.kind == "shot"]
        for r in recorded().all()
    }
    assert sides == {
        "match_001-clip_009": ["far"],
        "match_007-clip_004": ["far"],  # near to cam2, which stands at the other end
        "video_000-clip_001": ["near", "far"],
    }


def test_only_contacts_of_the_ball_in_play_are_counted(recorded: Any) -> None:
    first, second, third = (counted(r) for r in recorded().all())
    assert (first["shot"], first["net"], first["bounce"]) == (1, 1, 0)
    assert first["beyond_play"] == 1  # the bounce after the let
    assert first["hidden_seconds"] == pytest.approx(5 / 59.94, rel=1e-3)
    assert (second["source"], second["shot"], second["coarse"]) == ("ai", 1, 0)
    assert (third["source"], third["shot"], third["bounce"]) == ("computed", 1, 1)
    # The shot falls into a gap of ten frames, and nobody saw the ball at the bounce.
    assert (third["doubtful"], third["coarse"]) == (1, 2)


def test_contacts_have_to_be_those_that_the_labels_used(recorded: Any) -> None:
    events = {
        **EVENTS,
        "match_007-clip_004": [listed(50, "shot"), listed(69, "bounce")],
    }
    with pytest.raises(ValueError, match="other contacts than the adopted labels"):
        recorded(events).all()
