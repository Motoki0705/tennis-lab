"""The event table: which contacts it has, where it knows all of them, and who hit."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar, cast

import numpy as np
import pytest

from src.tasks.mono_scene_fm.allmatch.inputs import AllMatchInputs
from src.tasks.mono_scene_fm.events.native import disorder
from src.tasks.mono_scene_fm.events.readings import Hit
from src.tasks.mono_scene_fm.events.sources import FPS, ClipRecord, Contact
from src.tasks.mono_scene_fm.events.table import clocks, of_clip
from src.tasks.mono_scene_fm.redraw.flip import flip_labels, slot_order

CLIP = "match_001-clip_900"


def recorded(id: str, kind: Any, frame: int, **more: Any) -> Contact:
    given: dict[str, Any] = dict(
        certain=True, half_width=1.0, in_play=True, source="ai"
    )
    return Contact(id=id, kind=kind, frame=frame, **(given | more))


def record(**more: Any) -> ClipRecord:
    """A serve, its bounce, the return, and the bounce that ends the play."""
    given: dict[str, Any] = dict(
        clip=CLIP,
        match="match_001",
        split="train",
        frames=400,
        players_per_side=2,
        source="ai",
        contacts=(
            recorded("serve", "shot", 100, side="near", subtype="serve_overhead"),
            recorded("in", "bounce", 140),
            recorded(
                "return", "shot", 160, side="far", subtype="groundstroke_forehand"
            ),
            recorded("out", "bounce", 220),
        ),
        play=((50, 220),),
        unlabelable=(),
    )
    return ClipRecord(**(given | more))


def look(
    kind: str, frame: float | None = None, seen_until: int = 228
) -> dict[str, Any]:
    found = dict(tag="T1", kind=kind, why="after", at=220, seen_until=seen_until)
    return found if frame is None else found | dict(frame=frame, half_width=0.3)


def readings(**more: Any) -> Any:
    """By default the last contact was looked at, and both hitters."""
    given: dict[str, Any] = dict(
        moments={(CLIP, "out"): look("bounce", 220.4)},
        kinks={},
        hits={
            (CLIP, "serve"): Hit("H1", 1, "right"),
            (CLIP, "return"): Hit("H2", 2, "both"),
        },
        settled={},
        spans={},
        strokes={},
        racket_hand=lambda match, clip, player: "right",
    )
    return SimpleNamespace(**(given | more))


def native(ball: np.ndarray | None = None) -> Any:
    empty = np.zeros((400, 3)) if ball is None else ball
    seen = np.full(len(empty), ball is not None)
    # The first slot has player 1, and the partners at the far end are changed too.
    return SimpleNamespace(ball=empty, direct=seen, slots=np.array([1, 0, 3, 2]))


def build(read: Any = None, **more: Any) -> dict[str, Any]:
    return of_clip(record(**more), read or readings(), native(), {"match_001": 0.7})


def test_a_look_gives_the_time_and_the_play_is_known_six_frames_longer() -> None:
    clip = build()
    events = {e["id"]: e for e in clip["events"]}
    assert [e["frame"] for e in clip["events"]] == [100.0, 140.0, 160.0, 220.4]
    assert events["out"]["seconds"] == pytest.approx(220.4 / FPS)
    assert events["out"]["confidence"] == "high"  # two readers agree
    # A record without a look is as good as the records of its match are.
    assert (events["in"]["confidence"], events["in"]["frame_sigma"]) == ("medium", 0.7)
    assert clip["known"]["net"] == [[50.0, pytest.approx(226.4)]]
    assert clip["flights"] == [[100.0, 140.0], [140.0, 160.0], [160.0, 220.4]]


def test_the_known_stretch_ends_where_the_ball_could_not_be_followed() -> None:
    def end(read: Any = None, **more: Any) -> float:
        return float(build(read, **more)["known"]["shot"][0][1])

    short = {(CLIP, "out"): look("bounce", 220.4, seen_until=223)}
    assert end(readings(moments=short)) == 223
    assert end(unlabelable=((224, 300),)) == 223
    assert end(frames=222) == 221
    named = dict(kind="end", first=220, last=221.5, reason="another ball")
    assert end(readings(spans={CLIP: [named]})) == 221.5
    # Inside the play it has to be said why nothing is missing there.
    with pytest.raises(ValueError, match="could not judge 150 to 155"):
        build(unlabelable=((150, 155),))
    dead = dict(kind="other_ball", first=150, last=155)
    read = readings(spans={CLIP: [dead]})
    assert end(read, unlabelable=((150, 155),)) == pytest.approx(226.4)
    with pytest.raises(ValueError, match="nobody looked behind the play"):
        build(readings(moments={}))


def test_a_disagreement_stops_until_it_is_settled() -> None:
    moments = readings().moments | {(CLIP, "in"): look("shot", 141.0)}
    with pytest.raises(ValueError, match="recorded as bounce and read as shot"):
        build(readings(moments=moments))
    rows = [
        dict(id="in", kind="none", frame=None, half_width=None, side=None),
        dict(id=None, kind="net", frame=190.5, half_width=0.6, side=None),
        dict(id=None, kind="none", frame=180.0, half_width=None, side=None),
    ]
    clip = build(readings(moments=moments, settled={CLIP: rows}))
    assert [(e["id"], e["kind"]) for e in clip["events"]] == [
        ("serve", "shot"),
        ("return", "shot"),
        ("new190.5", "net"),
        ("out", "bounce"),
    ]
    assert clip["flights"][1:] == [[160.0, 190.5], [190.5, 220.4]]


def test_a_kink_at_a_known_contact_adds_none() -> None:
    near, far = look("bounce", 141.2), look("net", 185.0) | dict(tag="T2")
    events = build(readings(kinks={CLIP: [near, far]}))["events"]
    assert [e["frame"] for e in events] == [100.0, 140.0, 160.0, 185.0, 220.4]
    assert events[3]["evidence"] == "T2" and events[3]["recorded_as"] is None


def test_the_hitter_is_a_slot_of_cam0_and_has_to_stand_on_that_side() -> None:
    serve, answer = (e for e in build()["events"] if e["kind"] == "shot")
    assert (serve["hitter"], serve["hand"], serve["stroke"]) == (0, "right", "serve")
    assert (answer["hitter"], answer["hand"]) == (3, "both")
    assert answer["hitter_source"] == "ai"
    wrong = readings().hits | {(CLIP, "serve"): Hit("H1", 3, "right")}
    with pytest.raises(ValueError, match="hit from the other side"):
        build(readings(hits=wrong))


def test_after_the_mirror_the_rule_of_the_slots_finds_the_same_hitter() -> None:
    """What a reader of the table does for a mirrored view (``slot_order``)."""
    people = dict(player_track_ids=np.array([1, 0, 3, 2]))
    mirrored = flip_labels(people, players_per_side=2)["player_track_ids"]
    for event in build()["events"]:
        if event["kind"] == "shot":
            there = slot_order(2).index(event["hitter"])
            assert mirrored[there] == people["player_track_ids"][event["hitter"]]
    assert slot_order(1) == (0, 1, 2, 3)


def test_a_bad_stretch_of_the_ball_is_named_and_a_flight_with_drag_is_not() -> None:
    t = np.arange(90) / FPS
    fall = np.exp(-0.3 * t)
    ball = np.c_[3 * t, 30 * (1 - fall) / 0.3 - 11, 1 + 6 * t - 4.905 * t**2]
    assert disorder(native(ball), [[0.0, 89.0]], []) == []
    ball[40:43] += (0, 0.4, 0.1)
    assert disorder(native(ball), [[0.0, 89.0]], [70]) == [
        dict(first=39.0, last=43.0, reason="off the path"),
        dict(first=64.0, last=76.0, reason="kink"),
    ]


def test_every_view_names_its_bridged_frames(tmp_path: Path) -> None:
    class Inputs:
        rows: ClassVar = [
            dict(clip=c, camera=v) for c in ("a", "b") for v in ("cam0", "cam1")
        ]

        def read(self, row: Any) -> Any:
            return dict(half_turn=row["camera"] == "cam1")

    (tmp_path / "teacher").mkdir()
    for camera, bridged in (("cam0", [1, 3]), ("cam1", [])):
        estimated: Any = np.zeros(4, bool)
        estimated[bridged] = True
        np.savez(
            tmp_path / f"teacher/a-{camera}.npz",
            cam0_frame=np.arange(4) * 2.0,
            ball_estimated=estimated,
        )
    found = clocks(cast(AllMatchInputs, Inputs()), tmp_path, "a")
    assert found["cam0"]["ball_estimated"] == [1, 3]
    assert found["cam1"] == dict(
        half_turn=True, cam0_frame=[0, 2, 4, 6], ball_estimated=[]
    )
