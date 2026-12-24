"""Contacts, points and toss windows from a ball path whose contacts are known."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.tasks.mono_scene_fm.multiview import propose
from src.tasks.mono_scene_fm.multiview.events import (
    FPS,
    GRAVITY,
    Array,
    Contact,
    Kind,
    Mask,
    contacts,
)
from src.tasks.mono_scene_fm.multiview.rally import (
    Check,
    Doubt,
    Point,
    follow,
    serve_order,
)
from src.tasks.mono_scene_fm.multiview.toss import find_toss
from src.tennis_scene.analytics.ingest.input_files import file_sha256

RELEASE = 20.0
# Frame and place of every contact. The server stands at +Y, left of the centre.
PATH: tuple[tuple[Kind, float, tuple[float, float, float]], ...] = (
    ("serve", 84.3, (0.4, 11.7, 2.6)),
    ("bounce", 116.6, (-2.0, -5.0, 0.03)),
    ("shot", 146.2, (-2.9, -12.0, 1.0)),
    ("bounce", 205.7, (1.0, 8.0, 0.03)),
    ("shot", 239.1, (1.5, 12.5, 1.0)),
    ("net", 275.4, (0.5, 0.05, 0.7)),
    ("bounce", 298.0, (0.5, 0.5, 0.03)),
    ("bounce", 325.0, (0.5, 1.0, 0.03)),
)
FRAMES = 320


def rally() -> Array:
    """The hand lifts the ball at 2.5 m/s, then free flights join the contacts."""
    frame: Array = np.arange(FRAMES, dtype=float)
    release = np.array([0.3, 11.9, 1.7])
    held = release + np.outer(np.minimum(frame - RELEASE, 0) / FPS, [0, 0, 2.5])
    path: Array = held.copy()
    stops = [(RELEASE, release), *((f, np.array(p)) for _, f, p in PATH)]
    for (start, a), (stop, b) in zip(stops, stops[1:], strict=False):
        inside = (frame >= start) & (frame < stop)
        t, whole = (frame[inside] - start) / FPS, (stop - start) / FPS
        speed = (b - a) / whole - GRAVITY * whole / 2
        path[inside] = a + np.outer(t, speed) + np.outer(t**2, GRAVITY) / 2
    return path


@pytest.fixture(scope="module")
def seen() -> tuple[Array, Mask]:
    """1 cm of noise, a false point in mid-flight and a return that is not seen."""
    path = rally() + np.random.default_rng(0).normal(0, 0.01, (FRAMES, 3))
    path[170] += (0.4, 1.0, 0.6)
    valid: Mask = np.ones(FRAMES, bool)
    valid[143:151] = False
    path[~valid] = 0  # as in the published version
    return path, valid


def test_contacts_are_timed_where_the_flights_meet(
    seen: tuple[Array, Mask],
) -> None:
    found = contacts(*seen)
    assert [c.kind for c in found] == [k for k, f, _ in PATH if f < FRAMES]
    for contact, (_, frame, place) in zip(found, PATH, strict=False):
        assert contact.low - 1 <= frame <= contact.high + 1
        assert abs(contact.frame - frame) <= 1.5
        np.testing.assert_allclose(contact.position, place, atol=0.3)
    assert [c.sharp for c in found] == [True, True, False, True, True, True, True]


def test_point_ends_at_the_net(seen: tuple[Array, Mask]) -> None:
    steps, (point,) = follow(contacts(*seen), *seen, half_width=4.1, box_half_width=4.1)
    assert (point.end, point.fault, point.checks) == ("net", False, ())
    assert abs(point.end_frame - 275.4) <= 1.5
    assert [s.point for s in steps] == [0] * 6 + [None]


def test_lost_ball_ends_where_it_would_land(
    seen: tuple[Array, Mask],
) -> None:
    path, valid = seen[0], seen[1].copy()
    valid[195:] = False  # 11 frames before the ball lands
    _, (point,) = follow(
        contacts(path, valid), path, valid, half_width=4.1, box_half_width=4.1
    )
    assert point.last.kind == "shot"
    assert point.end == "landing"
    assert abs(point.end_frame - 205.7) <= 2
    assert [c.reason for c in point.checks] == ["end_unseen"]


@pytest.mark.parametrize("start, unseen", [(0, 0), (0, 35), (30, 0)])
def test_toss_is_where_the_flight_passes_the_release_height(
    seen: tuple[Array, Mask], start: int, unseen: int
) -> None:
    """Also when the video, or the visible ball, starts after the release."""
    path, valid = seen[0][start:], seen[1][start:].copy()
    valid[:unseen] = False
    toss = find_toss(path, valid, contacts(path, valid)[0])
    assert toss is not None
    assert abs(toss.release - (RELEASE - start)) <= 1.5


def test_toss_needs_a_flight(seen: tuple[Array, Mask]) -> None:
    path, valid = seen[0], seen[1].copy()
    serve = contacts(path, valid)[0]
    valid[:65] = False
    assert find_toss(path, valid, serve) is None


def at(kind: Kind, frame: int, x: float, y: float, z: float = 0.0) -> Contact:
    return Contact(kind, frame, frame, frame, (x, y, z), (0, 0, 0), (0, 0, 0))


SERVE = at("serve", 100, 0.4, 11.7, 2.6)
IN = at("bounce", 130, -2, -5)
RETURN = at("shot", 160, -2.5, -12, 1)
DEEP = at("bounce", 220, 1, 8)
REPLY = at("shot", 250, 1, 12, 1)
CLOSE = at("bounce", 130, -2, -6.45)


@pytest.mark.parametrize(
    "rest, end, frame, fault, checks",
    [
        ([at("bounce", 130, -2, -7.5), RETURN, DEEP], "out", 130, True, []),
        ([at("bounce", 130, 2, -5), RETURN, DEEP], "out", 130, True, []),
        ([at("net", 120, 0, 0, 0.5), at("bounce", 140, 0, 0.4)], "net", 120, True, []),
        ([IN, at("bounce", 170, -3, -11)], "second_bounce", 170, False, []),
        ([IN], "unreturned", 130, False, []),
        ([IN, RETURN, at("bounce", 220, 4.5, 8), REPLY], "out", 220, False, []),
        ([IN, RETURN, at("bounce", 200, -1, -4)], "own_side", 200, False, ["own_side"]),
        # One player may return a fault; only a rally shows that the ball was in.
        ([CLOSE, RETURN, DEEP], "out", 130, True, ["line"]),
        ([CLOSE, RETURN, DEEP, REPLY, at("net", 280, 0, 0)], "net", 280, False, []),
    ],
)
def test_point_follows_the_rules(
    rest: list[Contact],
    end: str,
    frame: int,
    fault: bool,
    checks: list[Doubt],
) -> None:
    path: Array = np.zeros((400, 3))
    valid: Mask = np.ones(400, bool)
    steps, (point,) = follow(
        [SERVE, *rest], path, valid, half_width=4.115, box_half_width=4.115
    )
    assert (point.end, point.end_frame, point.fault) == (end, frame, fault)
    assert [c.reason for c in point.checks] == checks
    assert [s.contact.frame <= frame for s in steps] == [
        s.point is not None for s in steps
    ]


def test_net_cord_continues_the_point() -> None:
    cord = at("net", 190, 0, 0, 0.95)
    path: Array = np.zeros((400, 3))
    valid: Mask = np.ones(400, bool)
    _, (point,) = follow(
        [SERVE, IN, RETURN, cord, DEEP, REPLY, at("bounce", 300, 0, -13)],
        path,
        valid,
        half_width=4.115,
        box_half_width=4.115,
    )
    assert (point.end, point.end_frame, point.checks) == ("out", 300, ())


def served(box: int, fault: bool, shots: int = 1, close: bool = False) -> Point:
    serve = at("serve", 100, 0.4 * box, 11.7, 2.6)
    checks = (Check("line", CLOSE),) if close else ()
    return Point(serve, IN, "out", 130, fault, shots, checks)


@pytest.mark.parametrize(
    "points, attempts, wrong, reasons",
    [
        # Fault, second serve, next point; then a double fault.
        (
            [(1, True), (1, False), (-1, True), (-1, True), (1, False)],
            [1, 2, 1, 2, 1],
            [],
            [],
        ),
        # A second serve from the same box confirms a close fault.
        ([(1, True, 1, True), (1, False)], [1, 2], [], []),
        # It says nothing about a close second serve.
        ([(1, True), (1, True, 1, True), (-1, False)], [1, 2, 1], [], ["line"]),
        # Same box after a good serve: a let, unless they played on.
        ([(1, False, 2), (1, False)], [1, 1], [0], ["order"]),
        ([(1, False, 9), (1, False)], [1, 1], [0], []),
        # The second serve is missing.
        ([(1, True), (-1, False)], [1, 1], [0], ["order"]),
    ],
)
def test_next_serves_check_the_calls(
    points: list[tuple], attempts: list[int], wrong: list[int], reasons: list[str]
) -> None:
    ordered, mismatch = serve_order([served(*p) for p in points])
    assert [p.attempt for p in ordered] == attempts
    assert mismatch == wrong
    assert [c.reason for p in ordered for c in p.checks] == reasons


@pytest.fixture
def version(tmp_path: Path, seen: tuple[Array, Mask]) -> Path:
    """Two clips; the second loses the serve. cam1 is 3.4 frames ahead of cam0."""
    path, valid = seen
    rows = []
    for index in range(2):
        own = valid & (np.arange(FRAMES) > 100 * index)
        view = np.add.outer([0.0, 3.4, -2.0], np.arange(FRAMES))
        file = tmp_path / f"{index}.npz"
        np.savez(
            file,
            ball_3d=path[None],
            valid=own[None],
            observed=np.stack([own, own, own & False])[None],
            view_frame=view[None],
        )
        rows.append(
            dict(
                clip=f"video_000/clip_{index}", file=file.name, sha256=file_sha256(file)
            )
        )
    centres = dict(cam0=(8.7, -18.6, 2.8), cam1=(-6.9, -18.6, 2.9), cam2=(0, 18.7, 2.7))
    camera = {
        k: dict(K=np.diag([1000.0, 1000, 1]).tolist(), center=c)
        for k, c in centres.items()
    }
    (tmp_path / "manifest.json").write_text(json.dumps(dict(clips=rows)))
    (tmp_path / "calibration.json").write_text(json.dumps(dict(video_000=camera)))
    return tmp_path


def test_proposal_lists_what_a_person_must_see(version: Path) -> None:
    result = propose.propose(version)
    assert [e["clip"] for e in result["excluded"]] == ["video_000/clip_1"]
    (row,) = result["points"]
    assert abs(row["release"]["frame"] - RELEASE) <= 1.5
    inside = [e["frame"] for e in result["events"][row["clip"]] if e["in_point"]]
    assert (inside[0], inside[-1]) == (row["serve_frame"], row["end_frame"])
    (item,) = result["review"]  # the end is clear, so only the toss
    # cam2 is the closest and does not see the ball.
    assert (item["kind"], item["camera"]) == ("release", "cam1")
    low, high = item["window"]
    assert low <= RELEASE <= high
    assert item["camera_frames"]["cam1"] == [low + 3, high + 4]


def test_changed_ball_version_is_refused(version: Path) -> None:
    with (version / "0.npz").open("ab") as file:
        file.write(b"x")
    with pytest.raises(ValueError, match="manifest"):
        propose.propose(version)
