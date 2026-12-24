"""Replay motion of points and strokes projected from the saved clip body motion."""

from __future__ import annotations

import json
from base64 import b64decode
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from zlib import decompress

import numpy as np
import pytest
from numpy.typing import NDArray
from sqlalchemy import Engine, delete, select, update

from src.tennis_scene.analytics.body_motion import (
    BodyMotion,
    ClipMotion,
    RestSkeleton,
    compress_blocks,
)
from src.tennis_scene.analytics.db import body_motion as body_motion_db
from src.tennis_scene.analytics.db.models import (
    BallEvent,
    ClipBodyMotion,
    MatchContext,
    ShotPoseSample,
)
from src.tennis_scene.analytics.db.shot_pose import store_shot_pose
from src.tennis_scene.analytics.db.statistics import generate_statistics
from src.tennis_scene.analytics.identity.benchmark import IdentityClip
from src.tennis_scene.analytics.metrics import REVIEWED_SEQUENCE
from src.tennis_scene.analytics.shot_pose import ShotPoseScene
from src.tennis_scene.analytics.statistics_attribution import Row
from src.tennis_scene.analytics.statistics_outcome_gt import OutcomeGtPolicy
from src.tennis_web.backend.motion import (
    player_sides,
    point_end,
    point_motion,
    shot_motions,
)
from src.tennis_web.backend.schemas import EstimationSource, ShotMotionSet
from src.tennis_web.backend.shot_pose import CourtEnd
from src.tennis_web.tests.api_support import approve_for_matches, web_client
from src.tennis_web.tests.test_sequence_api import _prepare_reviewed_sequence
from tests.integration.tennis_scene.analytics.conftest import postgres_db as postgres_db
from tests.support.tennis_scene.analytics_shot_pose import posture_scene

SOURCE = EstimationSource(estimation_mode="strict")
GOLDEN = Path(__file__).with_name("body-motion-block.json")
FPS = 30.0
FRAMES = 120


def _motion(players: int = 4, frames: int = FRAMES) -> BodyMotion:
    """Every value names its slot, frame and channel, so a wrong cut or slot shows."""
    slot, frame = np.meshgrid(np.arange(players), np.arange(frames), indexing="ij")
    code = (1000 * slot + frame).astype(np.int16)
    valid: NDArray[np.bool_] = np.ones((players, frames), np.bool_)
    valid[1, 5] = False
    return BodyMotion(
        root=np.stack([code, -code, code // 2], axis=-1),
        rotations=(code[..., None, None] - np.arange(66).reshape(22, 3)).astype(np.int16),
        valid=valid,
        ball=np.stack([np.arange(frames), -3 * np.arange(frames), np.full(frames, 500)], axis=-1).astype(np.int16),
        ball_valid=np.arange(frames) % 10 != 9,
    )


def _tracks() -> list[Row]:
    return [
        {"slot": slot, "track_id": 10 + slot, "scale": 1 + slot / 10, "joint_offsets_m": [[slot / 100, 0.0, 0.1]] * 22}
        for slot in range(4)
    ]


def _stored(motion: BodyMotion) -> Row:
    return {
        "players": motion.players, "frames": motion.frames, "tracks_json": _tracks(), "payload": compress_blocks([motion]),
    }


def _identity(track: int, start: int, end: int, player: str | None) -> Row:
    return {
        "local_player_id": track, "start_frame": start, "end_frame": end, "global_player_id": player,
        "resolution_status": "resolved" if player is not None else "unresolved",
    }


def _golden_motion() -> BodyMotion:
    rng = np.random.default_rng(11)
    limits = np.iinfo(np.int16)
    rotations = rng.integers(-9000, 9000, (2, 4, 22, 3), np.int16)
    rotations[1, 2:, 21] = [[limits.min, limits.max, -1], [limits.max, limits.min, 0]]
    return BodyMotion(
        rng.integers(-14000, 14000, (2, 4, 3), np.int16), rotations,
        np.array([[True, True, False, True], [True, False, True, True]]),
        rng.integers(-20000, 20000, (4, 3), np.int16), np.array([False, True, True, True]),
    )


def test_the_frontend_decodes_the_same_block() -> None:
    """Both sides read this file: the encoded stream and the values it stands for."""
    motion = _golden_motion()
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert decompress(b64decode(golden["payload"])) == motion.block()
    assert golden["values"] == {
        "root": motion.root.tolist(), "rotations": motion.rotations.tolist(), "valid": motion.valid.tolist(),
        "ball": motion.ball.tolist(), "ballValid": motion.ball_valid.tolist(),
    }
    assert (golden["players"], golden["frames"]) == (motion.players, motion.frames)


def test_a_point_names_who_each_track_shows_and_how_to_turn_it() -> None:
    motion, clip = _motion(), {"clip_id": "video/clip01", "fps": FPS}
    identities = [
        _identity(11, 60, 120, None), _identity(11, 0, 60, "player_02"), _identity(10, 0, 120, "player_01"),
    ]
    end: CourtEnd = (1, "pair_assignment", None)
    stored = _stored(motion)
    stored["tracks_json"][3] |= {"scale": None, "joint_offsets_m": None}
    point = point_motion(
        "p-4", clip, (12, None), stored, identities, end, generation="g", source=SOURCE,
        names={"player_01": "選手甲"}, sides={"player_01": "A", "player_02": "B"},
    )
    assert (point.point_id, point.clip_id, point.start_frame, point.end_frame) == ("p-4", "video/clip01", 12, None)
    assert point.missing_reason is None and point.sequence is not None
    sequence = point.sequence
    assert (sequence.fps, sequence.frames, sequence.half_turn) == (FPS, FRAMES, True)
    assert decompress(b64decode(sequence.payload)) == motion.block()
    # A track that was never placed keeps its slot: the block has a lane for it.
    assert [(track.slot, track.body and track.body.scale) for track in sequence.tracks] == [(0, 1.0), (1, 1.1), (2, 1.2), (3, None)]
    assert sequence.tracks[2].body is not None and sequence.tracks[2].body.joint_offsets == [(0.02, 0.0, 0.1)] * 22
    [person] = sequence.tracks[0].people
    assert (person.start_frame, person.end_frame, person.player_id, person.display_name, person.side) == (
        0, 120, "player_01", "選手甲", "A",
    )
    assert [(person.start_frame, person.player_id, person.side) for person in sequence.tracks[1].people] == [
        (0, "player_02", "B"), (60, None, None),
    ]
    assert sequence.tracks[3].people == []


@pytest.mark.parametrize(
    ("stored", "end", "reason"),
    [
        (False, (1, "pair_assignment", None), "body_motion_requires_extraction"),
        (True, (None, None, "conflicting_team_ends"), "conflicting_team_ends"),
    ],
)
def test_a_point_without_motion_or_a_court_end_names_the_reason(stored: bool, end: CourtEnd, reason: str) -> None:
    point = point_motion(
        "p-4", {"clip_id": "c", "fps": FPS}, (None, None), _stored(_motion()) if stored else None, [], end,
        generation="g", source=SOURCE, names={}, sides={},
    )
    assert point.sequence is None and point.missing_reason == reason


def test_a_point_is_turned_only_when_its_contacts_agree() -> None:
    ends: dict[str, CourtEnd] = {
        "a": (1, "match_sequence", None), "b": (-1, "pair_assignment", None), "x": (None, None, "pair_side_unresolved"),
        "c": (None, None, "conflicting_team_ends"),
    }
    shots: Any = SimpleNamespace(contact_end=ends.__getitem__)

    def end(*names: str) -> CourtEnd:
        point: Any = SimpleNamespace(shots=names)
        found: CourtEnd = point_end(shots, point)
        return found

    assert end("x", "a", "a") == ends["a"]
    assert end("a", "b") == end("a", "c") == (None, None, "conflicting_team_ends")
    assert end("x") == ends["x"]
    assert end() == (None, None, "team_end_unresolved")
    pairs: Any = SimpleNamespace(pairs={
        1: SimpleNamespace(side="A", player_ids=["p1", "p2"]), 2: SimpleNamespace(side="B", player_ids=["p2", "p3"]),
    })
    assert player_sides(pairs) == {"p1": "A", "p2": None, "p3": "B"}


def _shot(event: int, clip: int, slot: int | None, frame: int, reason: str | None = None) -> Row:
    return {
        "ball_event_id": event, "clip_id": clip, "hitter_slot": slot, "frame": frame, "pose_missing_reason": reason,
        "local_track_id": None if slot is None else 10 + slot,
    }


def _fitted(frame: float) -> Row:
    return {"quality_json": {"contact": {
        "fit_missing_reason": None, "time_s": frame / FPS, "position_xyz_m": [0, 0, 1],
    }}}


def _set(rows: list[Row], **changes: Any) -> ShotMotionSet:
    motion = _motion()
    whole = [_identity(10 + slot, 0, FRAMES, f"player_0{slot}") for slot in range(4)]
    values: dict[str, Any] = {
        "clips": {1: {"fps": FPS}, 2: {"fps": FPS}}, "stored": {1: _stored(motion), 2: _stored(motion)},
        "identities": {1: whole, 2: whole}, "geometries": {}, "ends": lambda _: (-1, "pair_assignment", None),
        **changes,
    }
    found: ShotMotionSet = shot_motions(
        rows, values["clips"], values["stored"], values["identities"], values["geometries"], values["ends"],
        player_id="player_01", stroke="forehand", unavailable=None, generation="g", source=SOURCE,
    )
    return found


def _blocks(motions: ShotMotionSet) -> list[BodyMotion]:
    data, blocks, offset = decompress(b64decode(motions.payload)), [], 0
    for shot in motions.shots:
        size = shot.frames * (2 * 69 + 1 + 2 * 3 + 1)
        blocks.append(BodyMotion.from_block(data[offset : offset + size], 1, shot.frames))
        offset += size
    assert offset == len(data)
    return blocks


def test_shot_windows_are_cut_around_the_fitted_contact() -> None:
    rows = [_shot(5, 1, 1, 60), _shot(6, 2, 3, 20), _shot(7, 2, 3, 110)]
    motions = _set(rows, geometries={5: _fitted(61.25)}, ends=lambda row: (1 if row["clip_id"] == 1 else -1, "match_sequence", None))
    assert motions.window_sec == (-1.2, 0.6) and motions.missing_reason_by_shot == {}
    first, early, late = motions.shots
    # 61.25 - 36 = 25.25 and 61.25 + 18 = 79.25: frames 26 to 79.
    assert (first.shot_id, first.start_frame, first.frames) == ("s-5", 26, 54)
    assert first.contact_index == pytest.approx(35.25)
    assert (first.contact_time_source, first.half_turn, first.slot, first.body.scale) == ("fit", True, 1, 1.1)
    # Without a fit the annotated frame is the contact, and the window stops at the clip.
    assert (early.start_frame, early.frames, early.contact_index, early.contact_time_source) == (0, 39, 20.0, "annotation")
    assert (late.start_frame, late.frames, late.contact_index, late.half_turn) == (74, 46, 36.0, False)
    blocks = _blocks(motions)
    whole = _motion()
    for shot, block, slot in zip(motions.shots, blocks, (1, 3, 3), strict=True):
        frames = slice(shot.start_frame, shot.start_frame + shot.frames)
        assert np.array_equal(block.root[0], whole.root[slot, frames])
        assert np.array_equal(block.rotations[0], whole.rotations[slot, frames])
        assert np.array_equal(block.valid[0], whole.valid[slot, frames])
        assert np.array_equal(block.ball, whole.ball[frames])


def test_shots_without_a_drawable_hitter_are_named_and_left_out() -> None:
    swapped = {1: [_identity(11, 0, 50, "player_01"), _identity(11, 50, FRAMES, "player_04")]}
    rows = [_shot(1, 1, None, 60, "hitter_unresolved"), _shot(2, 2, 1, 60), _shot(3, 1, 1, 60), _shot(4, 1, 2, 60)]
    motions = _set(rows, stored={1: _stored(_motion())}, identities=swapped)
    assert motions.missing_reason_by_shot == {
        "s-1": "hitter_unresolved", "s-2": "body_motion_requires_extraction", "s-4": "identity_map_unresolved",
    }
    # Frames before 50 show another person in the same slot.
    [shot] = motions.shots
    assert (shot.shot_id, shot.start_frame, shot.frames) == ("s-3", 50, 29)
    # The fitted contact falls before the hitter's own frames begin.
    early = _set([_shot(3, 1, 1, 51)], identities=swapped, geometries={3: _fitted(48.5)})
    assert early.missing_reason_by_shot == {"s-3": "identity_map_unresolved"} and early.shots == []
    # Slot 2 has a body, but on no frame of the window; slot 3 was never placed in this clip.
    unplaced = _motion()
    unplaced.valid[2, 24:79] = unplaced.valid[3] = False
    stored = _stored(unplaced)
    stored["tracks_json"][3] |= {"scale": None, "joint_offsets_m": None}
    absent = _set([_shot(4, 1, 2, 60), _shot(5, 1, 2, 62), _shot(6, 1, 3, 60)], stored={1: stored})
    assert absent.missing_reason_by_shot == {"s-4": "body_not_placed", "s-6": "body_not_placed"}
    assert [shot.shot_id for shot in absent.shots] == ["s-5"]
    held = _set([_shot(3, 1, 1, 60)], ends=lambda _: (None, None, "conflicting_team_ends"))
    assert held.missing_reason_by_shot == {"s-3": "conflicting_team_ends"} and decompress(b64decode(held.payload)) == b""
    with pytest.raises(ValueError, match="different tracks"):
        _set([{**_shot(3, 1, 1, 60), "local_track_id": 12}])


@pytest.mark.integration
@pytest.mark.postgres
def test_saved_motion_is_served_only_within_an_authorized_match(
    postgres_db: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, observed, _, gt_sha = _prepare_reviewed_sequence(postgres_db, tmp_path, monkeypatch)
    [clip] = observed.release.clips
    frames, fps = clip.clip.num_frames, clip.clip.fps
    monkeypatch.setattr(ShotPoseScene, "read", staticmethod(
        lambda _: posture_scene(frames=frames, fps=fps, tracks=(1, 2, 3, 4), registry=("a1", "a2", "b3", "b4")),
    ))
    policy = OutcomeGtPolicy(gt_sha, ("human_reviewed",), "high")
    report = generate_statistics(postgres_db, mode=REVIEWED_SEQUENCE, outcome_gt=policy, **source)
    owner, match_id = source["owner_team_id"], source["match_context_id"]
    pins = {"owner_team_id": owner, "manifest_sha256": source["manifest_sha256"]}
    store_shot_pose(postgres_db, tmp_path, match_context_id=match_id, outcome_gt=policy, **pins)

    motion = _motion(frames=frames)
    tracks = [{**track, "track_id": track["slot"] + 1} for track in _tracks()]
    model = tmp_path / "model.npz"
    model.write_bytes(b"model")
    monkeypatch.setattr(RestSkeleton, "read", staticmethod(lambda _: None))
    monkeypatch.setattr(body_motion_db, "read_clip_body_motion", lambda *_: ClipMotion(motion, tracks))
    # The fixture's identity release stands in for its files, as in the shot pose test.
    monkeypatch.setattr(IdentityClip, "validate_ingest", lambda *_: None)
    with postgres_db.connect() as connection:
        ingest_run_id = connection.scalar(select(MatchContext.ingest_run_id).where(MatchContext.id == match_id))
    args: dict[str, Any] = {"ingest_run_id": ingest_run_id, "body_model": model, **pins}

    url = f"/v0/matches/m-{match_id}"
    with web_client(postgres_db) as (client, schema):
        assert client.get(f"{url}/shot-motions", params={"playerId": "a1", "stroke": "serve_overhead"}).status_code == 401
        approve_for_matches(client, postgres_db, schema, [match_id])
        [point] = client.get(url).raise_for_status().json()["points"]
        path = f"{url}/points/{point['id']}/motion"
        empty = client.get(path).raise_for_status().json()
        assert empty["sequence"] is None and empty["missingReason"] == "body_motion_requires_extraction"

        receipt = body_motion_db.store_body_motion(postgres_db, tmp_path, **args)
        assert (receipt["clips"], receipt["stored"], receipt["frames"]) == (1, 1, frames)
        assert body_motion_db.store_body_motion(postgres_db, tmp_path, **args)["stored"] == 0

        # Motion is not a metric input: the saved generation stays current.
        served = client.get(path).raise_for_status().json()
        assert served["generation"] == report["generation"] and served["motionVersion"] == "body_motion.v1"
        # This match registers no court-end input, so nothing says which way to turn the motion.
        assert served["missingReason"] == "court_end_input_unregistered" and served["sequence"] is None
        shots = client.get(f"{url}/shot-motions", params={"playerId": "a1", "stroke": "serve_overhead"}).raise_for_status().json()
        assert shots["generation"] == report["generation"] and shots["shots"] == []
        assert list(shots["missingReasonByShot"].values()) == ["court_end_input_unregistered"]
        # No such stroke is an empty answer; no pose samples at all is a named one.
        volleys = client.get(f"{url}/shot-motions", params={"playerId": "a1", "stroke": "volley_forehand"}).raise_for_status().json()
        assert (volleys["shots"], volleys["missingReasonByShot"], volleys["unavailableReason"]) == ([], {}, None)
        assert client.get(f"{url}/shot-motions", params={"playerId": "a1"}).status_code == 422
        for missing in ("p-999999", "p-0", "held-clip-9"):
            assert client.get(f"{url}/points/{missing}/motion").status_code == 404
        with postgres_db.begin() as connection:
            connection.execute(delete(ShotPoseSample))
        serves = f"{url}/shot-motions?playerId=a1&stroke=serve_overhead"
        unposed = client.get(serves).raise_for_status().json()
        assert unposed["unavailableReason"] == "shot_pose_requires_extraction" and unposed["shots"] == []
        with postgres_db.begin() as connection:
            connection.execute(update(BallEvent).values(status="probable"))
        for route in (path, serves):
            stale = client.get(route)
            assert (stale.status_code, stale.json()) == (409, {"detail": "metrics_stale"})
        approve_for_matches(client, postgres_db, schema, [], subject="outsider")
        assert client.get(path).status_code == client.get(serves).status_code == 404

    with postgres_db.begin() as connection:
        connection.execute(update(ClipBodyMotion).values(motion_sha256="0" * 64))
    with pytest.raises(ValueError, match="disagrees"):
        body_motion_db.store_body_motion(postgres_db, tmp_path, **args)
