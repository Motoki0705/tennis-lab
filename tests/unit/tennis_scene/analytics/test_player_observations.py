from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tennis_scene.analytics.hitter import HitterScene
from src.tennis_scene.analytics.identity.pairs import (
    IdentitySpan,
    sidecar_identity_spans,
)
from src.tennis_scene.analytics.ingest.v4_reader import V4Clip, V4Event
from src.tennis_scene.analytics.player_observations.__main__ import main
from src.tennis_scene.analytics.player_observations.audit import (
    _field_metrics,
    _rule_metrics,
    audit_condition,
)
from src.tennis_scene.analytics.player_observations.candidates import (
    Record,
    point_candidates,
)
from src.tennis_scene.analytics.player_observations.inputs import (
    FrozenInputs,
    FrozenWindow,
)
from src.tennis_scene.analytics.player_observations.reference import (
    ROSTER,
    PointReference,
    ScoreReference,
    Values,
    replay_scores,
)
from src.tennis_scene.ball_events.observations import PlayerEvidence
from src.tennis_scene.generate_dataset.manifest import ClipManifest
from src.tennis_scene.player_identity.sidecars import PlayerIdentitySidecars
from src.utils.tennis_match import InitialCondition, MatchSetup
from src.utils.tennis_rules import ScoringRules
from src.utils.tennis_scoring import CourtEnd, ScoreCount

TEAMS = {gid: team for team, players in ROSTER.items() for gid in players}
CLIP_ID = "video_000/clip_000"
TRACKS = [41, 11, 22, 35]
GIDS = ("player_02", "player_04", "player_01", "player_03")
FRAMES = 31
FPS = 20.0


def _event(
    key: str, frame: int, kind: str, subtype: str, *, in_point: bool = True
) -> V4Event:
    return V4Event(
        key,
        frame,
        kind,
        subtype,
        "certain",
        1,
        -1,
        True,
        in_point,
        None,
        {"player_hint": "near", "score_before": [0, 0]},
    )


def _window(*, end: CourtEnd = 1, server_x: float = -3) -> FrozenWindow:
    roots = np.array(
        [
            (server_x, end * 10, 0.9),
            (3.5, end * 4, 0.9),
            (2.5, -end * 8, 0.9),
            (-5, -end * 3, 0.9),
        ],
        dtype=np.float32,
    )
    position = np.broadcast_to(roots[:, None, None, :], (4, FRAMES, 3, 3)).copy()
    position[:, :, 1] += (0.3, 0, 0.9)
    position[:, :, 2] += (0.5, 0, 0.3)
    ball: NDArray[np.float32] = np.zeros((FRAMES, 3), dtype=np.float32)
    ball_valid: NDArray[np.bool_] = np.zeros(FRAMES, dtype=np.bool_)
    for frame, player in [(5, 0), (14, 0), (23, 2)]:
        ball[frame - 1 : frame + 2] = position[player, frame, 1]
        ball_valid[frame - 1 : frame + 2] = True
    players = PlayerEvidence(
        position,
        np.ones((4, FRAMES, 3), dtype=np.bool_),
        np.array(TRACKS, dtype=np.int32),
    )
    scene = HitterScene(ball, ball_valid, players, FPS)
    events = (
        _event("s1", 5, "shot", "serve_overhead"),
        _event("let", 9, "net", "service_let"),
        _event("dead", 11, "bounce", "bounce", in_point=False),
        _event("s2", 14, "shot", "serve_overhead"),
        _event("bounce", 19, "bounce", "bounce"),
        _event("r", 23, "shot", "groundstroke_forehand"),
    )
    clip = ClipManifest(
        Path("."),
        "meiji_4cam",
        CLIP_ID,
        "video_000",
        "clip_000",
        FPS,
        FRAMES,
        1920,
        1080,
        (),
        (),
        (),
    )
    timeline = V4Clip(
        clip, "test", 4.5, 6.05, events, np.ones(FRAMES, dtype=np.bool_), {}
    )
    spans = [
        IdentitySpan(
            p,
            track,
            0,
            FRAMES,
            gid,
            {"identity_status": "accepted", "reason": "test_link"},
        )
        for p, (track, gid) in enumerate(zip(TRACKS, GIDS, strict=True))
    ]
    return FrozenWindow(
        timeline, scene, spans, np.ones((4, FRAMES), dtype=np.bool_), {"clip": "pin"}
    )


@pytest.mark.parametrize(("end", "court"), [(1, "right"), (-1, "left")])
def test_json_hands_off_contact_roster_and_return_evidence(
    end: CourtEnd, court: str
) -> None:
    point = json.loads(
        json.dumps(
            point_candidates(_window(end=end), TEAMS, automatic=False), allow_nan=False
        )
    )
    first, second = point["attempts"]
    assert (point["clip_id"], point["point_key"], point["source_start_sec"]) == (
        CLIP_ID,
        "point",
        4.5,
    )
    assert [
        (row["observed_attempt_index"], row["source_event_id"], row["frame"])
        for row in point["attempts"]
    ] == [
        (0, "s1", 5),
        (1, "s2", 14),
    ]
    assert first["link_reason"] == "service_let" and first["return_event_id"] is None
    assert (second["bounce_event_id"], second["return_event_id"]) == ("bounce", "r")
    fields = point["observations"]
    for field, expected in {
        "server_player": "player_02",
        "server_team": "A",
        "serve_end": end,
        "service_court": court,
        "receiver": "player_01",
        "team_a_end": end,
        "team_b_end": -end,
    }.items():
        assert fields[field]["status"] == "resolved"
        [value] = fields[field]["candidates"]
        assert value["value"] == expected and 0 < value["confidence"] <= 1
        all_evidence = first["evidence"] | second["evidence"]
        assert all(key in all_evidence for key in value["evidence"])
    contact = first["evidence"]["s1:server:0"]
    assert contact["player_track_id"] == 41
    assert (contact["contact"]["frame"], contact["contact"]["landmark"]) == (
        5,
        "left_wrist",
    )
    assert contact["root_xyz_m"] == pytest.approx([-3, end * 10, 0.9])


def test_score_and_visual_side_hints_cannot_change_candidates() -> None:
    original = _window()
    poisoned = replace(
        original,
        timeline=replace(
            original.timeline,
            events=tuple(
                replace(
                    e,
                    court_side=1,
                    evidence={"winner": "B", "first_server": "B", "before": [6, 5]},
                )
                for e in original.timeline.events
            ),
            provenance={"reference_score": {"winner": "B", "ends": [-1, 1]}},
        ),
    )
    assert point_candidates(original, TEAMS, automatic=False) == point_candidates(
        poisoned, TEAMS, automatic=False
    )


def test_generate_rejects_evaluation_arguments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        FrozenInputs, "read", lambda *_: pytest.fail("benchmark loaded")
    )
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "--benchmark",
                str(tmp_path),
                "--manifest-sha256",
                "0" * 64,
                "generate",
                "--identity",
                "gt_id",
                "--opening-a-end",
                "1",
                "--projects",
                str(tmp_path / "projects.json"),
            ]
        )
    assert exc.value.code == 2
    assert "unrecognized arguments: --projects" in capsys.readouterr().err


def test_generation_validates_benchmark_kind_before_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    not_a_directory = tmp_path / "manifest.json"
    not_a_directory.touch()
    monkeypatch.setattr(
        FrozenInputs, "read", lambda *_: pytest.fail("benchmark loaded")
    )
    assert (
        main(
            [
                "--benchmark",
                str(not_a_directory),
                "--manifest-sha256",
                "0" * 64,
                "generate",
                "--identity",
                "gt_id",
                "--opening-a-end",
                "1",
            ]
        )
        == 1
    )
    result = capsys.readouterr()
    assert "benchmark must be an existing directory" in result.err
    assert result.out == ""


def test_unresolved_nearest_track_keeps_geometry_and_masks_its_identity() -> None:
    original = _window()
    unknown = replace(
        original.identities[0],
        global_id=None,
        evidence={
            "identity_status": "unresolved",
            "reason": "unverified_observed_frames",
        },
    )
    point = point_candidates(
        replace(original, identities=[unknown, *original.identities[1:]]),
        TEAMS,
        automatic=False,
    )
    attempt = point["attempts"][0]
    fields = attempt["observations"]
    assert (
        fields["server_player"]["candidates"]
        == fields["server_team"]["candidates"]
        == []
    )
    assert fields["server_player"]["status"] == "missing"
    assert fields["serve_end"]["candidates"][0]["value"] == 1
    assert fields["service_court"]["candidates"][0]["value"] == "right"
    assert fields["team_a_end"]["reasons"] == ["global_identity_unresolved"]
    assert attempt["evidence"]["s1:server:0"]["global_player_id"] is None
    assert point["identity_issues"][0]["placed_rows"] == FRAMES


def test_mixed_sidecar_intervals_hold_a_contact_spanning_an_id_change() -> None:
    original = _window()
    rows = [
        {
            "local_player_index": p,
            "player_track_id": track,
            "status": "accepted",
            "global_player_id": gid,
            "purity": "pure",
            "reason": "accepted",
            "frame_intervals": [],
        }
        for p, (track, gid) in enumerate(zip(TRACKS, GIDS, strict=True))
    ]
    rows[0].update(
        status="mixed_track",
        global_player_id=None,
        purity="mixed",
        frame_intervals=[
            {"start_frame": 0, "end_frame": 6, "global_player_id": "player_02"},
            {"start_frame": 8, "end_frame": 12, "global_player_id": "player_04"},
            {"start_frame": 12, "end_frame": FRAMES, "global_player_id": "player_02"},
        ],
    )
    sidecar = PlayerIdentitySidecars(
        {"registry_ids": list(GIDS)}, {}, "pin", {CLIP_ID: rows}
    )
    identities = sidecar_identity_spans(CLIP_ID, FRAMES, TRACKS, sidecar)
    assert [
        (s.start, s.end, s.global_id) for s in identities if s.local_index == 0
    ] == [
        (0, 6, "player_02"),
        (6, 8, None),
        (8, 12, "player_04"),
        (12, 31, "player_02"),
    ]
    first, second = point_candidates(
        replace(original, identities=identities), TEAMS, automatic=False
    )["attempts"]
    assert (
        "contact_crosses_identity_interval"
        in first["observations"]["server_player"]["reasons"]
    )
    assert first["observations"]["server_player"]["candidates"] == []
    assert (
        second["observations"]["server_player"]["candidates"][0]["value"] == "player_02"
    )
    with pytest.raises(ValueError, match="differs from observed track IDs"):
        sidecar_identity_spans(CLIP_ID, FRAMES, list(reversed(TRACKS)), sidecar)


def test_possible_relink_keeps_earlier_id_and_marks_later_candidate() -> None:
    window = _window()
    players = window.scene.players
    players.positions[1, :, 0] = players.positions[0, :, 0] + (0.5, 0.2, 0)
    players.valid[1, 10:13, 0] = False
    point = point_candidates(window, TEAMS, automatic=True)
    early, late = (
        attempt["observations"]["server_player"] for attempt in point["attempts"]
    )
    assert early["status"] == "resolved"
    assert late["status"] == "ambiguous"
    assert late["candidates"][0]["value"] == "player_02"
    assert "possible_track_relink" in late["reasons"]
    [before, after] = point["possible_track_relinks"]
    assert (before["sample_frame"], after["sample_frame"]) == (9, 13)
    assert before["gap_frames"] == [10, 13]


def _resolved(value: str | int) -> dict[str, object]:
    return {"status": "resolved", "candidates": [{"value": value}]}


def test_c12_replay_checks_legal_partner_order_across_points() -> None:
    setup = MatchSetup(
        ScoringRules.soft_tennis(9),
        "doubles",
        (InitialCondition(ScoreCount(), "A", 1),),
    )
    scores = [
        ScoreReference("p0", ScoreCount(), ScoreCount(points=(1, 0)), "A", "A"),
        ScoreReference(
            "p1", ScoreCount(points=(1, 0)), ScoreCount(points=(2, 0)), "A", "A"
        ),
        ScoreReference(
            "p2", ScoreCount(points=(2, 0)), ScoreCount(points=(3, 0)), "A", "A"
        ),
        ScoreReference(
            "p3", ScoreCount(points=(3, 0)), ScoreCount(games=(1, 0)), "A", "A"
        ),
        ScoreReference(
            "p4",
            ScoreCount(games=(1, 0)),
            ScoreCount(games=(1, 0), points=(0, 1)),
            "B",
            "B",
        ),
    ]
    legal = replay_scores(setup, scores)
    assert [legal[s.clip_id][0].context.service_court for s in scores] == [
        "right",
        "left",
        "right",
        "left",
        "right",
    ]
    assert [legal[s.clip_id][0].state.end_for("A") for s in scores] == [1, 1, 1, 1, -1]
    assert legal["p4"][0].context.court_end == 1
    same_player = [
        (
            {"clip_id": key},
            PointReference({}, {}, legal[key], "test"),
            {"server_player": _resolved("player_02")},
        )
        for key in ("p0", "p1", "p2")
    ]
    ids = {gid: gid for gid in GIDS}
    wrong = _rule_metrics(same_player, ids, {"server_player"})
    assert wrong["compatible_rows"] == 3 and wrong["games_with_consistent_order"] == 0
    same_player[-1][2]["server_player"] = _resolved("player_04")
    assert (
        _rule_metrics(same_player, ids, {"server_player"})[
            "games_with_consistent_order"
        ]
        == 1
    )
    with pytest.raises(ValueError, match="conflicts with C12"):
        replay_scores(setup, [replace(scores[0], server="B")])


def test_audit_distinguishes_reference_gaps_ambiguity_and_wrong_ends() -> None:
    rows: list[tuple[Record, Values, Record]] = [
        ({"clip_id": "a"}, {"serve_end": 1}, {"serve_end": _resolved(-1)}),
        (
            {"clip_id": "b"},
            {"serve_end": 1},
            {
                "serve_end": {
                    "status": "ambiguous",
                    "candidates": [{"value": 1}, {"value": -1}],
                }
            },
        ),
        ({"clip_id": "c"}, {"serve_end": None}, {"serve_end": _resolved(1)}),
    ]
    metrics = _field_metrics(rows, "serve_end", {})
    assert metrics["resolution_rate"] == pytest.approx(2 / 3)
    assert metrics["coverage"] == 0.5 and metrics["accuracy_decided"] == 0
    assert metrics["candidate_reference_inclusion"] == 0.5
    assert metrics["errors"] == [
        {"clip_id": "a", "expected": 1, "observed": -1, "kind": "reversed_end"}
    ]


def test_an_absent_attempt_remains_in_the_reference_denominator() -> None:
    window = _window()
    point = point_candidates(window, TEAMS, automatic=False)
    point["attempts"] = point["attempts"][:1]
    setup = MatchSetup(
        ScoringRules.soft_tennis(9),
        "doubles",
        (InitialCondition(ScoreCount(), "A", 1),),
    )
    legal = replay_scores(
        setup,
        [
            ScoreReference(CLIP_ID, ScoreCount(), ScoreCount(points=(1, 0)), "A", "A"),
        ],
    )
    reference = PointReference(
        {"serve_end": 1},
        {"s1": {"serve_end": 1}, "s2": {"serve_end": 1}},
        legal[CLIP_ID],
        "test",
    )
    audit = audit_condition(
        {"points": [point]}, {CLIP_ID: reference}, {gid: gid for gid in GIDS}
    )
    metrics = audit["observation_metrics"]["attempt/all"]["serve_end"]
    assert (metrics["correct"], metrics["reference_count"], metrics["coverage"]) == (
        1,
        2,
        0.5,
    )
    assert audit["attempt_reference_join"]["reference_attempts_missing"] == 1
