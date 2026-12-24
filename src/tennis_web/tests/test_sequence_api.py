from __future__ import annotations

import json
import sys
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from sqlalchemy import Engine, delete, select, update

from scripts.tennis_web import verify_match
from src.tennis_scene.analytics.__main__ import main
from src.tennis_scene.analytics.db import outcome_gt, sequence_outcomes
from src.tennis_scene.analytics.db.models import (
    Clip,
    MetricSnapshot,
    PlayerPositionSample,
)
from src.tennis_scene.analytics.db.positioning import store_positioning
from src.tennis_scene.analytics.db.statistics import (
    generate_statistics,
    statistics_evidence,
)
from src.tennis_scene.analytics.export import export_records, json_export_bytes
from src.tennis_scene.analytics.hitter import DEFAULT_THRESHOLDS
from src.tennis_scene.analytics.identity.benchmark import (
    IdentityBenchmark,
    IdentityClip,
)
from src.tennis_scene.analytics.identity.pairs import (
    ASSIGNMENT_VERSION,
    MAPPING_VERSION,
    pair_key,
)
from src.tennis_scene.analytics.ingest.input_files import FileRef
from src.tennis_scene.analytics.ingest.score_adapter import read_scores
from src.tennis_scene.analytics.ingest.sequence_store import (
    SequenceComparison,
    persist_annotated_sequence,
)
from src.tennis_scene.analytics.metrics import ANNOTATED_SEQUENCE, REVIEWED_SEQUENCE
from src.tennis_scene.analytics.player_observations.candidates import SCHEMA
from src.tennis_scene.analytics.point_outcome.sequence.evaluation import (
    ReferencePoint,
    References,
)
from src.tennis_scene.analytics.point_outcome.sequence.match import MatchObservations
from src.tennis_scene.analytics.point_outcome.sequence.observations import (
    annotation_events,
)
from src.tennis_scene.analytics.point_outcome.sequence.opening import first_server_as_a
from src.tennis_scene.analytics.point_outcome.sequence.player_evidence import (
    PlayerEvidence,
)
from src.tennis_scene.analytics.point_outcome.sequence.projection import (
    ESTIMATOR,
    project_sequence,
)
from src.tennis_scene.analytics.statistics_attribution import Row
from src.tennis_scene.analytics.statistics_outcome_gt import OutcomeGtPolicy
from src.tennis_web.backend.admin.__main__ import main as web_admin
from src.tennis_web.backend.app import create_app
from src.tennis_web.tests.api_support import (
    SECRET,
    approve_for_matches,
    sign_in,
    token,
    web_client,
)
from src.utils.tennis_scoring import ScoreCount
from tests.integration.tennis_scene.analytics.conftest import postgres_db as postgres_db
from tests.integration.tennis_scene.analytics.test_postgres import _access_rows, _insert
from tests.integration.tennis_scene.analytics.test_sequence_postgres import (
    _observations,
    _scoped_identity,
)
from tests.support.tennis_scene.analytics_ingest import (
    IngestFixture,
    digest,
    make_ingest_fixture,
    read_fixture_annotation,
    write_fixture_annotation,
    write_json,
)
from tests.support.tennis_scene.analytics_outcome_gt import (
    outcome_gt_document,
    write_match_outcome_fixture,
)

pytestmark = [pytest.mark.integration, pytest.mark.postgres]


def _scene_archive(path: Path, frames: int, fps: float) -> FileRef:
    roots = np.broadcast_to(
        np.array([[1, 2, 1], [2, 8, 1], [3, -13, 1], [-4, -3, 1]], dtype=np.float32)[:, None],
        (4, frames, 3),
    )
    np.savez(
        path, num_frames=frames, fps=fps, player_position=roots,
        player_track_ids=np.array([1, 2, 3, 4], dtype=np.int32),
        player_observed=np.ones((4, frames), dtype=np.bool_),
        player_valid=np.ones((4, frames), dtype=np.bool_),
        player_rejection_code=np.zeros((4, frames), dtype=np.uint8),
    )
    return FileRef(path, digest(path))


def _prepare_reviewed_sequence(
    postgres_db: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    *, ambiguous: bool = False, server_conflict: bool = False,
) -> tuple[Row, MatchObservations, IngestFixture, str]:
    assert main(["db", "upgrade"]) == 0
    observed = _observations(tmp_path, clip_name="clip_009")
    manifest = tmp_path / "manifest.json"
    write_json(manifest, {"benchmark_id": observed.release.benchmark_id})
    benchmark_pin = digest(manifest)
    observed = replace(
        observed,
        release=replace(observed.release, manifest_sha256=benchmark_pin),
        pins={**observed.pins, "reconstruction_manifest_sha256": benchmark_pin},
    )
    [view] = observed.match.clips
    [clip] = observed.release.clips
    serve = clip.events[0]
    clip_events = clip.events if ambiguous else (serve,)
    fixture = make_ingest_fixture(tmp_path / "ledger", only_clip=clip.clip.clip_name)
    project = read_fixture_annotation(fixture.match_directory)
    project["match"]["rules"]["match_games"] = 9
    project["sources"] = [{"camera_id": "cam0", "path": "raw/cam0.mp4", "offset_sec": 1.0}]
    entry = project["clips"][0]
    entry.update(name=clip.clip.clip_name, start_sec=clip.global_start_sec, end_sec=clip.global_end_sec)
    entry["score"].update(winner="B", before_source="anchor", before={"games": [0, 0], "points": [0, 0]})
    project["clips"] = [entry]
    write_fixture_annotation(fixture.match_directory, project)
    [camera] = clip.clip.cameras
    clip = replace(clip, clip=replace(clip.clip, cameras=({**camera, "source_path": "raw/cam0.mp4"},)), events=clip_events)
    [release_clip] = observed.release.clips
    if not ambiguous:
        archive = _scene_archive(tmp_path / "scene.npz", clip.clip.num_frames, clip.clip.fps)
        clip = replace(clip, provenance={**clip.provenance, "scene_npz": {"sha256": archive.sha256}})
        position_source = IdentityClip(
            clip.clip_id, clip.split, clip.clip.num_frames, clip.clip.fps,
            clip.global_start_sec, clip.global_end_sec, archive, archive, archive,
            FileRef(archive.path, "b" * 64), "a" * 64,
        )
        monkeypatch.setattr(IdentityBenchmark, "load", lambda *_: SimpleNamespace(
            manifest_sha256=observed.release.manifest_sha256, clips={release_clip.clip_id: position_source},
        ))
    release = replace(observed.release, clips=(clip,), scene_schema_version=4 if ambiguous else 5)
    match, opening = first_server_as_a(
        replace(observed.match, clips=(replace(view, events=annotation_events(clip_events)),)),
        sequence_rules="bounded_single_point",
    )
    observed = replace(observed, release=release, match=match)
    projection = project_sequence(
        match, PlayerEvidence({}, {}, {}), terminal_mode="unconstrained", sequence_rules="bounded_single_point",
    )
    if ambiguous:
        candidate = projection.points[0]
        projection = replace(projection, points=tuple({
            **candidate, "projection_key": f"event/{event.source_event_id}",
            "anchor_source_event_id": event.source_event_id, "anchor_frame": event.frame,
            "attempts": {}, "evidence": {
                "same_point": False, "hold_reason": "point_correspondence_unresolved",
                "member_source_event_ids": [], "option_indices": [],
            },
        } for event in clip_events))
    elif server_conflict:
        [candidate] = projection.points
        facts = candidate["facts"]
        projection = replace(projection, points=({
            **candidate,
            "facts": {**facts, "server_player": {**facts["server_player"], "confirmed": "a2"}},
        },))
    monkeypatch.setattr(sequence_outcomes, "read_annotated_match", lambda *args, **kwargs: release)
    with postgres_db.begin() as connection:
        owner = _access_rows(connection)["teams"]
    receipt = persist_annotated_sequence(
        postgres_db, owner, observed, projection,
        identity_condition="match_default", source_head="f" * 40, opening=opening,
    )
    match_id = receipt["match_context_id"]
    with postgres_db.begin() as connection:
        raw = export_records(connection, owner_team_id=owner, match_context_id=match_id)
        clip_id = raw["clips"][0]["id"]
        if ambiguous:
            _scoped_identity(connection, owner, clip_id, manifest_sha256=benchmark_pin)
        else:
            [event_row] = raw["ball_events"]
            lineage = {
                "source": "auto_link", "links_sha256": "e" * 64,
                "benchmark_manifest_sha256": benchmark_pin, "identity_scope": "match_001",
                "scene_npz_sha256": raw["clips"][0]["scene_npz_sha256"],
            }
            scene = {"scene_npz_sha256": raw["clips"][0]["scene_npz_sha256"], "event_component_sha256": "b" * 64}
            for name, physical_end, tracks in (("a", 1, (1, 2)), ("b", -1, (3, 4))):
                players = tuple(f"{name}{track}" for track in tracks)
                members = [
                    _insert(connection, "player_identity_maps",
                        owner_team_id=owner, clip_id=clip_id, local_player_id=track,
                        global_player_id=player, mapping_version=MAPPING_VERSION,
                        start_frame=0, end_frame=60, resolution_status="resolved",
                        evidence_json={**lineage, "local_player_index": track - 1})
                    for track, player in zip(tracks, players, strict=True)
                ]
                _insert(connection, "team_pair_assignments", owner_team_id=owner, clip_id=clip_id,
                    pair_key=pair_key(players), court_side=physical_end,
                    first_identity_map_id=members[0], second_identity_map_id=members[1],
                    start_frame=0, end_frame=60, assignment_version=ASSIGNMENT_VERSION,
                    resolution_status="unresolved", evidence_json={**lineage,
                        "compatible_hitter_sources": [scene], "scoring_team_missing_reason": "no_confirmed_scoring_anchor"})
            _insert(connection, "shot_hitter_estimates", owner_team_id=owner, ball_event_id=event_row["id"],
                rule_version=DEFAULT_THRESHOLDS.rule_version, resolution_status="resolved", local_player_id=1,
                local_player_index=0, evidence_json={"source": "rule", **scene})
    assert all(row["winner_team"] is None for row in raw["points"])
    source_args = dict(
        match_context_id=match_id, owner_team_id=owner,
        manifest_sha256=benchmark_pin, identity_manifest_sha256=benchmark_pin,
    )
    before = generate_statistics(postgres_db, mode=ANNOTATED_SEQUENCE, **source_args)
    video = read_scores(release, fixture.match_directory, fixture.resolver())
    document = outcome_gt_document(video)
    [label] = document["points"]
    label.update(
        terminal_cause="other", cause_detail="body_hit", undetermined_reason=None,
        winner_side=-1, terminal_frame=None, terminal_time_s=None,
        deciding_contact_event_id=None, deciding_contact_side=None, terminal_event_id=None,
        confidence="high", serve_attempts=[{
            "source_event_id": serve.source_event_id, "serve_number": 1, "replay_index": 0,
            "result": "in", "fault_cause": None,
        }],
    )
    write_match_outcome_fixture(
        fixture.layout, video, document,
        first_serve_observations=({"source_event_id": serve.source_event_id, "result": "in", "fault_cause": None},),
    )
    monkeypatch.setattr(outcome_gt, "read_match_inventory", lambda *args, **kwargs: SimpleNamespace(
        layout=fixture.layout, clips={tracked.clip_id: {} for tracked in release.clips},
        verify_file=lambda path: path.read_bytes(),
    ))
    with postgres_db.begin() as connection:
        stored = outcome_gt.store_outcome_gt(
            connection, fixture.match_directory,
            manifest_sha256=benchmark_pin, ingest_run_id=receipt["ingest_run_id"], owner_team_id=owner,
            annotation_sha256=fixture.annotation_sha256,
        )
    assert stored["confirmed_score_points"] == (0 if ambiguous else 1)
    assert generate_statistics(postgres_db, mode=ANNOTATED_SEQUENCE, **source_args)["generation"] == before["generation"]
    return source_args, observed, fixture, stored["gt_sha256"]


def test_positioning_backfills_missing_end_support_atomically(
    postgres_db: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, _, _, gt_sha = _prepare_reviewed_sequence(postgres_db, tmp_path, monkeypatch)
    args = dict(
        match_context_id=source["match_context_id"], owner_team_id=source["owner_team_id"],
        manifest_sha256=source["manifest_sha256"], outcome_gt=OutcomeGtPolicy(gt_sha, ("human_reviewed",), "high"),
    )
    receipt = store_positioning(postgres_db, tmp_path, **args)
    samples = PlayerPositionSample.__table__
    ends = (samples.c.match_context_id == source["match_context_id"]) & (samples.c.missing_reason == "point_end_unresolved")

    def support() -> dict[int, Row | None]:
        with postgres_db.connect() as connection:
            rows = connection.execute(select(samples.c.id, samples.c.estimation_support).where(ends))
            return {key: value for key, value in rows}

    original = support()
    assert len(original) == 4 and all(value and "point_end" in value for value in original.values())
    with postgres_db.begin() as connection:
        connection.execute(update(PlayerPositionSample).where(ends).values(estimation_support=None))
    assert store_positioning(postgres_db, tmp_path, **args) == receipt
    assert support() == original

    # The first update must roll back when a later row already has different support.
    first, *_, last = sorted(original)
    conflict = {"point_end": {"event_id": -1}}
    with postgres_db.begin() as connection:
        connection.execute(update(PlayerPositionSample).where(samples.c.id == first).values(estimation_support=None))
        connection.execute(update(PlayerPositionSample).where(samples.c.id == last).values(estimation_support=conflict))
    with pytest.raises(ValueError, match="Saved positioning disagrees"):
        store_positioning(postgres_db, tmp_path, **args)
    assert support() == {**original, first: None, last: conflict}


def test_verify_match_selects_each_receipt_with_both_readings_saved(
    postgres_db: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    source, observed, fixture, gt_sha = _prepare_reviewed_sequence(postgres_db, tmp_path, monkeypatch)
    match_id = source["match_context_id"]
    policy = OutcomeGtPolicy(gt_sha, ("human_reviewed", "human_corrected"), "high")
    positions = store_positioning(
        postgres_db, tmp_path, match_context_id=match_id, owner_team_id=source["owner_team_id"],
        manifest_sha256=source["manifest_sha256"], outcome_gt=policy,
    )
    write_json(tmp_path / "positioning.json", positions)
    receipts = [
        generate_statistics(postgres_db, mode=REVIEWED_SEQUENCE, outcome_gt=policy, best_estimate=best, **source)
        for best in (False, True)
    ]
    assert receipts[0]["generation"] != receipts[1]["generation"]

    # Replace only the external match files with this fixture's pinned observations and labels.
    [clip] = observed.release.clips
    reference = References(
        (ReferencePoint(
            clip.clip_id, clip.split, after=ScoreCount(points=(0, 1)), winner="B", server="A",
            terminal_cause="other", provenance="human_reviewed", confidence="high",
        ),),
        {"terminal_gt_sha256": gt_sha, "terminal_cause_review_conflicts": []},
    )
    scene = {"exports": {"scene": {"files": {"scene": clip.provenance["scene_npz"]}}}}
    inventory = SimpleNamespace(clips=[clip.clip_id], scene_index=lambda _: (None, scene))
    monkeypatch.setattr(verify_match, "read_match_inventory", lambda *args, **kwargs: inventory)
    monkeypatch.setattr(verify_match, "read_match_observations", lambda *args, **kwargs: observed)
    monkeypatch.setattr(verify_match, "read_match_references", lambda *args, **kwargs: reference)
    path = tmp_path / "statistics.json"
    monkeypatch.setattr(sys, "argv", ["verify_match", str(path), "--match-directory", str(fixture.match_directory)])
    with web_client(postgres_db) as (client, schema):
        account = approve_for_matches(client, postgres_db, schema, [match_id])
        assert web_admin(
            ["media-consent", account, str(match_id), "grant", "--by", "test-operator"],
            url=postgres_db.url, schema=schema,
        ) == 0
        monkeypatch.setattr(verify_match, "app", create_app(
            postgres_db.url, request_url=postgres_db.url, token_secret=SECRET, web_schema=schema,
        ))
        sid = sign_in(client, "reader")
        for mode, receipt in zip(("strict", "best_estimate"), receipts, strict=True):
            path.write_bytes(json_export_bytes(receipt))
            monkeypatch.setenv("TENNIS_WEB_VERIFY_TOKEN", token(account, sid=sid))
            capsys.readouterr()
            verify_match.main()
            result = json.loads(capsys.readouterr().out)
            assert result["estimation_mode"] == mode
            assert result["generation"] == receipt["generation"]
            assert result["matching_cells"] == len(receipt["metric_snapshots"]) > 0
            assert result["position_analysis"]["rows"] == 8


@pytest.mark.parametrize("case", ["linked_point", "two_openings_one_hold", "server_conflict"])
def test_reviewed_sequence_serves_the_same_point_as_analytics(
    postgres_db: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str], case: str,
) -> None:
    ambiguous = case == "two_openings_one_hold"
    server_conflict = case == "server_conflict"
    source_args, observed, fixture, gt_sha = _prepare_reviewed_sequence(
        postgres_db, tmp_path, monkeypatch, ambiguous=ambiguous, server_conflict=server_conflict,
    )
    owner, match_id = source_args["owner_team_id"], source_args["match_context_id"]
    benchmark_pin = source_args["manifest_sha256"]
    [clip] = observed.release.clips
    policy = OutcomeGtPolicy(gt_sha, ("human_reviewed",), "high")
    report = generate_statistics(postgres_db, mode=REVIEWED_SEQUENCE, outcome_gt=policy, **source_args)
    [reviewed] = report["point_outcomes"]
    match_url = f"/v0/matches/m-{match_id}"
    with web_client(postgres_db) as (client, schema):
        positions_url = f"{match_url}/positions"
        assert client.get(positions_url).status_code == 401
        account_id = approve_for_matches(client, postgres_db, schema, [match_id])
        page = client.get(positions_url).raise_for_status().json()
        assert page["positions"] == [] and page["unavailableReason"] == "positioning_requires_extraction"
        assert page["generation"] == report["generation"]
        if not ambiguous and not server_conflict:
            assert web_admin(
                ["set-player-name", "a1", "選手甲", "--match-id", str(match_id)],
                url=postgres_db.url, schema=schema,
            ) == 0
            args = dict(owner_team_id=owner, match_context_id=match_id, manifest_sha256=benchmark_pin, outcome_gt=policy)
            extracted = store_positioning(postgres_db, tmp_path, **args)
            assert store_positioning(postgres_db, tmp_path, **args) == extracted
            assert client.get(positions_url).status_code == 409
            report = generate_statistics(postgres_db, mode=REVIEWED_SEQUENCE, outcome_gt=policy, **source_args)
            page = client.get(positions_url).raise_for_status().json()
            assert page["coordinateSystem"] == "court_pair_a_negative_y"
            assert page["total"] == 8
            assert page["coverage"]["withPosition"] == 4
            assert page["coverage"]["missingByReason"] == {"point_end_unresolved": 4}
            assert page["coverage"]["unassignedByReason"] == {"point_end_unresolved": 4}
            assert client.get(positions_url, params={"phase": "bad"}).status_code == 422
            lost_filters = {
                "phase": "serve_contact", "outcome": "lost", "side": "A", "limit": 1,
            }
            lost = client.get(positions_url, params=lost_filters).raise_for_status().json()
            [a1] = lost["positions"]
            assert lost["total"] == 2 and a1["outcome"] == "lost"
            assert a1["playerId"] == "a1" and a1["position"] == {"x": -1, "y": -2}
            assert a1["displayName"] == "選手甲"
            assert a1["evidence"]["winnerSource"] == "projects_json"
            assert a1["evidence"]["identity"]["version"] == MAPPING_VERSION
            assert a1["evidence"]["pair"]["version"] == ASSIGNMENT_VERSION
            assert a1["quality"]["observed"] is True
            [b4] = client.get(positions_url, params={
                "pointId": a1["pointId"], "playerId": "b4", "outcome": "won",
            }).raise_for_status().json()["positions"]
            assert b4["position"] == {"x": 4, "y": 3} and b4["side"] == "B"
        [hidden] = client.get(match_url).raise_for_status().json()["points"]
        point_url = f"{match_url}/points/{hidden['id']}"
        assert hidden["media"]["clipId"] is None
        fallback = {"estimationMode": "strict", "fallbackReason": "best_estimate_unavailable"}
        assert client.get(point_url).raise_for_status().json() == {**hidden, "source": fallback}
        assert client.get(f"{point_url}/media").status_code == 404
        assert web_admin(
            ["media-consent", account_id, str(match_id), "grant", "--by", "test-operator"],
            url=postgres_db.url, schema=schema,
        ) == 0
        detail = client.get(match_url).raise_for_status().json()
        if not ambiguous and not server_conflict:
            second = client.get(positions_url, params={**lost_filters, "offset": 1}).raise_for_status().json()
            empty = client.get(positions_url, params={**lost_filters, "offset": 2}).raise_for_status().json()
            expected = [
                row for row in page["positions"]
                if all(row[key] == lost_filters[key] for key in ("phase", "outcome", "side"))
            ]
            assert lost["positions"] + second["positions"] == expected and empty["positions"] == []
            assert {page["generation"], lost["generation"], second["generation"], empty["generation"]} == {
                detail["source"]["generation"],
            }
            with postgres_db.begin() as connection:
                connection.execute(update(PlayerPositionSample).where(
                    PlayerPositionSample.id == int(a1["id"])
                ).values(x=-1.5))
            assert client.get(positions_url, params={**lost_filters, "offset": 1}).status_code == 409
            report = generate_statistics(postgres_db, mode=REVIEWED_SEQUENCE, outcome_gt=policy, **source_args)
            detail = client.get(match_url).raise_for_status().json()
            refreshed = client.get(positions_url, params={**lost_filters, "offset": 1}).raise_for_status().json()
            assert refreshed["generation"] == detail["source"]["generation"] != lost["generation"]
            assert refreshed["positions"] == second["positions"]
        serves = client.get(f"{match_url}/serves").raise_for_status().json()["serves"]
        [point] = detail["points"]
        assert point["media"]["clipId"] == clip.clip_id
        assert client.get(point_url).raise_for_status().json() == {**point, "source": fallback}
    assert detail["source"]["generation"] == report["generation"]
    [point] = detail["points"]
    if ambiguous:
        assert serves and all(serve["pointOutcome"] is None for serve in serves)
        assert detail["pointEndings"]["excludedPoints"] == detail["coverage"]["pointsTotal"] == 1
        assert detail["coverage"]["unresolvedPointCandidates"] == 1
        assert reviewed["winner_hold"] == point["winnerHoldReason"] == "sequence_point_ambiguous"
        assert point["terminalCauseHoldReason"] == "sequence_point_ambiguous"
        assert point["winner"] is None
        played = next(cell for cell in report["metric_snapshots"] if cell["metric_id"] == "point.played_count")
        assert played["unknown_by_reason"] == {"sequence_point_ambiguous": 1}
        assert len(played["source_ids"]["support_match_sequence_point_ids"]) == 2
        return
    assert (reviewed["winner_team"], reviewed["terminal_cause"]) == ("B", "other")
    assert {
        (cell["metricId"], cell["playerId"]) for cell in detail["metrics"]
        if cell["side"] is None and cell["metricId"] in ("game.service_win_rate", "score.break_point_saved_rate")
    } == {
        (metric, player) for metric in ("game.service_win_rate", "score.break_point_saved_rate")
        for player in ("a1", "a2", "b3", "b4")
    }
    [serve_analysis] = serves
    if server_conflict:
        reason = "reviewed_server_player_conflict"
        assert point["server"] == {"side": "A", "playerId": None, "displayName": None, "playerHoldReason": reason}
        assert (serve_analysis["playerId"], serve_analysis["displayName"], serve_analysis["playerMissingReason"]) == (None, None, reason)
        assert serve_analysis["serverTeam"] == "A"
        assert serve_analysis["practicalPopulation"]["firstServe"] is None
        return
    assert point["server"] == {"side": "A", "playerId": "a1", "displayName": "選手甲", "playerHoldReason": None}
    assert point["shots"][0]["hitter"]["displayName"] == "選手甲"
    assert point["winner"] == {"side": "B", "status": "confirmed", "source": "projects_json"}
    assert (serve_analysis["playerId"], serve_analysis["displayName"], serve_analysis["playerMissingReason"]) == ("a1", "選手甲", None)
    assert (
        serve_analysis["pointId"], serve_analysis["pointOutcome"], serve_analysis["pointWinnerTeam"],
    ) == (point["id"], "lost", "B")
    assert serve_analysis["evidence"]["scoreLabelIds"]
    # The page splits this player's rate by court side, from the serves marked as counted in it.
    [rate] = [
        cell["evidence"]["practical"] for cell in detail["metrics"]
        if (cell["metricId"], cell["playerId"]) == ("serve.first_in_rate", "a1")
    ]
    assert (rate["numerator"], rate["denominator"]) == (1, 1)
    assert serve_analysis["practicalPopulation"]["firstServe"] == {"playerId": "a1", "result": "in"}
    assert serve_analysis["evidence"]["projectsSha256"] == fixture.annotation_sha256
    assert serve_analysis["serveSideMissingReason"] == "shot_geometry_missing"
    assert a1["pointId"] == point["id"] and a1["shotId"] == point["shots"][0]["id"]
    condition = "phase=serve_contact&outcome=lost&zone=net_to_service_line"
    [zone] = [
        cell for cell in detail["metrics"] if cell["metricId"] == "position.zone_share"
        and cell["condition"] == condition and cell["side"] == "A"
    ]
    assert zone["value"] == {"kind": "reference", "value": 0.5, "numerator": 1, "denominator": 2, "unresolved": 0}
    assert zone["evidence"]["binVersion"] == "player_position_zone.v1"
    [player_zone] = [
        cell for cell in detail["metrics"] if cell["metricId"] == "position.zone_share"
        and cell["condition"] == condition and cell["playerId"] == "a1"
    ]
    assert player_zone["value"] == {"kind": "reference", "value": 1.0, "numerator": 1, "denominator": 1, "unresolved": 0}
    end_zones = {
        (cell["side"], cell["evidence"]["filters"]["outcome"]): cell["evidence"]
        for cell in detail["metrics"] if cell["metricId"] == "position.zone_share" and cell["side"] is not None
        and cell["evidence"]["filters"]["phase"] == "point_end"
        and cell["evidence"]["filters"]["zone"] == "net_to_service_line"
    }
    for side, result in (("A", "lost"), ("B", "won")):
        evidence = end_zones[side, result]
        assert (evidence["candidateCount"], evidence["denominator"], evidence["unknownCount"]) == (2, 0, 2)
        assert evidence["unknownByReason"] == {"player_side_unresolved": 2}
    assert end_zones["A", "won"]["candidateCount"] == end_zones["B", "lost"]["candidateCount"] == 0
    snapshot_id = int(zone["evidence"]["snapshotId"])
    # The review cites no end. The only adopted event supplies a private
    # sample for each slot, while the strict end above remains unobserved.
    end_support = select(
        PlayerPositionSample.id, PlayerPositionSample.estimation_support,
    ).where(PlayerPositionSample.phase == "point_end").order_by(PlayerPositionSample.id)
    with postgres_db.connect() as connection:
        trace = statistics_evidence(connection, owner_team_id=owner, snapshot_id=snapshot_id)
        samples = connection.execute(end_support).all()
    assert {row["table"] for row in trace["evidence"]} == {"player_position_samples"}
    assert len(samples) == 4
    assert all(
        support is not None and support["point_end"]["source_event_id"] == clip.events[0].source_event_id
        for _, support in samples
    )
    assert main(["db", "downgrade", "0012"]) == 1
    assert "requires analytics revision 0019_position_support" in capsys.readouterr().err
    with postgres_db.begin() as connection:
        assert connection.execute(end_support).all() == samples
        # Isolate the older position and snapshot guards in this test schema.
        connection.execute(update(PlayerPositionSample).where(
            PlayerPositionSample.phase == "point_end"
        ).values(estimation_support=None))
    assert main(["db", "downgrade", "0012"]) == 1
    assert "require analytics revision 0013_positioning" in capsys.readouterr().err
    with postgres_db.connect() as connection:
        assert statistics_evidence(connection, owner_team_id=owner, snapshot_id=snapshot_id) == trace
    win_rate = next(cell for cell in detail["metrics"] if cell["metricId"] == "point.win_rate" and cell["side"] == "B")
    assert win_rate["value"] == {"kind": "confirmed", "value": 1.0, "numerator": 1, "denominator": 1}
    assert win_rate["evidence"]["winnerSource"] == "projects_json"
    assert point["scoreAfter"] == {"games": {"A": 0, "B": 0}, "points": {"A": 0, "B": 1}}
    assert point["terminalCauseEvidence"] == {
        "source": "outcome_gt", "gtVersion": 2, "reviewKind": "human_reviewed", "confidence": "high",
    }
    assert detail["pointEndings"]["excludedPoints"] == 0
    other = next(row for row in detail["pointEndings"]["causes"] if row["cause"] == "other")
    assert other["lost"] == {"A": 1, "B": None}
    assert other["confirmedLost"] == {"A": 1, "B": 0}

    # Exercise the snapshot guard independently of the saved positions in this test schema.
    source_ids = select(MetricSnapshot.source_ids).where(MetricSnapshot.id == snapshot_id)
    with postgres_db.begin() as connection:
        saved = connection.execute(source_ids).scalar_one()
        connection.execute(delete(PlayerPositionSample))
    assert main(["db", "downgrade", "0012"]) == 1
    assert "require analytics revision 0013_positioning" in capsys.readouterr().err
    with postgres_db.connect() as connection:
        assert connection.execute(source_ids).scalar_one() == saved


def test_annotated_sequence_uses_estimated_score_even_when_strict_is_newer(
    postgres_db: Engine, tmp_path: Path,
) -> None:
    assert main(["db", "upgrade"]) == 0
    observed = _observations(tmp_path)
    match, opening = first_server_as_a(observed.match, sequence_rules="bounded_single_point")
    projection = project_sequence(
        match, PlayerEvidence({}, {}, {}), terminal_mode="unconstrained", sequence_rules="bounded_single_point",
    )
    with postgres_db.begin() as connection:
        owner = _access_rows(connection)["teams"]
    receipt = persist_annotated_sequence(
        postgres_db, owner, replace(observed, match=match), projection,
        identity_condition="match_default", source_head="f" * 40, opening=opening,
    )
    match_id = receipt["match_context_id"]
    with postgres_db.begin() as connection:
        [clip] = export_records(connection, owner_team_id=owner, match_context_id=match_id)["clips"]
        _scoped_identity(connection, owner, clip["id"])
        # Model a published strict release predating estimate-only bounce positions.
        legacy = dict(clip["metadata_json"])
        legacy.pop("adopted_bounce_positions")
        connection.execute(update(Clip).where(Clip.id == clip["id"]).values(metadata_json=legacy))
    source = dict(
        owner_team_id=owner, match_context_id=match_id, manifest_sha256=observed.release.manifest_sha256,
        identity_manifest_sha256=observed.release.manifest_sha256, mode=ANNOTATED_SEQUENCE,
    )
    best = generate_statistics(postgres_db, **source, best_estimate=True)
    strict = generate_statistics(postgres_db, **source)
    route = f"/v0/matches/m-{match_id}/serves"
    with web_client(postgres_db) as (client, schema):
        approve_for_matches(client, postgres_db, schema, [match_id])
        analysis = client.get(route).raise_for_status().json()
        assert analysis["generation"] == best["generation"]
        assert {row["evidence"]["scoreSource"] for row in analysis["serves"]} == {"match_sequence"}
        assert any(cell["evidence"]["estimatedInputCount"] for cell in analysis["metrics"])
        unfilled = client.get(route, params={"estimationMode": "strict"}).raise_for_status().json()
        assert unfilled["generation"] == strict["generation"]
        assert all(row["evidence"]["scoreSource"] is None for row in unfilled["serves"])
        [published] = client.get("/v0/matches").raise_for_status().json()
        assert published["metricsStatus"] == "current"
        assert persist_annotated_sequence(
            postgres_db, owner, replace(observed, match=match), projection,
            identity_condition="match_default", source_head="f" * 40, opening=opening,
        ) == receipt
        with postgres_db.connect() as connection:
            restored = connection.scalar(select(Clip.metadata_json).where(Clip.id == clip["id"]))
            assert restored == clip["metadata_json"]
        assert client.get("/v0/matches").raise_for_status().json() == [published]


def test_read_api_selects_c16_by_each_matches_digest(
    postgres_db: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert main(["db", "upgrade"]) == 0
    observed = _observations(tmp_path)
    [view] = observed.match.clips
    [clip] = observed.release.clips
    opening = clip.events[0]
    release = replace(observed.release, clips=(replace(clip, events=(opening,)),))
    match = replace(
        observed.match, clips=(replace(view, events=annotation_events((opening,))),)
    )
    observed = replace(
        observed,
        release=release,
        match=match,
        pins={**observed.pins, "reconstruction_checksums_sha256": release.sha256sums_sha256},
    )
    projection = project_sequence(
        match,
        PlayerEvidence({}, {}, {}),
        terminal_mode="unconstrained",
        sequence_rules="legacy",
    )
    registry = tmp_path / "c16"
    registry.mkdir()
    monkeypatch.setenv("TENNIS_WEB_C16_DIR", str(registry))
    with postgres_db.begin() as connection:
        owner = _access_rows(connection)["teams"]
    wanted = []
    for arena, end in enumerate((1, -1, None), 1):
        content = json.dumps(
            {
                "schema": SCHEMA,
                "schema_version": 1,
                "dataset_id": release.dataset_id,
                "video_id": release.video_id,
                "identity": {"condition": "match_default"},
                "input_sha256": {
                    "match_manifest": release.manifest_sha256,
                    "match_checksums": release.sha256sums_sha256,
                },
                "opening_anchor": {
                    "source": "operator_opening_team_a_end",
                    "clip_id": clip.clip_id,
                    "source_event_id": opening.source_event_id,
                    "team_a_end": end,
                },
                "teams_by_player": {"a1": "A", "a2": "A", "b1": "B", "b2": "B"},
                "points": [
                    {
                        "clip_id": clip.clip_id,
                        "attempts": [
                            {
                                "source_event_id": opening.source_event_id,
                                "frame": opening.frame,
                                "observations": {
                                    f"team_{side}_end": {
                                        "status": "resolved",
                                        "candidates": [{"value": value}],
                                    }
                                    for side, value in (
                                        ("a", end),
                                        ("b", -end if end is not None else None),
                                    )
                                },
                            }
                        ],
                    }
                ],
            }
        ).encode()
        digest = sha256(content).hexdigest()
        if end is not None:
            (registry / f"{digest}.json").write_bytes(content)
        receipt = persist_annotated_sequence(
            postgres_db,
            owner,
            observed,
            projection,
            identity_condition="match_default",
            source_head="f" * 40,
            comparison=SequenceComparison(ESTIMATOR, f"{arena:064x}", digest),
        )
        match_id = receipt["match_context_id"]
        with postgres_db.begin() as connection:
            [clip_row] = export_records(
                connection, owner_team_id=owner, match_context_id=match_id
            )["clips"]
            _scoped_identity(connection, owner, clip_row["id"])
        generate_statistics(
            postgres_db,
            match_context_id=match_id,
            owner_team_id=owner,
            manifest_sha256=release.manifest_sha256,
            identity_manifest_sha256=release.manifest_sha256,
            mode=ANNOTATED_SEQUENCE,
            comparison_estimator=ESTIMATOR,
        )
        wanted.append((f"m-{match_id}", end))

    with web_client(postgres_db) as (client, schema):
        approve_for_matches(
            client,
            postgres_db,
            schema,
            [int(public_id.removeprefix("m-")) for public_id, _ in wanted],
        )
        summaries = client.get("/v0/matches").raise_for_status().json()
        assert [row["id"] for row in summaries] == [match_id for match_id, _ in wanted]
        assert all(row["metricsStatus"] == "current" for row in summaries)
        for public_id, end in wanted:
            detail = client.get(f"/v0/matches/{public_id}").raise_for_status().json()
            [point] = detail["points"]
            [shot] = point["shots"]
            if end is None:
                assert shot["courtEndSource"] is None
                assert shot["contact"] is None and shot["landing"] is None
                assert (
                    shot["contactMissingReason"]
                    == shot["landingMissingReason"]
                    == "court_end_input_unregistered"
                )
            else:
                assert shot["courtEndSource"] == "c16_player_observations"

        with postgres_db.begin() as connection:
            connection.execute(
                update(Clip)
                .where(Clip.id == clip_row["id"])
                .values(
                    metadata_json={
                        **clip_row["metadata_json"],
                        "review_state": "updated",
                    }
                )
            )
        assert client.get(f"/v0/matches/{wanted[-1][0]}").status_code == 409
        statuses = {
            row["id"]: row["metricsStatus"]
            for row in client.get("/v0/matches").raise_for_status().json()
        }
        assert statuses == {
            wanted[0][0]: "current",
            wanted[1][0]: "current",
            wanted[2][0]: "stale",
        }
