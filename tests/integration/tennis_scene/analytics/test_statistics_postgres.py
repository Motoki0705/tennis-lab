"""Replay statistics from a checked ingest and persisted S3/S4 evidence."""

from __future__ import annotations

import csv
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from io import StringIO
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Connection, Engine, MetaData, Table, select, update
from sqlalchemy.orm import Session

from src.tennis_scene.analytics.__main__ import main
from src.tennis_scene.analytics.db import statistics as statistics_db
from src.tennis_scene.analytics.db.geometry import save_court_net_profile
from src.tennis_scene.analytics.db.models import (
    BallEvent,
    Base,
    Clip,
    FlightArc,
    MetricSnapshot,
    NetPlaneCrossing,
    Organization,
    PlayerIdentityMap,
    Point,
    ServeAttempt,
    ShotGeometryFeature,
    ShotHitterEstimate,
    Team,
    TeamPairAssignment,
)
from src.tennis_scene.analytics.db.snapshots import insert_metric_snapshot
from src.tennis_scene.analytics.db.statistics import generate_statistics
from src.tennis_scene.analytics.export import export_records
from src.tennis_scene.analytics.geometry import BIN_VERSION, DEFINITION_VERSION
from src.tennis_scene.analytics.geometry_inputs import geometry_provenance
from src.tennis_scene.analytics.hitter import DEFAULT_THRESHOLDS
from src.tennis_scene.analytics.input_policy import InputPolicy
from src.tennis_scene.analytics.metrics import MetricRecord
from src.tennis_scene.analytics.profiles import resolve_profile
from src.tennis_scene.analytics.serve_conditions import SERVE_METRIC_AXES
from src.tennis_scene.analytics.shot_analysis import SHOT_ANALYSIS_METRICS
from tests.support.tennis_scene.analytics_ingest import make_ingest_fixture
from tests.support.tennis_scene.analytics_statistics import (
    FIXTURE_GT_POLICY,
    shot_attribution_row,
)

pytestmark = [pytest.mark.integration, pytest.mark.postgres]


def _cli(capsys: pytest.CaptureFixture[str], *args: str) -> str:
    result = main(args)
    capture = capsys.readouterr()
    assert result == 0, capture.err
    output: str = capture.out
    return output


def _owners(db: Engine) -> tuple[int, int]:
    with Session(db) as session, session.begin():
        org = Organization(slug="stats", name="Stats")
        session.add(org)
        session.flush()
        teams = [
            Team(organization_id=org.id, slug=slug, name=slug)
            for slug in ("one", "two")
        ]
        session.add_all(teams)
        session.flush()
        return teams[0].id, teams[1].id


def _hitter(
    session: Session, owner: int, shot: BallEvent, local_id: int
) -> ShotHitterEstimate:
    hitter = ShotHitterEstimate(
        owner_team_id=owner,
        ball_event_id=shot.id,
        rule_version=DEFAULT_THRESHOLDS.rule_version,
        resolution_status="resolved",
        local_player_index=0,
        local_player_id=local_id,
        selected_landmark="left_wrist",
        evidence_json={"source": "rule"},
    )
    session.add(hitter)
    session.flush()
    return hitter


def _held_serve_attribution(
    session: Session,
    owner: int,
    clip: Clip,
    shot: BallEvent,
    point: Point,
) -> dict[str, Any]:
    # Fixtures specify the S3 hold directly while persisting the rows it cites.
    player = "A2"
    mapping = PlayerIdentityMap(
        owner_team_id=owner,
        clip_id=clip.id,
        start_frame=0,
        end_frame=36,
        local_player_id=12,
        global_player_id=player,
        mapping_version="fixture",
        resolution_status="resolved",
        evidence_json={"source": "annotation"},
    )
    session.add(mapping)
    session.flush()
    hitter = _hitter(session, owner, shot, mapping.local_player_id)
    pair = None
    if clip.clip_name == "clip_030":
        partner = PlayerIdentityMap(
            owner_team_id=owner,
            clip_id=clip.id,
            start_frame=0,
            end_frame=36,
            local_player_id=11,
            global_player_id="A1",
            mapping_version="fixture",
            resolution_status="resolved",
            evidence_json={"source": "annotation"},
        )
        session.add(partner)
        session.flush()
        pair = TeamPairAssignment(
            owner_team_id=owner,
            clip_id=clip.id,
            pair_key="pair-A",
            court_side=shot.court_side,
            start_frame=0,
            end_frame=36,
            first_identity_map_id=partner.id,
            second_identity_map_id=mapping.id,
            assignment_version="fixture",
            resolution_status="unresolved",
            evidence_json={"source": "annotation"},
        )
        session.add(pair)
        session.flush()
    result: dict[str, Any] = shot_attribution_row(
        vars(clip),
        vars(shot),
        point.match_point_key,
        local_player_index=0,
        local_player_id=mapping.local_player_id,
        hitter_estimate_id=hitter.id,
        player_identity_map_id=mapping.id,
        global_player_id=player,
        team_pair_assignment_id=pair.id if pair else None,
        pair_key=pair.pair_key if pair else None,
        court_side=pair.court_side if pair else None,
        pair_missing_reason=None
        if pair
        else "court_pair_interval_missing_or_ambiguous",
        scoring_team_missing_reason="no_confirmed_scoring_anchor"
        if pair
        else "court_pair_unresolved",
    )
    return result


def _persist_fixture_attribution(
    db: Engine, owner: int, manifest_sha256: str
) -> tuple[int, list[dict[str, Any]]]:
    with Session(db) as session, session.begin():
        profile_id = save_court_net_profile(
            session.connection(),
            owner,
            resolve_profile(dataset_id="meiji_4cam", sport_type="soft_tennis"),
        )
        return_id = 0
        attributions: list[dict[str, Any]] = []
        for clip in session.scalars(select(Clip).order_by(Clip.id)):
            shots = {
                row.source_event_id: row
                for row in session.scalars(
                    select(BallEvent).where(BallEvent.clip_id == clip.id)
                )
            }
            if clip.clip_name in ("clip_012", "clip_030"):
                shot = shots["e090"] if clip.clip_name == "clip_012" else shots["e201"]
                held_point = session.get(Point, shot.point_id)
                assert held_point is not None
                attributions.append(
                    _held_serve_attribution(session, owner, clip, shot, held_point)
                )
                continue
            serve, returned = shots["e004"], shots["e006"]
            assert serve.point_id is not None
            point = session.get(Point, serve.point_id)
            assert point is not None
            let = shots["e001"]
            estimate = _hitter(session, owner, let, 19)
            let_attribution: dict[str, Any] = shot_attribution_row(
                vars(clip),
                vars(let),
                point.match_point_key,
                hitter_estimate_id=estimate.id,
                local_player_index=0,
                local_player_id=19,
                identity_missing_reason="identity_interval_missing_or_ambiguous"
                if clip.clip_name == "clip_009"
                else "hitter_scene_lineage_mismatch",
                pair_missing_reason="global_identity_unresolved",
                scoring_team_missing_reason="court_pair_unresolved",
            )
            attributions.append(let_attribution)
            if clip.clip_name == "clip_009":
                return_id = returned.id
            # The two fixture copies carry the same roles and canonical point.
            session.execute(
                update(BallEvent)
                .where(BallEvent.clip_id == clip.id)
                .values(frame_uncertainty=0)
            )
            session.add_all(
                [
                    ServeAttempt(
                        owner_team_id=owner,
                        clip_id=clip.id,
                        point_id=serve.point_id,
                        ball_event_id=shot.id,
                        attempt_index=index,
                        serve_number=1,
                        replay_index=index,
                        result=result,
                        source_kind="manual_confirmed",
                        evidence_json={"designated_receiver_global_id": "B2"},
                    )
                    for index, (shot, result) in enumerate(
                        ((shots["e001"], "let"), (serve, "in"))
                    )
                ]
            )
            for team, side, base, shot in (
                ("A", -1, 10, serve),
                ("B", 1, 20, returned),
            ):
                mappings = [
                    PlayerIdentityMap(
                        owner_team_id=owner,
                        clip_id=clip.id,
                        start_frame=0,
                        end_frame=35,
                        local_player_id=base + index,
                        global_player_id=f"{team}{index}",
                        mapping_version="fixture",
                        resolution_status="resolved",
                        evidence_json={"source": "annotation"},
                    )
                    for index in (1, 2)
                ]
                session.add_all(mappings)
                session.flush()
                pair = TeamPairAssignment(
                    owner_team_id=owner,
                    clip_id=clip.id,
                    pair_key=f"pair-{team}",
                    scoring_team=team,
                    court_side=side,
                    start_frame=0,
                    end_frame=36,
                    first_identity_map_id=mappings[0].id,
                    second_identity_map_id=mappings[1].id,
                    assignment_version="fixture",
                    resolution_status="resolved",
                    evidence_json={"source": "annotation"},
                )
                session.add(pair)
                session.flush()
                hitter = _hitter(session, owner, shot, base + 1)
                attributions.append(
                    shot_attribution_row(
                        vars(clip),
                        vars(shot),
                        point.match_point_key,
                        hitter_estimate_id=hitter.id,
                        local_player_index=0,
                        local_player_id=base + 1,
                        player_identity_map_id=mappings[0].id,
                        global_player_id=mappings[0].global_player_id,
                        team_pair_assignment_id=pair.id,
                        pair_key=pair.pair_key,
                        court_side=side,
                        scoring_team=team,
                    )
                )
            source = geometry_provenance(vars(clip), manifest_sha256)
            arc = FlightArc(
                owner_team_id=owner,
                clip_id=clip.id,
                point_id=serve.point_id,
                arc_index=0,
                shot_event_id=returned.id,
                start_event_id=returned.id,
                end_event_id=shots["e007"].id,
                start_frame=returned.frame,
                end_frame=shots["e007"].frame,
                valid_frame_count=3,
                total_frame_count=6,
                source_kind="observed",
                quality_json={**source, "definition_version": DEFINITION_VERSION},
            )
            session.add(arc)
            session.flush()
            session.add(
                ShotGeometryFeature(
                    owner_team_id=owner,
                    clip_id=clip.id,
                    ball_event_id=returned.id,
                    flight_arc_id=arc.id,
                    profile_id=profile_id,
                    definition_version=DEFINITION_VERSION,
                    bin_version=BIN_VERSION,
                    contact_frame=returned.frame,
                    contact_time_s=returned.time_s,
                    bins_json={"contact_height": "1.0-1.5m"},
                    contact_height_m=1.2,
                    landing_missing_reason="net_stopped",
                    quality_json=source,
                )
            )
            session.add(
                NetPlaneCrossing(
                    owner_team_id=owner,
                    clip_id=clip.id,
                    flight_arc_id=arc.id,
                    ball_event_id=returned.id,
                    crossing_index=0,
                    is_primary=True,
                    status="crossed",
                    crossing_in_net_span=False,
                    fractional_frame=23.5,
                    time_s=23.5 / 30,
                    x_m=6,
                    y_m=0,
                    z_center_m=0.8,
                    direction_y=-1,
                    court_net_profile_id=profile_id,
                    profile_source_kind="rule_default",
                    source_kind="observed",
                    used_frames_json=[23, 24],
                )
            )
        assert return_id
        return return_id, attributions


def _find(
    report: dict[str, Any], metric_id: str, subject: tuple[str, str], **filters: Any
) -> dict[str, Any]:
    return next(
        row
        for row in report["metric_snapshots"]
        if row["metric_id"] == metric_id
        and (row["subject_type"], row["subject_id"]) == subject
        and {k: v for k, v in row["filters"].items() if k not in ("confirmation_evidence", "mode", "input_policy")}
        == {"generation": report["generation"], **filters}
    )


def test_geometry_reference_generation_persists_and_reads_s4_row_ids(
    postgres_db: Engine,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _cli(capsys, "db", "upgrade")
    owner, _ = _owners(postgres_db)
    inputs = make_ingest_fixture(tmp_path, duplicate="shared_serve")
    ids = json.loads(_cli(capsys, "ingest", *inputs.cli_args(), "--owner-team", str(owner)))
    _, attribution_rows = _persist_fixture_attribution(postgres_db, owner, inputs.manifest_sha256)
    with Session(postgres_db) as session, session.begin():
        geometry = list(session.scalars(select(ShotGeometryFeature).order_by(ShotGeometryFeature.id)))
        geometry_ids = [row.id for row in geometry]
        assert len(geometry_ids) == 2
        for row in geometry:
            row.quality_json = {**row.quality_json, "landing_region": "opponent_half"}
            row.bins_json = {**row.bins_json, "landing_lane": "center"}
            row.first_bounce_frame = row.contact_frame + 3
            row.landing_source_kind = "observed"
            row.landing_missing_reason = None
            row.landing_result = "out_long"

    def scoped_export(connection: Connection, **scope: Any) -> dict[str, list[dict[str, Any]]]:
        records: dict[str, list[dict[str, Any]]] = export_records(connection, **scope)
        records["shot_attributions"] = attribution_rows
        return records

    monkeypatch.setattr(statistics_db, "export_records", scoped_export)
    args = (
        "metrics", "generate", "--owner-team", str(owner), "--match-context",
        str(ids["match_context_id"]), "--manifest-sha256", inputs.manifest_sha256,
    )
    baseline = _cli(capsys, *args)
    best = json.loads(_cli(capsys, *args, "--best-estimate"))
    strict = json.loads(baseline)
    assert (strict["estimation_mode"], best["estimation_mode"]) == ("strict", "best_estimate")
    assert best["generation"] != strict["generation"]
    assert {cell["id"] for cell in best["metric_snapshots"]}.isdisjoint(
        cell["id"] for cell in strict["metric_snapshots"]
    )
    estimated = _find(best, "conditional.landing_out_rate", ("team", "B"), bins={"landing_lane": "center"})
    assert estimated["filters"]["input_policy"]["best_estimate"] is True
    traced = json.loads(_cli(capsys, "metrics", "evidence", "--owner-team", str(owner), "--id", str(estimated["id"])))
    assert traced["metric_snapshot"]["filters"] == estimated["filters"]
    assert estimated["filters"]["confirmation_evidence"]["estimated_input_count"] == 2
    reference = json.loads(_cli(capsys, *args, "--geometry-line-call-reference"))
    assert reference["generation"] != json.loads(baseline)["generation"]
    assert reference["input_policy"]["geometry_line_call_reference"] is True
    row = _find(reference, "conditional.landing_out_rate", ("team", "B"), bins={"landing_lane": "center"})
    assert (row["value"], row["denominator"], row["estimate_kind"]) == (1.0, 1, "reference")
    assert row["source_ids"]["denominator_support_shot_geometry_ids"] == geometry_ids
    evidence = json.loads(_cli(capsys, "metrics", "evidence", "--owner-team", str(owner), "--id", str(row["id"])))
    support = [item for item in evidence["evidence"] if item["group"] == "denominator_support_shot_geometry_ids"]
    assert [item["id"] for item in support] == geometry_ids
    assert all(
        item["record"]["shot_geometry"]["ball_event_id"] == item["record"]["event"]["id"]
        for item in support
    )
    assert main(("db", "downgrade", "0011")) == 1
    assert "Serve analysis snapshots require analytics revision 0012" in capsys.readouterr().err
    assert _cli(capsys, *args) == baseline

    # Remove only the snapshots protected by each newer guard before testing the next one.
    snapshots = Base.metadata.tables["metric_snapshots"]
    with postgres_db.begin() as connection:
        connection.execute(snapshots.delete().where(snapshots.c.metric_id.in_(SERVE_METRIC_AXES.keys())))
    assert main(("db", "downgrade", "0010")) == 1
    assert "Shot analysis snapshots require analytics revision 0011" in capsys.readouterr().err
    with postgres_db.begin() as connection:
        connection.execute(snapshots.delete().where(snapshots.c.metric_id.in_(SHOT_ANALYSIS_METRICS)))
    assert main(("db", "downgrade", "0007")) == 1
    assert "active snapshots using geometry line-call references" in capsys.readouterr().err
    _cli(capsys, "db", "check")


def test_statistics_cli_replays_counts_and_retraces_source_frames(
    postgres_db: Engine,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _cli(capsys, "db", "upgrade")
    owner, other = _owners(postgres_db)
    inputs = make_ingest_fixture(tmp_path, duplicate="shared_serve")
    ids = json.loads(
        _cli(capsys, "ingest", *inputs.cli_args(), "--owner-team", str(owner))
    )
    returned, attribution_rows = _persist_fixture_attribution(
        postgres_db, owner, inputs.manifest_sha256
    )
    args = [
        "metrics",
        "generate",
        "--owner-team",
        str(owner),
        "--match-context",
        str(ids["match_context_id"]),
        "--manifest-sha256",
        inputs.manifest_sha256,
    ]
    assert main([*args, "--mode", "auto"]) == 1
    assert "Auto requires a GT-free ingest scope" in capsys.readouterr().err
    assert main(args) == 1
    assert "require S3 shot_attributions" in capsys.readouterr().err

    def scoped_export(
        connection: Connection, **scope: Any
    ) -> dict[str, list[dict[str, Any]]]:
        records: dict[str, list[dict[str, Any]]] = export_records(connection, **scope)
        records["shot_attributions"] = attribution_rows
        return records

    monkeypatch.setattr(statistics_db, "export_records", scoped_export)
    build = partial(
        generate_statistics,
        postgres_db,
        owner_team_id=owner,
        match_context_id=ids["match_context_id"],
        manifest_sha256=inputs.manifest_sha256,
        outcome_gt=None,
    )
    with ThreadPoolExecutor(max_workers=2) as workers:
        pending = [workers.submit(build) for _ in range(2)]
        assert pending[0].result(timeout=120) == pending[1].result(timeout=120)

    first = _cli(capsys, *args)
    data = json.loads(first)
    assert _cli(capsys, *args) == first
    assert data["clip_count"] == 4
    assert (
        data["availability"]["points.winner_team"]["available"],
        len(data["coverage"]),
    ) == (4, 3)
    views = {
        view["ball_event_id"]: view["attribution"]
        for shot in data["shot_results"]
        for view in shot["views"]
    }
    for row in attribution_rows:
        attribution = views[row["ball_event_id"]]
        assert (
            attribution["player_missing_reason"],
            attribution["pair_missing_reason"],
            attribution["team_missing_reason"],
        ) == (
            row["identity_missing_reason"],
            row["pair_missing_reason"],
            row["scoring_team_missing_reason"],
        )
    assert (
        _find(data, "shot.count", ("team", "A"))["unknown_by_reason"][
            "no_confirmed_scoring_anchor"
        ]
        == 1
    )
    score = _find(data, "point.win_rate", ("team", "A"))
    assert (score["numerator"], score["denominator"]) == (1, 3)
    pair = _find(data, "serve.first_in_rate", ("pair", "pair-A"))
    assert (pair["numerator"], pair["denominator"]) == (1, 1)
    persisted = json.loads(
        _cli(capsys, "query", "metric_snapshots", "--id", str(pair["id"]))
    )[0]
    assert (
        persisted["filters"]["confirmation_evidence"]
        == pair["filters"]["confirmation_evidence"]
    )
    assert (
        persisted["filters"]["confirmation_evidence"]["by_numbering_basis"][
            "manual_confirmed"
        ]["adopted"]
        == 1
    )
    receiver = _find(data, "return.in_play_rate", ("player", "B2"))
    assert (receiver["value"], receiver["estimate_kind"], receiver["lower_bound"], receiver["upper_bound"]) == (None, "bounds", 0.0, 1.0)
    assert receiver["excluded_by_reason"]["outcome_dependent_confirmation"] == 1
    rate = _find(
        data,
        "conditional.shot_error_rate",
        ("player", "B1"),
        bins={"contact_height": "1.0-1.5m"},
        shot_role="return",
    )
    assert rate["source_ids"]["excluded_ball_event_ids"] == [returned]
    assert rate["source_ids"]["numerator_ball_event_ids"] == []
    assert rate["source_ids"]["denominator_ball_event_ids"] == []
    assert (
        rate["filters"]["confirmation_evidence"]["availability_reason"]
        == "outcome_dependent_confirmation"
    )
    evidence = ["metrics", "evidence", "--id", str(rate["id"])]
    output = json.loads(_cli(capsys, *evidence, "--owner-team", str(owner)))
    entry = next(
        row["record"]
        for row in output["evidence"]
        if row["group"] == "excluded_ball_event_ids"
    )
    assert entry["event"]["source_event_id"] == "e006"
    assert entry["confirmation"] == {
        "reason": "outcome_dependent_confirmation",
        "route": "annotated_net_stop",
    }
    assert entry["source"]["clip_frame"] == 21 and entry["source"][
        "global_time_s"
    ] == pytest.approx(10.7)
    assert entry["source"]["cameras"][0]["source_frame"] == 358
    assert entry["clip"]["provenance"]["scene_npz"]["path"].endswith(
        "/adopted/scene.npz"
    )
    assert entry["hitter_estimates"][0]["selected_landmark"] == "left_wrist"
    assert entry["identity_maps"][0]["global_player_id"] == "B1"
    assert entry["geometry"][0]["landing_missing_reason"] == "net_stopped"
    assert entry["net_crossings"][0]["crossing_in_net_span"] is False
    assert entry["net_crossings"][0]["used_frames_json"] == [23, 24]
    point = entry["event"]["point_id"]
    terminal_annotation = next(
        row["event"]["source_event_id"]
        for row in entry["annotation_evidence"]
        if row["event"]["point_id"] == point
    )
    assert terminal_annotation == "e007"

    rows = list(
        csv.DictReader(
            StringIO(
                _cli(capsys, *evidence, "--owner-team", str(owner), "--format", "csv")
            )
        )
    )
    assert [(row["group"], int(row["id"])) for row in rows[1:]] == [
        (row["group"], row["id"]) for row in output["evidence"]
    ]
    assert (
        next(
            json.loads(row["record"])
            for row in rows
            if row["group"] == "excluded_ball_event_ids"
        )["confirmation"]
        == entry["confirmation"]
    )
    cause = _find(
        data, "point.terminal_cause_count", ("team", "B"), terminal_cause="net_error"
    )
    pair_score = _find(data, "point.win_rate", ("pair", "pair-A"))
    for cell, group, field, key, frames in (
        (
            cause,
            "excluded_support_ball_event_ids",
            "event",
            "source_event_id",
            {"e006": 358, "e007": 364},
        ),
        (
            pair_score,
            "numerator_support_team_pair_assignment_ids",
            "assignment",
            "pair_key",
            {"pair-A": 338},
        ),
    ):
        command = (
            "metrics",
            "evidence",
            "--id",
            str(cell["id"]),
            "--owner-team",
            str(owner),
        )
        report = json.loads(_cli(capsys, *command))
        csv_rows = list(
            csv.DictReader(StringIO(_cli(capsys, *command, "--format", "csv")))
        )
        records = [row["record"] for row in report["evidence"] if row["group"] == group]
        assert [
            json.loads(row["record"]) for row in csv_rows if row["group"] == group
        ] == records
        assert [record[field]["id"] for record in records] == cell["source_ids"][group]
        assert {
            record[field][key]: record["source" if field == "event" else "start"][
                "cameras"
            ][0]["source_frame"]
            for record in records
            if record["clip"]["clip_id"].endswith("clip_009")
        } == frames
    assert main([*evidence, "--owner-team", str(other)]) == 1
    assert "requested scope" in capsys.readouterr().err
    assert main([*args[:-1], "f" * 64]) == 1
    assert "disagrees" in capsys.readouterr().err

    with postgres_db.begin() as connection:
        connection.execute(
            update(Point).where(Point.id == point).values(note="additional review")
        )
        count = len(connection.execute(select(MetricSnapshot.id)).all())
        assert count == len(data["metric_snapshots"])
    assert main([*evidence, "--owner-team", str(owner)]) == 1
    assert "does not match the current input rows" in capsys.readouterr().err
    regenerated = json.loads(_cli(capsys, *args))
    assert regenerated["generation"] != data["generation"]
    assert _find(regenerated, "point.win_rate", ("team", "A"))["id"] != score["id"]
    _cli(capsys, "db", "check")

    legacy = _find(regenerated, "point.win_rate", ("team", "A"))
    with postgres_db.begin() as connection:
        tables, policy = statistics_db.read_statistics_tables(
            connection, ids["match_context_id"], owner, "gt", None, None,
        )
        fingerprint = statistics_db._fingerprint(tables, policy, version="analytics_statistics.v18")
        filters = {**legacy["filters"], "generation": fingerprint}
        filters["confirmation_evidence"]["practical_estimate"]["version"] = "practical.v1"
        connection.execute(update(MetricSnapshot).where(MetricSnapshot.id == legacy["id"]).values(filters=filters))
    assert main(["metrics", "evidence", "--owner-team", str(owner), "--id", str(legacy["id"])]) == 1
    assert "previous generation" in capsys.readouterr().err


def test_legacy_annotation_and_snapshots_survive_upgrade_and_regenerated_export(
    postgres_db: Engine, tmp_path: Path, capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _cli(capsys, "db", "upgrade")
    owner, _ = _owners(postgres_db)
    inputs = make_ingest_fixture(tmp_path)
    ids = json.loads(
        _cli(capsys, "ingest", *inputs.cli_args(), "--owner-team", str(owner))
    )
    generate = [
        "metrics",
        "generate",
        "--owner-team",
        str(owner),
        "--match-context",
        str(ids["match_context_id"]),
        "--manifest-sha256",
        inputs.manifest_sha256,
    ]
    # Downgrade a representable GT ingest and populate the actual pre-stream tables.
    modern_policy = InputPolicy.for_mode("gt", outcome_gt=FIXTURE_GT_POLICY).to_record()
    with postgres_db.begin() as conn:
        point_ids = conn.scalars(
            select(Point.id).where(Point.match_context_id == ids["match_context_id"]).order_by(Point.id)
        ).all()
        exact_id = insert_metric_snapshot(
            conn,
            owner_team_id=owner,
            match_context_id=ids["match_context_id"],
            record=MetricRecord(
                metric_id="serve.double_fault_count", definition_version="1",
                subject_type="team", subject_id="A",
                filters={
                    "mode": "gt",
                    "input_policy": modern_policy,
                },
                bin_version=None, numerator=3, denominator=3, value=3.0,
                candidate_count=3, resolved_count=3, unknown_count=0,
                excluded_by_reason={}, status="complete", estimate_kind="exact",
                source_ids={"numerator_point_ids": list(point_ids), "denominator_point_ids": list(point_ids)},
            ),
        )
    _cli(capsys, "db", "downgrade", "0005")
    with postgres_db.connect() as conn:
        snapshots = Base.metadata.tables["metric_snapshots"]
        c2_row = conn.execute(select(snapshots).where(snapshots.c.id == exact_id)).mappings().one()
    assert not c2_row["archived"]
    assert "point_winner" not in c2_row["filters"]["input_policy"]["sources"]
    _cli(capsys, "db", "upgrade")
    archived = json.loads(_cli(capsys, "query", "metric_snapshots", "--id", str(exact_id)))[0]
    assert archived["archived"]
    c2_policy = c2_row["filters"]["input_policy"]
    assert archived["filters"] == {
        **c2_row["filters"],
        "input_policy": {
            **c2_policy,
            "sources": {fact: modern_policy["sources"][fact] for fact in c2_policy["sources"]},
        },
        "archived_by_revision": "0006",
    }
    _cli(capsys, "db", "downgrade", "0004")
    with postgres_db.begin() as conn:
        metadata = MetaData()
        events, clips, hitters, snapshots, runs = (
            Table(name, metadata, autoload_with=conn)
            for name in ("ball_events", "clips", "shot_hitter_estimates", "metric_snapshots", "ingest_runs")
        )
        conn.execute(update(runs).values(definition_version="5"))
        manifest_column = next(
            column.name for column in runs.c if column.name.endswith("_manifest_sha256")
        )
        legacy_filters = conn.scalar(select(snapshots.c.filters).where(snapshots.c.id == exact_id))
        assert legacy_filters == {"outcome_gt_policy": FIXTURE_GT_POLICY.to_json()}
        shot = conn.execute(select(events).where(events.c.source_event_id == "e004")).mappings().one()
        clip = conn.execute(select(clips).where(clips.c.id == shot["clip_id"])).mappings().one()
        # The annotation ledger can establish a particular contact in an
        # interval where the full set of contacts cannot be annotated.
        conn.execute(
            update(clips).where(clips.c.id == shot["clip_id"]).values(
                metadata_json={
                    **clip["metadata_json"],
                    "unlabelable_intervals": [
                        {"start": 15, "end": 16, "reason": "incomplete contact inventory"},
                        *clip["metadata_json"]["unlabelable_intervals"],
                    ],
                },
            )
        )
        old_hitter = conn.execute(
            hitters.insert().values(
                owner_team_id=owner, ball_event_id=shot["id"],
                rule_version=DEFAULT_THRESHOLDS.rule_version, resolution_status="unresolved",
                evidence_json={
                    "clip_id": clip["clip_id"], "source_event_id": "e004",
                    manifest_column: inputs.manifest_sha256,
                    "scene_npz_sha256": clip["scene_npz_sha256"],
                    "event_component_sha256": shot["provenance_json"]["event_component_sha256"],
                },
            ).returning(hitters.c.id)
        ).scalar_one()
        old_snapshot_ids = conn.execute(
            snapshots.insert().returning(snapshots.c.id),
            [
                {
                    "owner_team_id": owner, "match_context_id": ids["match_context_id"],
                    "metric_id": "shot.count", "definition_version": "1",
                    "subject_type": "team", "subject_id": subject,
                    "filters": {}, "numerator": count, "denominator": count,
                    "value": float(count) if count else None,
                    "candidate_count": count, "resolved_count": count, "unknown_count": 0,
                    "excluded_by_reason": {}, "status": "complete" if count else "unavailable",
                    "source_ids": {
                        "numerator_ball_event_ids": [shot["id"]],
                        "denominator_ball_event_ids": [shot["id"]],
                    } if count else {},
                }
                for subject, count in (("A", 1), ("B", 0))
            ],
        ).scalars().all()

    _cli(capsys, "db", "upgrade")
    _cli(capsys, "db", "check")
    where = ["--match-context", str(ids["match_context_id"]), "--owner-team", str(owner)]
    migrated = json.loads(_cli(capsys, "export", *where))
    assert len(migrated["event_streams"]) == 3
    stream = next(row for row in migrated["event_streams"] if row["clip_id"] == clip["id"])
    assert stream["input_sha256"] == shot["provenance_json"]["event_component_sha256"]
    assert stream["status"] == "partial"
    assert stream["coverage"] == [[0, 15], [17, 33], [35, 36]]
    events_by_id = {row["source_event_id"]: row for row in migrated["ball_events"]}
    assert events_by_id["e004"]["event_stream_id"] == stream["id"]
    assert events_by_id["e004"]["statistical_eligible"] is True
    assert events_by_id["e008"]["statistical_eligible"] is False
    hitter = json.loads(_cli(capsys, "query", "shot_hitter_estimates", "--id", str(old_hitter)))[0]
    assert hitter["evidence_json"]["source"] == "rule"
    old_ids = {exact_id: "exact", **dict(zip(old_snapshot_ids, ("exact", "unavailable"), strict=True))}
    for old_id, kind in old_ids.items():
        row = json.loads(_cli(capsys, "query", "metric_snapshots", "--id", str(old_id)))[0]
        assert row["archived"] and row["estimate_kind"] == kind
        assert row["definition_version"] == "1"
        assert row["filters"] == (legacy_filters if old_id == exact_id else {})
        assert main(["metrics", "evidence", "--id", str(old_id), "--owner-team", str(owner)]) == 1
        assert "Archived metric evidence" in capsys.readouterr().err

    data = json.loads(_cli(capsys, *generate))
    current_ids = {row["id"] for row in data["metric_snapshots"]}
    assert not current_ids.intersection(old_ids)
    exported = json.loads(_cli(capsys, "export", *where))["metric_snapshots"]
    assert {row["id"] for row in exported if row["archived"]} == old_ids.keys()
    assert {row["id"] for row in exported if not row["archived"]} == current_ids
    monkeypatch.chdir(tmp_path)
    _cli(capsys, "export", *where, "--format", "csv", "--output-dir", "replay-export")
    with (tmp_path / "replay-export" / "metric_snapshots.csv").open() as stream_csv:
        assert {int(row["id"]) for row in csv.DictReader(stream_csv)} == (
            current_ids | old_ids.keys()
        )


def test_revision_0007_archives_and_restores_a_0006_score_snapshot(
    postgres_db: Engine, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    _cli(capsys, "db", "upgrade")
    owner, _ = _owners(postgres_db)
    inputs = make_ingest_fixture(tmp_path)
    scope = json.loads(_cli(capsys, "ingest", *inputs.cli_args(), "--owner-team", str(owner)))
    table = Base.metadata.tables["metric_snapshots"]
    filters = {"mode": "gt", "input_policy": InputPolicy.for_mode("gt").to_record()}
    with postgres_db.begin() as conn:
        snapshot = conn.execute(
            table.insert().values(
                owner_team_id=owner, match_context_id=scope["match_context_id"],
                metric_id="score.break_point_saved_rate", definition_version="1",
                subject_type="team", subject_id="A", filters=filters,
                numerator=0, denominator=0, candidate_count=0, resolved_count=0,
                unknown_count=0, excluded_by_reason={}, status="unavailable",
                estimate_kind="unavailable", source_ids={},
            ).returning(table.c.id)
        ).scalar_one()

    _cli(capsys, "db", "downgrade", "0006")
    with postgres_db.connect() as conn:
        legacy_filters = conn.execute(select(table.c.filters).where(table.c.id == snapshot)).scalar_one()
    _cli(capsys, "db", "upgrade")
    [archived] = json.loads(_cli(capsys, "query", "metric_snapshots", "--id", str(snapshot)))
    assert archived["archived"]
    assert archived["filters"] == {**filters, "archived_by_revision": "0007"}
    _cli(capsys, "db", "downgrade", "0006")
    with postgres_db.connect() as conn:
        restored = conn.execute(select(table).where(table.c.id == snapshot)).mappings().one()
    assert not restored["archived"] and restored["filters"] == legacy_filters


def test_unprovable_legacy_events_require_a_new_ingest(
    postgres_db: Engine, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    _cli(capsys, "db", "upgrade")
    owner, _ = _owners(postgres_db)
    inputs = make_ingest_fixture(tmp_path)
    ingest = ["ingest", *inputs.cli_args(), "--owner-team", str(owner)]
    old = json.loads(_cli(capsys, *ingest))
    _cli(capsys, "db", "downgrade", "0004")
    with postgres_db.begin() as conn:
        events, runs = (
            Table(table, MetaData(), autoload_with=conn)
            for table in ("ball_events", "ingest_runs")
        )
        conn.execute(update(runs).values(definition_version="5"))
        conn.execute(update(events).where(events.c.source_event_id == "e004").values(provenance_json={}))
    _cli(capsys, "db", "upgrade")
    generate = [
        "metrics", "generate", "--owner-team", str(owner),
        "--manifest-sha256", inputs.manifest_sha256, "--match-context",
    ]
    assert main([*generate, str(old["match_context_id"])]) == 1
    assert "no versioned stream provenance. Reingest" in capsys.readouterr().err
    new = json.loads(_cli(capsys, *ingest))
    assert new["ingest_run_id"] != old["ingest_run_id"]
    _cli(capsys, *generate, str(new["match_context_id"]))
