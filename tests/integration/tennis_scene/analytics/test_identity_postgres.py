"""Round-trip S3 with annotation ingest, a rebuilt identity input and scoped analytics."""

from __future__ import annotations

import csv
import json
from io import StringIO
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine, insert, select, update

from src.tennis_scene.analytics.__main__ import main
from src.tennis_scene.analytics.db.models import Base
from src.tennis_scene.analytics.db.positioning import read_position_rows
from src.tennis_scene.analytics.db.statistics import (
    positioning_input_sha256,
    read_statistics_tables,
)
from src.tennis_scene.analytics.hitter import DEFAULT_THRESHOLDS
from src.tennis_scene.analytics.statistics_attribution import AttributionReader
from tests.support.tennis_scene.analytics_identity import make_identity_fixture
from tests.support.tennis_scene.analytics_ingest import (
    digest,
    make_ingest_fixture,
    write_json,
)

pytestmark = [pytest.mark.integration, pytest.mark.postgres]


def _call(
    capsys: pytest.CaptureFixture[str], arguments: list[str], expected: int = 0
) -> str:
    status = main(arguments)
    captured = capsys.readouterr()
    assert status == expected, captured.err
    output: str = captured.out if not expected else captured.err
    return output


def _setup_owner(engine: Engine) -> str:
    tables = Base.metadata.tables
    organizations, teams = tables["organizations"], tables["teams"]
    with engine.begin() as conn:
        owner = conn.execute(
            insert(organizations)
            .values(slug="club", name="Club")
            .returning(organizations.c.id)
        ).scalar_one()
        return str(
            conn.execute(
                insert(teams)
                .values(organization_id=owner, slug="analytics", name="Analytics")
                .returning(teams.c.id)
            ).scalar_one()
        )


def _seed_hitters(engine: Engine) -> None:
    tables = Base.metadata.tables
    events, clips = tables["ball_events"], tables["clips"]
    track = {
        "e001": (0, 15), "e004": (0, 15), "e006": (0, 15), "e090": (0, 15), "e095": (1, 6),
    }
    with engine.begin() as conn:
        for row in conn.execute(
            select(
                events,
                clips.c.clip_id.label("dataset_clip_id"),
                clips.c.scene_npz_sha256,
                clips.c.metadata_json,
            )
            .join(clips, clips.c.id == events.c.clip_id)
            .where(events.c.source_event_id.in_(track), events.c.kind == "shot")
        ).mappings():
            index, track_id = track[row["source_event_id"]]
            evidence = {
                "source": "rule",
                "event_component_sha256": row["metadata_json"]["event_detection"][
                    "sha256"
                ],
                "scene_npz_sha256": row["scene_npz_sha256"],
            }
            if row["dataset_clip_id"].endswith("clip_010"):
                evidence["scene_npz_sha256"] = "0" * 64
            conn.execute(
                insert(tables["shot_hitter_estimates"]).values(
                    owner_team_id=row["owner_team_id"],
                    ball_event_id=row["id"],
                    rule_version=DEFAULT_THRESHOLDS.rule_version,
                    resolution_status="resolved",
                    local_player_index=index,
                    local_player_id=track_id,
                    selected_landmark="root",
                    evidence_json=evidence,
                )
            )


def _verify_export(exported: dict[str, list[dict[str, Any]]]) -> None:
    clips = {row["id"]: row["clip_id"].split("/")[-1] for row in exported["clips"]}
    attempts: dict[str, list[dict[str, Any]]] = {}
    for attempt in exported["serve_attempts"]:
        attempts.setdefault(clips[attempt["clip_id"]], []).append(attempt)
    assert [(a["serve_number"], a["result"]) for a in attempts["clip_030"]] == [
        (1, "let"),
        (1, "fault"),
        (2, "fault"),
    ]
    assert {a["source_kind"] for a in attempts["clip_009"]} == {"manual_confirmed"}
    assert attempts["clip_009"][1]["evidence_json"]["reviewer"] == "courtside"
    assert "clip_010" not in attempts

    attributions = {
        (clips[row["clip_id"]], row["source_event_id"]): row
        for row in exported["shot_attributions"]
    }
    before = attributions["clip_009", "e001"]
    gap = attributions["clip_009", "e004"]
    after = attributions["clip_009", "e006"]
    assert (
        before["global_player_id"],
        gap["global_player_id"],
        after["global_player_id"],
    ) == ("p1", None, "p4")
    assert gap["identity_missing_reason"] == "frame_global_identity_unresolved"
    assert gap["frame"] == 15 and gap["source_time_s"] == pytest.approx(10.5)
    assert before["local_player_id"] == 15 and before["local_player_index"] == 0
    maps = {row["id"]: row for row in exported["player_identity_maps"]}
    evidence = maps[before["player_identity_map_id"]]["evidence_json"]
    assert evidence["serve_root_xy_m"][str(before["frame"])] == [0.0, -6.0]
    assert str(gap["frame"]) not in evidence["serve_root_xy_m"]
    assert evidence["sidecar_row"] == {
        "clip_id": "match_001/clip_009",
        "local_player_index": 0,
    }
    assert evidence["sidecar_frame_interval_index"] == 1
    assert (
        evidence["source"] == "annotation" and evidence["margin_kind"] == "none"
    )
    assert evidence["method"] == "fixture"
    assert (
        evidence["links_sha256"]
        == maps[before["player_identity_map_id"]]["source_sha256"]
    )
    assert (
        attributions["clip_010", "e001"]["identity_missing_reason"]
        == "hitter_scene_lineage_mismatch"
    )
    assert any(
        clips[row["clip_id"]] == "clip_010"
        and row["global_player_id"] is None
        and row["evidence_json"]["identity_status"] == "unresolved"
        for row in maps.values()
    )
    other = attributions["clip_012", "e090"]
    assert (before["court_side"], other["court_side"]) == (-1, 1)
    assert before["pair_key"] == other["pair_key"] == '["p1","p3"]'
    assert before["scoring_team"] == other["scoring_team"] == "A"
    assert before["team_pair_assignment_id"] is not None

    in_gap = attributions["clip_012", "e095"]
    assert (in_gap["frame"], in_gap["pair_key"], in_gap["scoring_team"]) == (18, '["p2","p4"]', "B")
    pair = next(
        row for row in exported["team_pair_assignments"]
        if row["id"] == in_gap["team_pair_assignment_id"]
    )
    assert (pair["start_frame"], pair["end_frame"], pair["assignment_version"]) == (
        0, 36, "s3_court_pairs.v2",
    )
    assert pair["evidence_json"]["bridged_gaps"] == [{"start_frame": 18, "end_frame": 20}]


def test_identity_cli_keeps_canonical_attempts_and_frame_evidence(
    postgres_db: Engine,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _call(capsys, ["db", "upgrade"])
    owner = _setup_owner(postgres_db)
    inputs = make_ingest_fixture(tmp_path, duplicate="shared_serve")
    release = make_identity_fixture(inputs, court_gap=True)
    pin = digest(release / "manifest.json")
    manual = tmp_path / "supplement.json"
    write_json(
        manual,
        {
            "version": 1,
            "points": [
                {
                    "clip_id": "match_001/clip_009",
                    "point_key": "point",
                    "reviewer": "courtside",
                    "serve_attempts": [
                        {
                            "serve_number": 1,
                            "replay_index": 0,
                            "result": "let",
                            "source_event_id": "e001",
                        },
                        {
                            "serve_number": 1,
                            "replay_index": 1,
                            "result": "in",
                            "source_event_id": "e004",
                        },
                    ],
                }
            ],
        },
    )
    ingest = json.loads(
        _call(
            capsys,
            [
                "ingest",
                "--match-directory", str(release), "--manifest-sha256", pin,
                "--owner-team",
                owner,
                "--manual-supplement",
                str(manual),
            ],
        )
    )
    _seed_hitters(postgres_db)

    scope = ["--ingest-run", str(ingest["ingest_run_id"]), "--owner-team", owner]
    arguments = ["identity", "--match-directory", str(release), *scope, "--manifest-sha256"]
    error = _call(capsys, [*arguments, "d" * 64], expected=1)
    assert "Identity manifest SHA-256" in error or "manifest SHA-256 mismatch" in error
    original = json.loads(_call(capsys, ["export", *scope]))
    assert original["player_identity_maps"] == [] and len(original["serve_attempts"]) == 2
    arguments.append(pin)
    report = json.loads(_call(capsys, arguments))
    assert report["scoring_teams"] == {'["p1","p3"]': "A", '["p2","p4"]': "B"}
    assert not any(row["conflict"] for row in report["anchors"])
    assert len(report["clips"]) == 4
    snapshot = _call(capsys, ["export", *scope])
    exported = json.loads(snapshot)
    _verify_export(exported)

    csv_rows = list(
        csv.DictReader(
            StringIO(_call(capsys, ["attributions", *scope, "--format", "csv"]))
        )
    )
    assert len(csv_rows) == len(exported["shot_attributions"])
    assert (
        csv_rows[0]["source_event_id"]
        == exported["shot_attributions"][0]["source_event_id"]
    )
    directory = tmp_path / "csv"
    _call(capsys, ["export", *scope, "--format", "csv", "--output-dir", str(directory)])
    with (directory / "shot_attributions.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        assert list(csv.DictReader(stream)) == csv_rows

    rerun = _call(capsys, [*arguments, "--format", "csv"])
    assert (
        len(
            [row for row in csv.DictReader(StringIO(rerun)) if row["section"] == "clip"]
        )
        == 4
    )
    assert _call(capsys, ["export", *scope]) == snapshot

    pair_table = Base.metadata.tables["team_pair_assignments"]
    with postgres_db.begin() as connection:
        connection.execute(update(pair_table).values(assignment_version="s3_court_pairs.v1"))
    legacy = json.loads(_call(capsys, ["export", *scope]))
    assert legacy["shot_attributions"] == exported["shot_attributions"]

    _call(capsys, arguments)
    upgraded = json.loads(_call(capsys, ["export", *scope]))
    assert upgraded["player_identity_maps"] == legacy["player_identity_maps"]
    assert len(upgraded["team_pair_assignments"]) == len(legacy["team_pair_assignments"])
    assert {row["assignment_version"] for row in upgraded["team_pair_assignments"]} == {"s3_court_pairs.v2"}
    _verify_export(upgraded)

    clips = {row["clip_name"]: row["id"] for row in upgraded["clips"]}
    duplicate_clip, legacy_clip = clips["clip_012"], clips["clip_030"]
    with postgres_db.begin() as connection:
        current = connection.execute(
            select(pair_table).where(pair_table.c.clip_id == duplicate_clip)
        ).mappings()
        for row in list(current):
            legacy_row = {key: value for key, value in row.items()
                          if key not in ("id", "created_at", "updated_at")}
            legacy_row["assignment_version"] = "s3_court_pairs.v1"
            legacy_row["evidence_json"] = {
                key: value for key, value in row["evidence_json"].items() if key != "bridged_gaps"
            }
            connection.execute(insert(pair_table).values(**legacy_row))
        connection.execute(update(pair_table).where(pair_table.c.clip_id == legacy_clip)
                           .values(assignment_version="s3_court_pairs.v1"))

    mixed = json.loads(_call(capsys, ["export", *scope]))
    assert len(mixed["team_pair_assignments"]) == len(upgraded["team_pair_assignments"])
    assert mixed["shot_attributions"] == upgraded["shot_attributions"]
    assert {row["assignment_version"] for row in AttributionReader(mixed).pairs[legacy_clip]} == {
        "s3_court_pairs.v1"
    }
    for command in (["export"], ["read", "--mode", "strict"]):
        ledger = json.loads(_call(capsys, ["facts", *command, *scope]))
        records = [row for row in ledger["records"]
                   if row["kind"] in ("court_pair", "scoring_team")
                   and row["subject"]["clip_db_id"] == duplicate_clip]
        assert len(records) == 4
        for row in records:
            assert (row["subject"]["frame"], row["subject"]["end_frame"]) == (0, 36)
            assert row["metadata"]["assignment_version"] == "s3_court_pairs.v2"
            assert row["metadata"]["bridged_gaps"] == [{"start_frame": 18, "end_frame": 20}]
    _call(capsys, ["db", "check"])


@pytest.mark.parametrize("damage", ["coverage", "timeline"])
def test_identity_rejects_clip_002_with_changed_source_evidence(
    postgres_db: Engine,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    damage: str,
) -> None:
    _call(capsys, ["db", "upgrade"])
    owner = _setup_owner(postgres_db)
    inputs = make_ingest_fixture(tmp_path, clip_002_coverage=True)
    release = make_identity_fixture(inputs)
    pin = digest(release / "manifest.json")
    run = json.loads(_call(capsys, [
        "ingest", "--match-directory", str(release), "--manifest-sha256", pin, "--owner-team", owner,
    ]))
    root = release / "clips/clip_002"
    if damage == "coverage":
        changed = next((root / "scene/exports").glob("*/scene.npz"))
    else:
        changed = root / "clip.json"
    changed.write_bytes(changed.read_bytes() + b"unexpected bytes")
    scope = ["--ingest-run", str(run["ingest_run_id"]), "--owner-team", owner]
    error = _call(
        capsys,
        [
            "identity",
            "--match-directory",
            str(release),
            "--manifest-sha256",
            digest(release / "manifest.json"),
            *scope,
        ],
        expected=1,
    )
    assert "clip_002" in error and ("checksum mismatch" in error or "SHA-256 mismatch" in error)
    assert json.loads(_call(capsys, ["export", *scope]))["player_identity_maps"] == []


@pytest.mark.parametrize(
    "manual_prefix", [False, True], ids=["shared_second", "manual_first"]
)
def test_duplicate_point_combines_the_two_clips_at_the_shared_serve(
    postgres_db: Engine,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    manual_prefix: bool,
) -> None:
    _call(capsys, ["db", "upgrade"])
    owner = _setup_owner(postgres_db)
    inputs = make_ingest_fixture(tmp_path, duplicate="split_serves")
    release = make_identity_fixture(inputs)
    pin = digest(release / "manifest.json")
    arguments = ["ingest", "--match-directory", str(release), "--manifest-sha256", pin, "--owner-team", owner]
    if manual_prefix:
        manual = tmp_path / "manual.json"
        write_json(
            manual,
            {
                "version": 1,
                "points": [
                    {
                        "clip_id": "match_001/clip_009",
                        "point_key": "point",
                        "reviewer": "courtside",
                        "serve_attempts": [
                            {
                                "source_event_id": "e5",
                                "serve_number": 1,
                                "replay_index": 0,
                                "result": "fault",
                            }
                        ],
                    }
                ],
            },
        )
        arguments.extend(("--manual-supplement", str(manual)))
    run = json.loads(_call(capsys, arguments))
    scope = ["--ingest-run", str(run["ingest_run_id"]), "--owner-team", owner]
    original = json.loads(_call(capsys, ["export", *scope]))
    command = [
        "identity",
        "--match-directory",
        str(release),
        "--manifest-sha256",
        digest(release / "manifest.json"),
        *scope,
    ]
    _call(capsys, command)
    snapshot = _call(capsys, ["export", *scope])
    saved = json.loads(snapshot)
    clips = {row["id"]: row["clip_id"] for row in saved["clips"]}
    points = [
        p
        for p in saved["points"]
        if clips[p["clip_id"]].endswith(("clip_009", "clip_010"))
    ]
    assert points[0]["match_point_key"] == points[1]["match_point_key"]
    point_ids = {p["id"] for p in points}
    attempts = sorted(
        (a for a in saved["serve_attempts"] if a["point_id"] in point_ids),
        key=lambda a: a["serve_number"],
    )
    assert [(a["serve_number"], a["result"]) for a in attempts] == [
        (1, "fault"),
        (2, "in"),
    ]
    if manual_prefix:
        assert attempts[0]["id"] == original["serve_attempts"][0]["id"]
        assert attempts[0]["evidence_json"]["reviewer"] == "courtside"
        assert attempts[0]["source_kind"] == "manual_confirmed"
    events = {row["id"]: row["source_event_id"] for row in saved["ball_events"]}
    assert {
        events[eid] for eid in attempts[1]["evidence_json"]["evidence_ball_event_ids"]
    } == {"e20", "e2", "e4", "e7"}
    _call(capsys, command)
    assert _call(capsys, ["export", *scope]) == snapshot


def test_rebuilt_auto_link_uses_public_analytics_pipeline(
    postgres_db: Engine,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _call(capsys, ["db", "upgrade"])
    owner = _setup_owner(postgres_db)
    inputs = make_ingest_fixture(tmp_path)
    release = make_identity_fixture(inputs, rebuilt=True, automatic_only=True)
    pin = digest(release / "manifest.json")
    run = json.loads(
        _call(
            capsys,
            [
                "ingest",
                "--mode",
                "hybrid",
                "--match-directory",
                str(release),
                "--manifest-sha256",
                pin,
                "--owner-team",
                owner,
            ],
        )
    )
    scope = ["--ingest-run", str(run["ingest_run_id"]), "--owner-team", owner]
    pinned = ["--match-directory", str(release), "--manifest-sha256", pin, *scope]
    _call(capsys, ["hitter", *pinned])
    error = _call(
        capsys,
        [
            "geometry",
            "--match-directory",
            str(release),
            "--manifest-sha256",
            "a" * 64,
            *scope,
        ],
        expected=1,
    )
    assert "Match manifest SHA-256 mismatch" in error
    geometry = _call(capsys, ["geometry", *pinned])
    assert json.loads(geometry)["scene_schema_version"] == 5
    assert _call(capsys, ["geometry", *pinned]) == geometry
    _call(capsys, ["identity", *pinned])
    rows = json.loads(_call(capsys, ["attributions", *scope]))
    shot = next(row for row in rows if row["source_event_id"] == "e001")
    assert (
        shot["local_player_id"],
        shot["global_player_id"],
        shot["scoring_team"],
    ) == (115, "p1", "A")
    export = json.loads(_call(capsys, ["export", *scope]))
    clip = next(row for row in export["clips"] if row["id"] == shot["clip_id"])
    assert clip["scene_schema_version"] == 5
    assert clip["metadata_json"]["unlabelable_intervals"][-1]["start"] == 35
    estimate = next(
        row
        for row in export["shot_hitter_estimates"]
        if row["id"] == shot["hitter_estimate_id"]
    )
    assert estimate["evidence_json"]["scene_npz_sha256"] == clip["scene_npz_sha256"]
    assert (
        estimate["evidence_json"]["event_component_sha256"]
        == clip["metadata_json"]["event_detection"]["sha256"]
    )
    feature = next(
        row
        for row in export["shot_geometry_features"]
        if row["ball_event_id"] == shot["ball_event_id"]
    )
    arc = next(
        row for row in export["flight_arcs"] if row["id"] == feature["flight_arc_id"]
    )
    source = {
        "manifest_sha256": pin,
        "scene_schema_version": 5,
        "scene_npz_sha256": clip["scene_npz_sha256"],
        "event_detection_sha256": clip["metadata_json"]["event_detection"]["sha256"],
    }
    # The rebuilt fixture has a linear, constant-height track. It establishes
    # source provenance without providing a fitted racket-contact position.
    assert feature["contact_height_m"] is None
    assert "contact_height" not in feature["bins_json"]
    assert feature["quality_json"]["contact"]["fit_missing_reason"] is not None
    for row in (arc, feature):
        assert {key: row["quality_json"][key] for key in source} == source

    policy_path = tmp_path / "hybrid-policy.json"
    policy_path.write_text(json.dumps({
        "events": ["annotation"], "hitter": ["rule"], "player_id": ["auto_link"],
        "line_call": ["manual_confirmed", "derived_annotation_score"],
        "score": ["projects_json"], "point_winner": ["projects_json"],
        "terminal_cause": ["manual_confirmed", "derived_annotation_score"],
        "serve_attempt": ["manual_confirmed", "derived_annotation_score"],
    }))
    generate = [
        "metrics",
        "generate",
        "--mode", "hybrid", "--input-policy", str(policy_path),
        "--match-context",
        str(run["match_context_id"]),
        "--owner-team",
        owner,
        "--manifest-sha256",
        pin,
        "--identity-manifest-sha256",
        pin,
    ]
    # Backfilling geometry support and serve coordinates must preserve
    # previously stored positions and the original strict snapshot ID.
    maps = Base.metadata.tables["player_identity_maps"]
    shots = Base.metadata.tables["shot_geometry_features"]
    positions = Base.metadata.tables["player_position_samples"]
    assert "estimation_support" in feature["quality_json"]
    with postgres_db.begin() as conn:
        conn.execute(update(maps).values(evidence_json=maps.c.evidence_json.op("-")("serve_root_xy_m")))
        conn.execute(update(shots).values(quality_json=shots.c.quality_json.op("-")("estimation_support")))

    def position_pin() -> str:
        with postgres_db.connect() as conn:
            sources = {key: tuple(values) for key, values in json.loads(policy_path.read_bytes()).items()}
            rows, policy = read_statistics_tables(conn, run["match_context_id"], int(owner), "hybrid", sources, None)
        return positioning_input_sha256(rows, policy)

    previous_pin = position_pin()
    result = json.loads(_call(capsys, generate))
    with postgres_db.begin() as conn:
        saved_id = conn.scalar(insert(positions).values(
            owner_team_id=int(owner), match_context_id=run["match_context_id"], clip_id=clip["id"],
            input_sha256=previous_pin, phase="shot_contact", event_id=shot["ball_event_id"],
            frame=shot["frame"], slot=0, player_id="p1", side="A", winner_side="A", outcome="won",
            x=1.0, y=-4.5, zone="net_to_service_line", evidence_json={}, quality_json={},
        ).returning(positions.c.id))
    assert _call(capsys, ["geometry", *pinned]) == geometry
    current_pin = position_pin()
    with postgres_db.connect() as conn:
        [saved] = read_position_rows(conn, {"owner_team_id": int(owner), "id": run["match_context_id"]}, current_pin)
    assert saved["id"] == saved_id and saved["y"] == -4.5
    replay = json.loads(_call(capsys, generate))
    assert replay["generation"] == result["generation"]
    assert replay["metric_snapshots"] == result["metric_snapshots"]
    _call(capsys, ["identity", *pinned])
    refreshed = json.loads(_call(capsys, ["export", *scope]))
    for relation in ("player_identity_maps", "team_pair_assignments"):
        assert [r["id"] for r in refreshed[relation]] == [r["id"] for r in export[relation]]
    assert any(r["evidence_json"]["serve_root_xy_m"] for r in refreshed["player_identity_maps"])
    restored = next(r for r in refreshed["shot_geometry_features"] if r["id"] == feature["id"])
    assert restored == {**feature, "updated_at": restored["updated_at"]}
    assert position_pin() == previous_pin
    assert result["mode"] == "hybrid"
    assert result["input_policy"]["sources"]["player_id"] == ["auto_link"]
    assert "geometry" not in result["input_policy"]["sources"]["line_call"]
    assert not any(
        row["metric_id"] == "conditional.point_win_rate"
        and "contact_height" in row["filters"]["bins"]
        for row in result["metric_snapshots"]
    )
    line_cells = [
        row for row in result["metric_snapshots"]
        if row["metric_id"] == "conditional.landing_geometry_out_rate"
    ]
    assert line_cells and all(row["estimate_kind"] == "unavailable" for row in line_cells)
    assert all(not row["geometry_line_call_allowed"] for row in result["shot_results"])
    cell = next(
        row
        for row in result["metric_snapshots"]
        if row["metric_id"] == "point.win_rate" and row["subject_id"] == "A"
    )
    evidence = json.loads(
        _call(
            capsys,
            ["metrics", "evidence", "--id", str(cell["id"]), "--owner-team", owner],
        )
    )
    entry = next(
        view
        for row in evidence["evidence"]
        if row["group"] == "denominator_point_ids"
        for view in row["record"]["views"]
        if view["clip"]["clip_id"] == clip["clip_id"]
    )
    assert (
        entry["clip"]["provenance"]["scene_npz"]["sha256"] == clip["scene_npz_sha256"]
    )
    assert entry["clip"]["start"]["cameras"][0]["source_frame"] == 338

    base_path = inputs.layout.clip_scene_dir(clip["clip_name"]) / "scene.json"
    base_index = json.loads(base_path.read_bytes())
    original_archive_sha = base_index["exports"]["scene"]["files"]["scene"]["sha256"]
    original_event_sha = base_index["artifacts"]["event_detection"]["sha256"]
    assert source["scene_npz_sha256"] != original_archive_sha
    assert source["event_detection_sha256"] != original_event_sha
    tables = Base.metadata.tables
    event = next(
        row for row in export["ball_events"] if row["id"] == shot["ball_event_id"]
    )
    feature_arcs = {row["flight_arc_id"] for row in export["shot_geometry_features"]}
    crossing_arc_ids = {row["flight_arc_id"] for row in export["net_plane_crossings"]}
    crossing_arc = next(
        row
        for row in export["flight_arcs"]
        if row["clip_id"] == clip["id"] and row["id"] in crossing_arc_ids - feature_arcs
    )
    failures = {}
    for table, row, column, bad_value, error in (
        ("clips", clip, "scene_schema_version", 4, "mixes SceneResult versions"),
        (
            "ball_events",
            event,
            "provenance_json",
            {
                **event["provenance_json"],
                "event_component_sha256": original_event_sha,
            },
            "Ball event source evidence differs from ingest",
        ),
        (
            "flight_arcs",
            crossing_arc,
            "quality_json",
            {
                **crossing_arc["quality_json"],
                "event_detection_sha256": original_event_sha,
            },
            "Flight arc source evidence differs from ingest",
        ),
    ):
        relation = tables[table]
        change = relation.update().where(relation.c.id == row["id"])
        with postgres_db.begin() as conn:
            conn.execute(change.values({column: bad_value}))
        try:
            evidence_args = [
                "metrics",
                "evidence",
                "--id",
                str(cell["id"]),
                "--owner-team",
                owner,
            ]
            for action in (generate, evidence_args):
                status = main(action)
                captured = capsys.readouterr()
                if status != 1 or error not in captured.err:
                    failures[f"{table}:{action[1]}"] = (status, captured.err)
        finally:
            with postgres_db.begin() as conn:
                conn.execute(change.values({column: row[column]}))
    assert failures == {}

    features = Base.metadata.tables["shot_geometry_features"]
    with postgres_db.begin() as conn:
        conn.execute(
            features.update()
            .where(features.c.id == feature["id"])
            .values(
                quality_json={
                    **feature["quality_json"],
                    "event_detection_sha256": original_event_sha,
                }
            )
        )
    assert "Conflicting shot geometry source evidence" in _call(
        capsys, ["geometry", *pinned], expected=1
    )
    assert "S4 geometry source evidence differs from ingest" in _call(
        capsys, generate, expected=1
    )
    with postgres_db.begin() as conn:
        conn.execute(
            Base.metadata.tables["shot_hitter_estimates"]
            .update()
            .where(Base.metadata.tables["shot_hitter_estimates"].c.id == estimate["id"])
            .values(
                evidence_json={
                    **estimate["evidence_json"],
                    "scene_npz_sha256": original_archive_sha,
                    "event_component_sha256": original_event_sha,
                }
            )
        )
    rows = json.loads(_call(capsys, ["attributions", *scope]))
    stale = next(row for row in rows if row["source_event_id"] == "e001")
    assert (
        stale["global_player_id"] is None
        and stale["identity_missing_reason"] == "hitter_scene_lineage_mismatch"
    )


def test_hybrid_pins_the_match_automatic_links(
    postgres_db: Engine, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    _call(capsys, ["db", "upgrade"])
    owner = _setup_owner(postgres_db)
    inputs = make_ingest_fixture(tmp_path)
    release = make_identity_fixture(inputs, rebuilt=True, automatic_only=True)
    pin = digest(release / "manifest.json")
    links = next((release / "scene/player_identity").glob("*/player_identity_links.json"))
    gt_options = [
        "ingest", "--match-directory", str(release), "--manifest-sha256", pin, "--owner-team", owner,
    ]
    gt = json.loads(_call(capsys, gt_options))
    hybrid = json.loads(_call(capsys, [*gt_options, "--mode", "hybrid"]))
    assert hybrid["match_context_id"] != gt["match_context_id"]
    scope = ["--ingest-run", str(hybrid["ingest_run_id"]), "--owner-team", owner]
    pinned = ["--match-directory", str(release), "--manifest-sha256", pin, *scope]
    _call(capsys, ["hitter", *pinned])
    identity = json.loads(_call(capsys, ["identity", *pinned]))
    assert identity["links_sha256"] == digest(links)
    assert any(row["serve_attempts"] for row in identity["clips"])
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({
        "events": ["annotation"], "hitter": ["rule"], "player_id": ["auto_link"],
        "score": ["projects_json"], "point_winner": ["projects_json"],
        "terminal_cause": ["manual_confirmed", "derived_annotation_score"],
        "line_call": ["geometry", "manual_confirmed", "derived_annotation_score"],
        "serve_attempt": ["manual_confirmed", "derived_annotation_score"],
    }))
    report = json.loads(_call(capsys, [
        "metrics", "generate", "--mode", "hybrid", "--input-policy", str(policy),
        "--manifest-sha256", pin, "--identity-manifest-sha256", pin,
        "--owner-team", owner, "--match-context", str(hybrid["match_context_id"]),
    ]))
    assert report["input_policy"]["mode"] == "hybrid"
    assert report["estimate_kind_counts"]["reference"] > 0
    assert report["availability"]["points.winner_team"]["available"] > 0
