"""PostgreSQL S1 ingest, evidence queries and replay stability."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Barrier
from typing import Any

import pytest
from sqlalchemy import Engine, func, insert, select

from src.tennis_scene.analytics.__main__ import main
from src.tennis_scene.analytics.db.models import Base
from src.tennis_scene.analytics.db.statistics import generate_statistics
from src.tennis_scene.analytics.ingest import audit, store
from src.tennis_scene.analytics.ingest.audit import prepare_ingest
from src.tennis_scene.analytics.ingest.match_reader import read_annotated_match
from src.tennis_scene.analytics.ingest.score_adapter import read_scores
from src.tennis_scene.analytics.ingest.store import persist_ingest
from src.tennis_scene.analytics.point_outcome.evaluation import Prediction, score_chains
from src.tennis_scene.analytics.point_outcome.rules import InputMode, PointOutcome
from src.tennis_scene.analytics.point_outcome.scoring import AnchorPolicy, ScoreChain
from src.tennis_scene.analytics.point_outcome.store import persist_predictions
from tests.support.tennis_scene.analytics_ingest import (
    digest,
    make_ingest_fixture,
    write_json,
)

pytestmark = [pytest.mark.integration, pytest.mark.postgres]


def _create_owner(db: Engine) -> int:
    tables = Base.metadata.tables
    organizations, teams = tables["organizations"], tables["teams"]
    with db.begin() as connection:
        org = connection.execute(
            insert(organizations)
            .values(slug="club", name="Club")
            .returning(organizations.c.id)
        ).scalar_one()
        return int(
            connection.execute(
                insert(teams)
                .values(organization_id=org, slug="data", name="Data team")
                .returning(teams.c.id)
            ).scalar_one()
        )


def _cli(capsys: pytest.CaptureFixture[str], argv: list[str]) -> str:
    status = main(argv)
    captured = capsys.readouterr()
    assert status == 0, captured.err
    output: str = captured.out
    return output


def test_predictions_replay_and_downgrade_leave_confirmed_ledger_intact(
    postgres_db: Engine,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["db", "upgrade"]) == 0
    owner = _create_owner(postgres_db)
    fixture = make_ingest_fixture(tmp_path)
    release = read_annotated_match(fixture.root, manifest_sha256=fixture.manifest_sha256)
    video = read_scores(release, fixture.match_directory, fixture.resolver())
    ingest = persist_ingest(postgres_db, owner, prepare_ingest(video, None, {}))
    run_id = ingest["ingest_run_id"]
    clips = {clip.annotated_clip.clip_id: clip for clip in video.clips}
    clip_id = next(iter(clips))
    point_table = Base.metadata.tables["points"]
    # 0005 adds the rule-point columns. Compare the columns that 0002 keeps.
    ledger = [
        column
        for column in point_table.c
        if column.name not in ("outcome_prediction_id", "evidence_json")
    ]
    assert main(["db", "downgrade", "0002"]) == 0
    with postgres_db.connect() as connection:
        before = connection.execute(select(*ledger).order_by(point_table.c.id)).all()

    assert main(["db", "upgrade"]) == 0
    assert main(["db", "check"]) == 0
    by_clip = {
        clip_id: Prediction(
            clip_id,
            "point",
            clips[clip_id].match_point_key,
            "fixture-v1",
            "annotation_oracle",
            "1" * 64,
            {"source": "fixture"},
            PointOutcome(
                "net_error",
                server_side=-1,
                winner_side=-1,
                terminal_frame=26,
                terminal_time_s=26 / 30,
                evidence_event_ids=("e006", "e007"),
                confidence="high",
            ),
        )
    }
    predictions: dict[InputMode, dict[str, Prediction]] = {"annotation_oracle": by_clip}
    scores: dict[InputMode, dict[AnchorPolicy, ScoreChain]] = {
        "annotation_oracle": score_chains(video, {clip_id}, by_clip)
    }
    args = (postgres_db, owner, run_id, video, predictions, scores)
    assert persist_predictions(*args, splits=("train",)) == {
        "point_outcome_predictions": 1,
        "point_score_predictions": 3,
    }
    export = ["export", "--ingest-run", str(run_id), "--owner-team", str(owner)]
    snapshot = _cli(capsys, export)
    persist_predictions(*args, splits=("train",))
    assert _cli(capsys, export) == snapshot
    data = json.loads(snapshot)
    prediction = data["point_outcome_predictions"][0]
    assert prediction["clip_id"] == data["points"][0]["clip_id"]
    assert (prediction["point_key"], prediction["match_point_key"]) == (
        data["points"][0]["point_key"],
        data["points"][0]["match_point_key"],
    )
    assert {
        (score["prediction_id"], score["winner_team"])
        for score in data["point_score_predictions"]
    } == {(prediction["id"], "A")}
    by_clip[clip_id] = replace(by_clip[clip_id], provenance={"source": "conflict"})
    with pytest.raises(ValueError, match="different evidence"):
        persist_predictions(*args, splits=("train",))
    assert _cli(capsys, export) == snapshot
    with pytest.raises(ValueError, match="Ingest scope"):
        persist_predictions(
            postgres_db,
            owner + 1,
            run_id,
            video,
            predictions,
            scores,
            splits=("train",),
        )
    assert main(["db", "downgrade", "0002"]) == 0
    with postgres_db.connect() as connection:
        assert (
            connection.execute(select(*ledger).order_by(point_table.c.id)).all()
            == before
        )


def test_cli_ingest_query_export_and_replay_in_postgres(
    postgres_db: Engine,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["db", "upgrade"]) == 0
    owner = _create_owner(postgres_db)
    inputs = make_ingest_fixture(tmp_path, duplicate="shared_serve")
    ingest = ["ingest", *inputs.cli_args(), "--owner-team", str(owner)]
    original = _cli(capsys, ingest)
    run = json.loads(original)
    scope = ["--ingest-run", str(run["ingest_run_id"]), "--owner-team", str(owner)]
    snapshot = _cli(capsys, ["export", *scope])
    assert _cli(capsys, ingest) == original
    assert _cli(capsys, ["export", *scope]) == snapshot
    exported = json.loads(snapshot)
    assert {
        table: len(exported[table])
        for table in ("ingest_runs", "match_contexts", "clips", "points", "ball_events")
    } == {
        "ingest_runs": 1,
        "match_contexts": 1,
        "clips": 4,
        "points": 4,
        "ball_events": 26,
    }
    assert exported["ingest_runs"][0]["manual_supplement_sha256"] is None
    points = exported["points"]
    assert points[0]["match_point_key"] == points[1]["match_point_key"]
    assert (
        points[0]["match_context_id"]
        == points[1]["match_context_id"]
        == run["match_context_id"]
    )
    assert points[2]["score_before_json"] == {"games": [0, 0], "points": [1, 0]}
    assert (points[2]["terminal_cause"], points[2]["terminal_cause_source"]) == (
        "unknown",
        "unknown",
    )
    events = _cli(capsys, ["query", "ball_events", "--owner-team", str(owner)])
    assert json.loads(events) == exported["ball_events"]
    clip = exported["clips"][0]
    assert clip["clip_id"] == "match_001/clip_009"
    event = next(
        row
        for row in exported["ball_events"]
        if row["clip_id"] == clip["id"] and row["source_event_id"] == "e003"
    )
    assert (event["adopted"], event["in_point"], event["point_id"]) == (
        True,
        False,
        None,
    )
    assert event["time_s"] == pytest.approx(7 / 30)
    assert event["provenance_json"]["event_evidence"]["old_in_point"] is False

    manual = tmp_path / "review.json"
    write_json(
        manual,
        {
            "version": 1,
            "points": [
                {
                    "clip_id": "match_001/clip_009",
                    "point_key": "point",
                    "reviewer": "Reviewer",
                    "terminal_cause": "out_wide",
                    "error_assessment": "unforced",
                    "start_frame": 0,
                    "end_frame": 30,
                    "serve_attempts": [
                        {
                            "source_event_id": "e001",
                            "serve_number": 1,
                            "replay_index": 0,
                            "result": "let",
                        },
                        {
                            "source_event_id": "e004",
                            "serve_number": 1,
                            "replay_index": 1,
                            "result": "in",
                        },
                    ],
                }
            ],
        },
    )
    with_manual = [*ingest, "--manual-supplement", str(manual)]
    new_run = json.loads(_cli(capsys, with_manual))
    assert new_run["ingest_run_id"] != run["ingest_run_id"]
    new_scope = [
        "--ingest-run",
        str(new_run["ingest_run_id"]),
        "--owner-team",
        str(owner),
    ]
    new_snapshot = _cli(capsys, ["export", *new_scope])
    new_export = json.loads(new_snapshot)
    assert new_export["ingest_runs"][0]["manual_supplement_sha256"] == digest(manual)
    for point in new_export["points"][:2]:
        assert point["match_point_key"] == points[0]["match_point_key"]
        assert point["terminal_cause"] == "out_wide"
        assert (
            point["terminal_cause_source"]
            == point["error_assessment_source"]
            == "manual_confirmed"
        )
        assert point["error_assessment"] == "unforced"
    attempts = new_export["serve_attempts"]
    reviewed, copy = new_export["points"][:2]
    assert (
        reviewed["start_frame"],
        reviewed["end_frame"],
        reviewed["completeness"],
    ) == (0, 30, "complete")
    assert (copy["start_frame"], copy["end_frame"], copy["completeness"]) == (
        None,
        None,
        "unknown",
    )
    assert [(row["result"], row["replay_index"]) for row in attempts] == [
        ("let", 0),
        ("in", 1),
    ]
    assert all(
        row["source_kind"] == "manual_confirmed"
        and row["point_id"] == new_export["points"][0]["id"]
        for row in attempts
    )
    linked = {row["id"]: row["source_event_id"] for row in new_export["ball_events"]}
    assert [linked[row["ball_event_id"]] for row in attempts] == ["e001", "e004"]
    assert json.loads(_cli(capsys, with_manual)) == new_run
    assert _cli(capsys, ["export", *new_scope]) == new_snapshot
    assert _cli(capsys, ["export", *scope]) == snapshot


def test_reingest_records_activity_without_reusing_an_unmarked_graph(
    postgres_db: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert main(["db", "upgrade"]) == 0
    owner = _create_owner(postgres_db)
    inputs = make_ingest_fixture(tmp_path)
    release = read_annotated_match(inputs.root, manifest_sha256=inputs.manifest_sha256)
    assert all(clip.provenance["inactive_ball_intervals"] == [] for clip in release.clips)
    release.clips[0].provenance["inactive_ball_intervals"] = [[2, 5]]
    batch = prepare_ingest(read_scores(release, inputs.match_directory, inputs.resolver()), None, {})
    with monkeypatch.context() as legacy:
        legacy.setattr(audit, "INGEST_DEFINITION_VERSION", "6")
        legacy.setattr(store, "INGEST_DEFINITION_VERSION", "6")
        for clip in release.clips:
            legacy.delitem(clip.provenance, "inactive_ball_intervals")
        old = persist_ingest(postgres_db, owner, batch)
    with pytest.raises(ValueError, match="Reingest"):
        generate_statistics(
            postgres_db, match_context_id=old["match_context_id"], owner_team_id=owner,
            manifest_sha256=inputs.manifest_sha256, best_estimate=True,
        )
    new = persist_ingest(postgres_db, owner, batch)
    assert new["match_context_id"] != old["match_context_id"]
    assert persist_ingest(postgres_db, owner, batch) == new
    clips = Base.metadata.tables["clips"]
    with postgres_db.connect() as connection:
        rows = connection.scalars(select(clips.c.metadata_json).where(
            clips.c.match_context_id == new["match_context_id"]
        ).order_by(clips.c.id))
        assert [row["inactive_ball_intervals"] for row in rows] == [[[2, 5]], [], []]


def test_concurrent_identical_ingests_share_one_graph(
    postgres_db: Engine, tmp_path: Path
) -> None:
    assert main(["db", "upgrade"]) == 0
    owner = _create_owner(postgres_db)
    inputs = make_ingest_fixture(tmp_path)
    release = read_annotated_match(inputs.root, manifest_sha256=inputs.manifest_sha256)
    batch = prepare_ingest(
        read_scores(release, inputs.match_directory, inputs.resolver()), None, {}
    )
    start = Barrier(2, timeout=120)

    def write() -> dict[str, Any]:
        start.wait()
        result: dict[str, Any] = persist_ingest(postgres_db, owner, batch)
        return result

    with ThreadPoolExecutor(max_workers=2) as workers:
        first, second = [workers.submit(write) for _ in range(2)]
        assert first.result(timeout=120) == second.result(timeout=120)
    counts = {
        "ingest_runs": 1,
        "match_contexts": 1,
        "clips": 3,
        "points": 3,
        "ball_events": 19,
    }
    with postgres_db.connect() as connection:
        for table, count in counts.items():
            records = Base.metadata.tables[table]
            assert connection.scalar(select(func.count()).select_from(records)) == count


def test_ingest_rejects_contradictory_manual_rows_before_any_insert(
    postgres_db: Engine,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["db", "upgrade"]) == 0
    owner = _create_owner(postgres_db)
    inputs = make_ingest_fixture(tmp_path)
    manual = tmp_path / "contradiction.json"
    write_json(
        manual,
        {
            "version": 1,
            "points": [
                {
                    "clip_id": "match_001/clip_012",
                    "point_key": "point",
                    "reviewer": "Reviewer",
                    "terminal_cause": "double_fault",
                    "serve_attempts": [{"serve_number": 2, "result": "in"}],
                }
            ],
        },
    )
    assert (
        main(
            [
                "ingest",
                *inputs.cli_args(),
                "--owner-team",
                str(owner),
                "--manual-supplement",
                str(manual),
            ]
        )
        == 1
    )
    assert "double_fault with a supplied serve sequence" in capsys.readouterr().err
    with postgres_db.connect() as connection:
        for name in (
            "ingest_runs",
            "match_contexts",
            "clips",
            "points",
            "ball_events",
            "serve_attempts",
        ):
            assert (
                connection.scalar(
                    select(func.count()).select_from(Base.metadata.tables[name])
                )
                == 0
            )


def test_ingest_persists_unresolved_identity_with_clip_local_score(
    postgres_db: Engine,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["db", "upgrade"]) == 0
    owner = _create_owner(postgres_db)
    inputs = make_ingest_fixture(
        tmp_path, duplicate="ambiguous", duplicate_split="test"
    )
    ingest = ["ingest", *inputs.cli_args(), "--owner-team", str(owner)]
    result = _cli(capsys, ingest)
    run = json.loads(result)
    assert _cli(capsys, ingest) == result
    export = json.loads(
        _cli(capsys, ["export", "--ingest-run", str(run["ingest_run_id"])])
    )
    clip = next(
        row for row in export["clips"] if row["clip_id"] == "match_001/clip_010"
    )
    assert clip["metadata_json"]["point_identity_hold"] == {
        "reason": "overlapping_same_score_without_shared_event",
        "candidate_clip_ids": ["match_001/clip_009"],
    }
    point = next(row for row in export["points"] if row["clip_id"] == clip["id"])
    assert point["match_point_key"] is None
    assert point["score_status"] == "confirmed"
    assert point["score_after_json"] == {"games": [0, 0], "points": [1, 0]}
