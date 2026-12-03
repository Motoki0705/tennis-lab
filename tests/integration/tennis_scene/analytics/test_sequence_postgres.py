from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from alembic import command
from alembic.config import Config
from alembic.util import CommandError
from numpy.typing import NDArray
from sqlalchemy import Engine, select
from sqlalchemy.exc import IntegrityError

from src.tennis_scene.analytics.__main__ import main
from src.tennis_scene.analytics.db.models import Base
from src.tennis_scene.analytics.db.statistics import (
    generate_statistics,
    statistics_evidence,
)
from src.tennis_scene.analytics.export import export_records
from src.tennis_scene.analytics.geometry import BallTrajectory
from src.tennis_scene.analytics.identity.pairs import (
    ASSIGNMENT_VERSION,
    MAPPING_VERSION,
)
from src.tennis_scene.analytics.ingest.sequence_store import persist_annotated_sequence
from src.tennis_scene.analytics.ingest.v4_reader import V4Clip, V4Event, V4Release
from src.tennis_scene.analytics.metrics import ANNOTATED_SEQUENCE
from src.tennis_scene.analytics.point_outcome.sequence.contracts import MatchInput
from src.tennis_scene.analytics.point_outcome.sequence.meiji import (
    V6_MANIFEST,
    MeijiObservations,
)
from src.tennis_scene.analytics.point_outcome.sequence.observations import (
    ClipObservation,
    annotation_events,
)
from src.tennis_scene.analytics.point_outcome.sequence.player_evidence import (
    PlayerEvidence,
)
from src.tennis_scene.analytics.point_outcome.sequence.projection import (
    PLAYER_PINS,
    project_sequence,
)
from src.tennis_scene.analytics.profiles import SOFT_TENNIS_STANDARD
from src.tennis_scene.generate_dataset.manifest import ClipManifest
from src.utils.paths import PROJECT_ROOT
from src.utils.tennis_match import InitialCondition, MatchSetup
from src.utils.tennis_rules import ScoringRules
from src.utils.tennis_scoring import ScoreCount
from tests.integration.tennis_scene.analytics.test_postgres import (
    _access_rows,
    _graph,
    _insert,
)

pytestmark = [pytest.mark.integration, pytest.mark.postgres]


def _observations(tmp_path: Path) -> MeijiObservations:
    frames, fps = 60, 20.0
    origin = {
        "camera_id": "cam0",
        "offset_sec": 1.0,
        "source_fps": fps,
        "source_frame_start": 100,
        "source_frame_end": 159,
    }
    manifest = ClipManifest(
        tmp_path,
        "fixture",
        "video_000/replay",
        "video_000",
        "replay",
        fps,
        frames,
        30,
        20,
        ("cam0",),
        ("cam0.mp4",),
        (origin,),
    )
    coverage: NDArray[np.bool_] = np.ones(frames, dtype=np.bool_)
    events = tuple(
        V4Event(
            key, frame, "shot", "serve_overhead", "certain", 0, 1, True, True, None, {}
        )
        for key, frame in (("opening", 20), ("second", 40))
    )
    clip = V4Clip(
        manifest,
        "train",
        4.0,
        7.0,
        events,
        coverage,
        {
            "annotation_provenance": {"annotation_sha256": "a" * 64},
            "event_detection": {"sha256": "b" * 64},
            "scene_npz": {"sha256": "c" * 64},
            "unlabelable_intervals": [],
        },
    )
    track = BallTrajectory(
        np.tile([0.0, 11.0, 2.0], (frames, 1)), coverage, fps, coverage
    )
    match = MatchInput(
        MatchSetup(
            ScoringRules.soft_tennis(9), "doubles", (InitialCondition(ScoreCount()),)
        ),
        SOFT_TENNIS_STANDARD,
        (ClipObservation(clip.clip_id, 4.0, 7.0, track, annotation_events(events)),),
        "observed",
    )
    return MeijiObservations(
        match,
        V4Release(
            "fixture/v6",
            "fixture",
            "video_000",
            V6_MANIFEST,
            "d" * 64,
            1,
            1,
            (clip,),
            5,
        ),
        {"player_identity_links_sha256": "e" * 64, "v6_manifest_sha256": V6_MANIFEST},
    )


def test_sequence_upgrade_replays_candidates_and_traces_a_held_point(
    postgres_db: Engine,
    tmp_path: Path,
) -> None:
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    command.upgrade(config, "0008")
    with postgres_db.begin() as connection:
        team = _access_rows(connection)["teams"]
        gt = _graph(connection, team)
        before = export_records(
            connection, owner_team_id=team, match_context_id=gt["match_contexts"]
        )
    command.upgrade(config, "0009")
    with postgres_db.connect() as connection:
        unchanged = export_records(
            connection, owner_team_id=team, match_context_id=gt["match_contexts"]
        )
        assert unchanged == before
        assert "match_sequence_runs" not in unchanged
        assert unchanged["metric_snapshots"][0]["id"] == gt["metric_snapshots"]

    observed = _observations(tmp_path)
    projection = project_sequence(observed.match, PlayerEvidence({}, {}, {}))
    persist_kwargs = dict(identity_condition="match_default", source_head="f" * 40)
    result = persist_annotated_sequence(
        postgres_db, team, observed, projection, **persist_kwargs
    )
    assert (
        persist_annotated_sequence(
            postgres_db, team, observed, projection, **persist_kwargs
        )
        == result
    )
    with pytest.raises(ValueError, match="differs from the fixed projection"):
        persist_annotated_sequence(
            postgres_db,
            team,
            observed,
            replace(projection, rejected_groups=projection.rejected_groups + 1),
            **persist_kwargs,
        )
    match_id = result["match_context_id"]
    with postgres_db.begin() as connection:
        db = export_records(connection, owner_team_id=team, match_context_id=match_id)
        by_anchor = {row["anchor_frame"]: row for row in db["match_sequence_points"]}
        assert set(by_anchor) == {20, 40}
        assert by_anchor[20]["facts"]["score_after"]["bounds"]["points"] == [0, 1, 0, 1]
        assert set(by_anchor[20]["facts"]["winner_team"]["candidates"]) == {"A", "B"}
        assert by_anchor[20]["facts"]["winner_team"]["confirmed"] is None
        assert by_anchor[40]["point_id"] is None
        assert by_anchor[40]["facts"]["game_boundary"]["candidates"] == [False]
        assert by_anchor[40]["facts"]["game_boundary"]["confirmed"] is None
        assert (
            by_anchor[40]["facts"]["game_boundary"]["hold_reason"]
            == "point_correspondence_unresolved"
        )
        [point] = db["points"]
        assert point["winner_team"] is None
        assert point["start_frame"] == 20
        assert not any(
            attempt["ball_event_id"] == by_anchor[40]["anchor_event_id"]
            for attempt in db["serve_attempts"]
        )
        for name in (
            "match_sequence_runs",
            "match_sequence_points",
            "match_sequence_options",
            "match_sequence_transitions",
        ):
            with pytest.raises(IntegrityError), connection.begin_nested():
                table = Base.metadata.tables[name]
                connection.execute(
                    table.update()
                    .where(table.c.id == db[name][0]["id"])
                    .values(owner_team_id=999999)
                )
        [clip] = db["clips"]
        lineage = {
            "source": "auto_link",
            "links_sha256": "e" * 64,
            "benchmark_manifest_sha256": V6_MANIFEST,
            "identity_scope": "fixture/video_000",
        }
        _insert(
            connection,
            "player_identity_maps",
            owner_team_id=team,
            clip_id=clip["id"],
            start_frame=0,
            end_frame=60,
            local_player_id=1,
            mapping_version=MAPPING_VERSION,
            resolution_status="unresolved",
            evidence_json=lineage,
        )
        _insert(
            connection,
            "team_pair_assignments",
            owner_team_id=team,
            clip_id=clip["id"],
            start_frame=0,
            end_frame=60,
            assignment_version=ASSIGNMENT_VERSION,
            resolution_status="unresolved",
            evidence_json=lineage,
        )
    metrics = generate_statistics(
        postgres_db,
        match_context_id=match_id,
        owner_team_id=team,
        manifest_sha256=V6_MANIFEST,
        identity_manifest_sha256=V6_MANIFEST,
        mode=ANNOTATED_SEQUENCE,
    )
    assert len({row["metric_id"] for row in metrics["metric_snapshots"]}) == 32
    team_a = {
        row["metric_id"]: row
        for row in metrics["metric_snapshots"]
        if row["subject_type"] == "team"
        and row["subject_id"] == "A"
        and row["bin_version"] is None
    }
    played = team_a["point.played_count"]
    assert (
        played["numerator"],
        played["denominator"],
        played["unknown_count"],
        played["status"],
    ) == (1, 1, 1, "partial")
    won = team_a["point.win_rate"]
    assert (
        won["lower_bound"],
        won["upper_bound"],
        won["value"],
        won["denominator"],
    ) == (0.0, 1.0, None, 0)
    with postgres_db.connect() as connection:
        trace = statistics_evidence(
            connection, owner_team_id=team, snapshot_id=played["id"]
        )
    [held] = [
        item["record"]
        for item in trace["evidence"]
        if item["id"] == by_anchor[40]["id"]
        and item["table"] == "match_sequence_points"
    ]
    assert held["source"]["cameras"][0]["source_frame"] == 140
    assert held["events"] and held["transitions"]
    for old_mode in ("gt", "hybrid", "auto"):
        with pytest.raises(ValueError, match="own score-reference-free"):
            generate_statistics(
                postgres_db,
                match_context_id=match_id,
                owner_team_id=team,
                manifest_sha256=V6_MANIFEST,
                mode=old_mode,
            )
    with pytest.raises(CommandError, match="annotated sequence data"):
        command.downgrade(config, "0008")
    with postgres_db.connect() as connection:
        assert (
            connection.execute(
                select(Base.metadata.tables["match_sequence_runs"].c.id)
            ).scalar_one()
            == result["sequence_run_id"]
        )


@pytest.mark.parametrize(
    ("flag", "value", "message"),
    [
        ("--projects", "projects.json", "accepts pinned observations only"),
        ("--manual-supplement", "supplement.json", "accepts pinned observations only"),
        (
            "--match-settings",
            "confirmed-anchor.json",
            "accepts pinned observations only",
        ),
        (
            "--sequence-player-observations-sha256",
            PLAYER_PINS["gt_id"],
            "digest disagrees",
        ),
    ],
)
def test_sequence_ingest_rejects_incompatible_inputs(
    flag: str,
    value: str,
    message: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    args = [
        "ingest",
        "--mode",
        ANNOTATED_SEQUENCE,
        "--owner-team",
        "1",
        "--release-root",
        ".",
        "--manifest-sha256",
        V6_MANIFEST,
        "--clip-boundaries",
        "observed",
        "--sequence-identity",
        "match_default",
        "--sequence-player-observations",
        "missing.json",
        "--sequence-player-observations-sha256",
        PLAYER_PINS["match_default"],
    ]
    assert main([*args, flag, value]) == 1
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--terminal-gt", "--serve-observations"])
def test_sequence_ingest_has_no_evaluation_reference_arguments(flag: str) -> None:
    with pytest.raises(SystemExit, match="2"):
        main(
            [
                "ingest",
                "--mode",
                ANNOTATED_SEQUENCE,
                "--owner-team",
                "1",
                "--release-root",
                ".",
                flag,
                "reference",
            ]
        )
