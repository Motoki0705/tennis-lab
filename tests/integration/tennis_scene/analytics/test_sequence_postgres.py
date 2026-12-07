from __future__ import annotations

from contextlib import ExitStack
from dataclasses import replace
from functools import partial
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import numpy as np
import pytest
from alembic import command
from alembic.config import Config
from alembic.util import CommandError
from numpy.typing import NDArray
from sqlalchemy import Connection, Engine, select
from sqlalchemy.exc import IntegrityError, ProgrammingError

from src.tennis_scene.analytics.__main__ import main
from src.tennis_scene.analytics.comparison.report import index_cells
from src.tennis_scene.analytics.comparison.sequence_baseline import project_score_prefix
from src.tennis_scene.analytics.comparison.stream_evidence import (
    read_excluded_unit_references,
    read_stream_fingerprints,
    resolve_stream_evidence,
)
from src.tennis_scene.analytics.db.geometry import _reconcile_events
from src.tennis_scene.analytics.db.models import Base
from src.tennis_scene.analytics.db.statistics import (
    _validate_sequence_projection,
    generate_statistics,
    read_statistics_tables,
    statistics_evidence,
)
from src.tennis_scene.analytics.export import export_records
from src.tennis_scene.analytics.geometry import BallTrajectory, extract_geometry
from src.tennis_scene.analytics.geometry_v4 import GeometryClip
from src.tennis_scene.analytics.identity.pairs import (
    ASSIGNMENT_VERSION,
    MAPPING_VERSION,
)
from src.tennis_scene.analytics.ingest import sequence_store
from src.tennis_scene.analytics.ingest.published_clip import PublishedClipManifest
from src.tennis_scene.analytics.ingest.sequence_store import (
    SequenceComparison,
    persist_annotated_sequence,
)
from src.tennis_scene.analytics.ingest.v4_reader import V4Clip, V4Event, V4Release
from src.tennis_scene.analytics.metrics import ANNOTATED_SEQUENCE, METRIC_DEFINITIONS
from src.tennis_scene.analytics.point_outcome import contact_timing
from src.tennis_scene.analytics.point_outcome.inputs import digest_json
from src.tennis_scene.analytics.point_outcome.rules import PointOutcome, ServeAttempt
from src.tennis_scene.analytics.point_outcome.score_candidates import CandidateStep
from src.tennis_scene.analytics.point_outcome.sequence import joint, joint_evaluation
from src.tennis_scene.analytics.point_outcome.sequence.baseline import (
    BASELINE_VERSION,
    infer_baseline,
)
from src.tennis_scene.analytics.point_outcome.sequence.contracts import (
    TERMINAL_MODES,
    ClipPrediction,
    LocalPoint,
    MatchInput,
    MatchPrediction,
    ObservedServe,
)
from src.tennis_scene.analytics.point_outcome.sequence.hypotheses import PointOption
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
    ESTIMATOR,
    PLAYER_PINS,
    project_sequence,
)
from src.tennis_scene.analytics.positioning_contract import POSITION_METRIC
from src.tennis_scene.analytics.profiles import SOFT_TENNIS_STANDARD
from src.tennis_scene.analytics.serve_conditions import SERVE_METRIC_AXES
from src.tennis_scene.analytics.shot_analysis import SHOT_ANALYSIS_METRICS
from src.tennis_scene.analytics.statistics import aggregate_cells, aggregate_statistics
from src.tennis_scene.ball_events.rules import BallEvent
from src.utils.paths import PROJECT_ROOT
from src.utils.tennis_match import InitialCondition, MatchSetup
from src.utils.tennis_rules import ScoringRules
from src.utils.tennis_scoring import ScoreCount
from tests.integration.tennis_scene.analytics.test_postgres import (
    _access_rows,
    _clip,
    _graph,
    _insert,
    _point,
)
from tests.support.knowledge_runs import c23_run_imports

pytestmark = [pytest.mark.integration, pytest.mark.postgres]


def _assessment_script(name: str):
    with c23_run_imports() as bundle:
        return run_path(str(bundle / f"{name}.py"))


def _observations(tmp_path: Path, *, clip_name: str = "replay") -> MeijiObservations:
    frames, fps = 60, 20.0
    origin = {
        "camera_id": "cam0",
        "offset_sec": 1.0,
        "source_fps": fps,
        "source_frame_start": 100,
        "source_frame_end": 159,
    }
    manifest = PublishedClipManifest(
        tmp_path,
        "fixture",
        f"video_000/{clip_name}",
        "video_000",
        clip_name,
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


def _scoped_identity(
    connection: Connection, team: int, clip_id: int, *, manifest_sha256: str = V6_MANIFEST,
) -> None:
    lineage = {
        "source": "auto_link",
        "links_sha256": "e" * 64,
        "benchmark_manifest_sha256": manifest_sha256,
        "identity_scope": "fixture/video_000",
    }
    shared = dict(
        owner_team_id=team,
        clip_id=clip_id,
        start_frame=0,
        end_frame=60,
        resolution_status="unresolved",
        evidence_json=lineage,
    )
    _insert(
        connection,
        "player_identity_maps",
        **shared,
        local_player_id=1,
        mapping_version=MAPPING_VERSION,
    )
    _insert(
        connection,
        "team_pair_assignments",
        **shared,
        assignment_version=ASSIGNMENT_VERSION,
    )


def test_terminal_modes_store_separate_idempotent_runs(
    postgres_db: Engine, tmp_path: Path,
) -> None:
    command.upgrade(Config(str(PROJECT_ROOT / "alembic.ini")), "0009")
    with postgres_db.begin() as connection:
        owner = _access_rows(connection)["teams"]
    observed = _observations(tmp_path)
    match = observed.match
    near_end = InitialCondition(ScoreCount(games=(4, 1), points=(3, 0)), "A", 1)
    match = replace(match, setup=replace(match.setup, initial=(near_end,)))
    observed = replace(observed, match=match)
    evidence = PlayerEvidence({}, {}, {})
    persist = partial(
        persist_annotated_sequence,
        postgres_db,
        owner,
        observed,
        identity_condition="match_default",
        source_head="f" * 40,
    )
    by_mode = {
        mode: persist(project_sequence(match, evidence, terminal_mode=mode, sequence_rules="legacy"))
        for mode in TERMINAL_MODES
    }
    current, complete = (by_mode[mode] for mode in TERMINAL_MODES)
    for key in ("ingest_run_id", "match_context_id", "sequence_run_id", "result_sha256"):
        assert current[key] != complete[key]

    stored = []
    for mode, receipt in by_mode.items():
        assert persist(project_sequence(match, evidence, terminal_mode=mode, sequence_rules="legacy")) == receipt
        with postgres_db.connect() as connection:
            records = export_records(
                connection, owner_team_id=owner,
                match_context_id=receipt["match_context_id"],
            )
        [run] = records["match_sequence_runs"]
        [ingest] = records["ingest_runs"]
        assert run["settings"]["terminal_mode"] == mode
        assert run["result_version"] == ingest["definition_version"] == "match_sequence.v2"
        assert run["input_sha256"] == ingest["derived_inputs_sha256"]
        stored.append(run)
    current_run, complete_run = stored
    assert current_run["input_pins"] == complete_run["input_pins"]
    assert current_run["input_sha256"] != complete_run["input_sha256"]


def test_bounded_match_holds_are_versioned_and_persist_without_transitions(
    postgres_db: Engine, tmp_path: Path,
) -> None:
    command.upgrade(Config(str(PROJECT_ROOT / "alembic.ini")), "0009")
    with postgres_db.begin() as connection:
        owner = _access_rows(connection)["teams"]
    observed = _observations(tmp_path)
    evidence = PlayerEvidence({}, {}, {})
    result = project_sequence(
        observed.match,
        evidence,
        terminal_mode="match_complete",
        sequence_rules="bounded_single_point",
    )
    persist = partial(
        persist_annotated_sequence,
        postgres_db,
        owner,
        observed,
        identity_condition="match_default",
        source_head="f" * 40,
    )
    receipt = persist(result)
    assert persist(result) == receipt
    with postgres_db.connect() as connection:
        records = export_records(
            connection,
            owner_team_id=owner,
            match_context_id=receipt["match_context_id"],
        )
    [run] = records["match_sequence_runs"]
    [point] = records["match_sequence_points"]
    assert run["result_version"] == "match_sequence.v4"
    assert run["settings"]["sequence_rules"] == "bounded_single_point"
    assert run["settings"]["sequence_rule_settings"]["clip_policy"] == "one_point_per_clip"
    assert point["point_id"] is None
    assert point["evidence"]["hold_reason"] == "one_point_per_clip_infeasible"
    assert {
        (fact["confirmed"], tuple(fact["candidates"]), fact["hold_reason"])
        for fact in point["facts"].values()
    } == {(None, (), "one_point_per_clip_infeasible")}
    for table in ("points", "serve_attempts", "match_sequence_options", "match_sequence_transitions"):
        assert not records[table]


def test_bounded_timing_keeps_the_geometry_and_statistics_on_release_frames(
    postgres_db: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    command.upgrade(Config(str(PROJECT_ROOT / "alembic.ini")), "0009")
    with postgres_db.begin() as connection:
        owner = _access_rows(connection)["teams"]
    observed = _observations(tmp_path)
    [source_clip] = observed.release.clips
    [view] = observed.match.clips
    opening, second = source_clip.events
    first_fault = replace(
        opening, source_event_id="first-net", frame=28, kind="net",
        subtype="net_fault", court_side=0,
    )
    last_fault = replace(first_fault, source_event_id="second-net", frame=50)
    raw_events = (opening, first_fault, second, last_fault)
    source_clip = replace(source_clip, events=raw_events)
    view = replace(view, events=annotation_events(raw_events))
    observed = replace(
        observed,
        match=replace(observed.match, clips=(view,)),
        release=replace(observed.release, clips=(source_clip,)),
    )
    measured = [
        BallEvent("shot", 21, 21 / view.track.fps, 1.0, {}, ()),
        BallEvent("net", 28, 28 / view.track.fps, 1.0, {}, ()),
        BallEvent("shot", 41, 41 / view.track.fps, 1.0, {}, ()),
        BallEvent("net", 49, 49 / view.track.fps, 1.0, {}, ()),
    ]
    monkeypatch.setattr(
        contact_timing, "analyze_ball_events", lambda *_: (measured, {})
    )
    projection = project_sequence(
        observed.match, PlayerEvidence({}, {}, {}),
        terminal_mode="unconstrained", sequence_rules="bounded_single_point",
    )
    candidate = next(
        row for row in projection.options
        if row["start_frame"] == 41 and row["evidence"]["serves"]
    )
    missing_serve = {
        **candidate,
        "evidence": {**candidate["evidence"], "source_event_ids": ["second-net"]},
    }
    invalid = replace(
        projection,
        options=tuple(missing_serve if row is candidate else row for row in projection.options),
    )
    with pytest.raises(ValueError, match="source_event_ids"):
        persist_annotated_sequence(
            postgres_db, owner, observed, invalid,
            identity_condition="match_default", source_head="f" * 40,
        )
    receipt = persist_annotated_sequence(
        postgres_db, owner, observed, projection,
        identity_condition="match_default", source_head="f" * 40,
    )
    with postgres_db.connect() as connection:
        tables = export_records(
            connection, owner_team_id=owner, match_context_id=receipt["match_context_id"],
        )
        [clip] = tables["clips"]
        events, _, _ = _reconcile_events(
            connection,
            owner_team_id=owner,
            clip_db_id=clip["id"],
            clip=GeometryClip(
                source_clip.clip_id, "train", "c" * 64, "a" * 64, "b" * 64,
                view.track, view.events,
            ),
        )
    [point] = tables["points"]
    [sequence] = [row for row in tables["match_sequence_points"] if row["point_id"] == point["id"]]
    assert (point["start_frame"], point["end_frame"]) == (20, 50)
    assert (sequence["facts"]["point_start"]["confirmed"], sequence["facts"]["point_end"]["confirmed"]) == (21, 49)
    assert sequence["attempts"]["second"]["frame"] == 40
    stored_candidate = next(
        row for row in tables["match_sequence_options"]
        if row["option_index"] == candidate["option_index"]
    )
    assert stored_candidate["evidence"]["observation_window"] == [41, 60]
    assert stored_candidate["evidence"]["source_event_ids"] == ["second", "second-net"]
    source_frames = {event.source_event_id: event.frame for event in events}
    assert [source_frames[key] for key in stored_candidate["evidence"]["source_event_ids"]] == [40, 50]
    assert {event.point_end_frame for event in events} == {50}
    extract_geometry(
        view.track, events, profile=SOFT_TENNIS_STANDARD, match_format="doubles"
    )
    _validate_sequence_projection(tables)


def test_sequence_comparison_scope_uses_the_same_cells_and_evidence(
    postgres_db: Engine, tmp_path: Path,
) -> None:
    command.upgrade(Config(str(PROJECT_ROOT / "alembic.ini")), "0009")
    with postgres_db.begin() as connection:
        team = _access_rows(connection)["teams"]
    observed = _observations(tmp_path)
    projection = project_sequence(observed.match, PlayerEvidence({}, {}, {}), terminal_mode="unconstrained", sequence_rules="legacy")
    indexes = []
    generations = []
    match_ids = []
    for scope in (None, SequenceComparison(BASELINE_VERSION, "1" * 64, "2" * 64)):
        estimator = None if scope is None else scope.estimator
        receipt = persist_annotated_sequence(
            postgres_db,
            team,
            observed,
            projection,
            identity_condition="match_default",
            source_head="f" * 40,
            comparison=scope,
        )
        match_id = receipt["match_context_id"]
        match_ids.append(match_id)
        with postgres_db.begin() as connection:
            database = export_records(
                connection, owner_team_id=team, match_context_id=match_id,
            )
            [sequence_run] = database["match_sequence_runs"]
            assert sequence_run["result_version"] == (
                "match_sequence.v2" if scope is None else "match_sequence.v1"
            )
            [clip] = database["clips"]
            _scoped_identity(connection, team, clip["id"])
        kwargs = {
            "match_context_id": match_id,
            "owner_team_id": team,
            "manifest_sha256": V6_MANIFEST,
            "identity_manifest_sha256": V6_MANIFEST,
            "mode": ANNOTATED_SEQUENCE,
        }
        if scope is not None:
            with pytest.raises(ValueError, match="Select the estimator"):
                generate_statistics(postgres_db, **kwargs)
        report = generate_statistics(
            postgres_db, comparison_estimator=estimator, **kwargs,
        )
        generations.append(report["generation"])
        assert {
            row["filters"].get("comparison_estimator") for row in report["metric_snapshots"]
        } == {estimator}
        with postgres_db.connect() as connection:
            tables, policy = read_statistics_tables(
                connection, match_id, team, ANNOTATED_SEQUENCE, None, None,
                comparison_estimator=estimator,
            )
            data, cells = aggregate_statistics(tables, generation=report["generation"], input_policy=policy)
            if estimator is not None:
                split = aggregate_cells(
                    tables, data,
                    scope={
                        "generation": report["generation"], "mode": ANNOTATED_SEQUENCE,
                        "input_policy": policy.to_record(), "comparison_estimator": estimator,
                    },
                    reference=True,
                    clip_subset=frozenset(clip["id"] for clip in tables["clips"]),
                )
                assert index_cells(split, tables, oracle=False) == index_cells(cells, tables, oracle=False)
            streams = read_stream_fingerprints(
                connection, match_context_id=match_id, owner_team_id=team,
            )
            units = read_excluded_unit_references(
                connection, match_context_id=match_id, owner_team_id=team,
            )
        indexes.append(resolve_stream_evidence(index_cells(cells, tables, oracle=False), streams, units))
    assert len(set(match_ids)) == len(set(generations)) == 2
    assert indexes[0] == indexes[1]


def test_comparison_replay_and_statistics_ignore_replaced_scoring_references(
    postgres_db: Engine, sql_statements: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = _observations(tmp_path)
    [clip] = original.match.clips
    clip = replace(clip, track=replace(clip.track, positions=clip.track.positions.astype(np.float32)))
    original = replace(original, match=replace(original.match, clips=(clip,)))
    command.upgrade(Config(str(PROJECT_ROOT / "alembic.ini")), "0009")
    tables = Base.metadata.tables
    with postgres_db.begin() as connection:
        team = _access_rows(connection)["teams"]
        gt = _graph(connection, team)
        clips = tables["clips"]
        connection.execute(clips.update().where(clips.c.id == gt["clips"]).values(clip_id=clip.clip_id))

    replay_inputs = _assessment_script("degraded")
    inputs = replay_inputs["ObservationInputs"](
        original,
        {clip.clip_id: SimpleNamespace(observed=SimpleNamespace(assembly_sha256="a" * 64))},
        {clip.clip_id: None},
        {clip.clip_id: 0},
        {},
    )
    case = replay_inputs["Condition"]("B4", 0.05, 42)
    reference_path = tmp_path / "projects.json"
    monkeypatch.chdir(tmp_path)
    scopes: set[int] = set()

    def record() -> tuple[str, list[tuple[str, str, str]]]:
        sql_statements.clear()
        degraded = replay_inputs["prepare_condition"](inputs, case)
        obs = degraded.observed
        assert not np.array_equal(obs.match.clips[0].track.positions, clip.track.positions)
        results = []
        for estimator, projection in (
            (ESTIMATOR, project_sequence(obs.match, PlayerEvidence({}, {}, {}), terminal_mode="unconstrained", sequence_rules="legacy")),
            (BASELINE_VERSION, project_score_prefix(obs.match, infer_baseline(obs.match))),
        ):
            receipt = persist_annotated_sequence(
                postgres_db, team, obs, projection,
                identity_condition="match_default", source_head="f" * 40,
                comparison=SequenceComparison(estimator, degraded.sha256, "2" * 64),
            )
            match = receipt["match_context_id"]
            if match not in scopes:
                with postgres_db.begin() as connection:
                    data = export_records(connection, owner_team_id=team, match_context_id=match)
                    [stored_clip] = data["clips"]
                    _scoped_identity(connection, team, stored_clip["id"])
                scopes.add(match)
            stats = generate_statistics(
                postgres_db, match_context_id=match, owner_team_id=team,
                manifest_sha256=V6_MANIFEST, identity_manifest_sha256=V6_MANIFEST,
                mode=ANNOTATED_SEQUENCE, comparison_estimator=estimator,
            )
            results.append((
                receipt["result_sha256"], stats["generation"],
                digest_json(stats["metric_snapshots"]),
            ))
        assert not any("point_outcome_gt_" in statement for statement in sql_statements)
        return degraded.sha256, results

    reference_path.write_text('{"winner_side": 1, "terminal_cause": "double_fault"}')
    before = record()
    reference_path.write_text('{"winner_side": -1, "terminal_cause": "net_error"}')
    with postgres_db.begin() as connection:
        labels = tables["point_outcome_gt_labels"]
        connection.execute(
            labels.update().where(labels.c.id == gt["point_outcome_gt_labels"])
            .values(winner_side=-1, winner_team="A", terminal_cause="net_error")
        )
    assert record() == before
    assert len(scopes) == 2


@pytest.mark.parametrize("supplied", [["opening"], []], ids=["partial", "empty"])
def test_c15_rejects_incomplete_window_contacts_before_insert(
    postgres_db: Engine, tmp_path: Path, sql_statements: list[str], supplied: list[str],
) -> None:
    command.upgrade(Config(str(PROJECT_ROOT / "alembic.ini")), "0009")
    with postgres_db.begin() as db:
        team = _access_rows(db)["teams"]
    observed = _observations(tmp_path)
    [clip] = observed.match.clips
    prediction = MatchPrediction((
        ClipPrediction(
            clip.clip_id,
            (LocalPoint(10, 50, PointOutcome(hold_reason="serve_not_observed")),),
            (CandidateStep(hold_reason="point_missing"),),
        ),
    ))
    projection = project_score_prefix(observed.match, prediction)
    [option] = projection.options
    assert option["evidence"]["source_event_ids"] == ["opening", "second"]
    incomplete = {**option, "evidence": {**option["evidence"], "source_event_ids": supplied}}
    sql_statements.clear()
    with pytest.raises(ValueError, match="source_event_ids.*adopted contacts"):
        persist_annotated_sequence(
            postgres_db, team, observed, replace(projection, options=(incomplete,)),
            identity_condition="match_default", source_head="f" * 40,
            comparison=SequenceComparison(BASELINE_VERSION, "1" * 64, "2" * 64),
        )
    assert not any(statement.lstrip().upper().startswith("INSERT") for statement in sql_statements)


def test_development_reader_cannot_select_held_out_reference(
    postgres_db: Engine,
) -> None:
    command.upgrade(Config(str(PROJECT_ROOT / "alembic.ini")), "0009")
    script = _assessment_script("development_reference")
    with postgres_db.begin() as db:
        schema = db.exec_driver_sql("SELECT current_schema()").scalar_one()
        team = _access_rows(db)["teams"]
        gt = _graph(db, team)
        match = gt["match_contexts"]
        clips = Base.metadata.tables["clips"]
        db.execute(clips.update().where(clips.c.id == gt["clips"]).values(split="test"))
        for split in ("train", "val"):
            clip = _clip(db, team, match, split)
            db.execute(clips.update().where(clips.c.id == clip).values(split=split))
            _point(db, team, match, clip, f"point-{split}", f"match-{split}")

    view_schema = f"{schema}_dev"
    url = script["provision_development_reference"](
        postgres_db, match, gt["ingest_runs"], schema=view_schema,
    )
    try:
        with ExitStack() as stack:
            db = script["connect_development_reference"](stack, url, schema=view_schema)
            assert db.exec_driver_sql(
                "SELECT split FROM points p JOIN clips c ON c.id = p.clip_id ORDER BY split"
            ).scalars().all() == ["train", "val"]
            assert db.exec_driver_sql("SELECT count(*) FROM point_outcome_gt_labels").scalar_one() == 0
            source = postgres_db.dialect.identifier_preparer.quote_identifier(schema)
            with pytest.raises(ProgrammingError) as failure:
                db.exec_driver_sql(
                    f"SELECT l.winner_team FROM {source}.point_outcome_gt_labels l "
                    f"JOIN {source}.clips c ON c.id = l.clip_id WHERE c.split = 'test'"
                )
            assert getattr(failure.value.orig, "sqlstate", None) == "42501"
        with (
            ExitStack() as stack,
            pytest.raises(ValueError, match="must only read filtered views"),
        ):
            script["connect_development_reference"](
                stack, postgres_db.url, schema=view_schema,
            )
    finally:
        quote = postgres_db.dialect.identifier_preparer.quote_identifier
        assert url.username is not None
        reader = quote(url.username)
        with postgres_db.begin() as db:
            db.exec_driver_sql(f"DROP SCHEMA {quote(view_schema)} CASCADE")
            db.exec_driver_sql(f"DROP OWNED BY {reader}")
            db.exec_driver_sql(f"DROP ROLE {reader}")


def test_assessment_refuses_changed_db_transition_with_original_generation(
    postgres_db: Engine, tmp_path: Path,
) -> None:
    command.upgrade(Config(str(PROJECT_ROOT / "alembic.ini")), "0009")
    read_scope = _assessment_script("assessment_scope")["read_verified_scope"]
    with postgres_db.begin() as db:
        team = _access_rows(db)["teams"]
    observed = _observations(tmp_path)
    projection = project_sequence(observed.match, PlayerEvidence({}, {}, {}), terminal_mode="unconstrained", sequence_rules="legacy")
    scope = persist_annotated_sequence(
        postgres_db, team, observed, projection,
        identity_condition="match_default", source_head="f" * 40,
        comparison=SequenceComparison(ESTIMATOR, "1" * 64, "2" * 64),
    )
    match_id = scope["match_context_id"]
    with postgres_db.begin() as db:
        [clip] = export_records(db, owner_team_id=team, match_context_id=match_id)["clips"]
        _scoped_identity(db, team, clip["id"])
    report = generate_statistics(
        postgres_db, match_context_id=match_id, owner_team_id=team,
        manifest_sha256=V6_MANIFEST, identity_manifest_sha256=V6_MANIFEST,
        mode=ANNOTATED_SEQUENCE, comparison_estimator=ESTIMATOR,
    )
    saved = SimpleNamespace(
        case=SimpleNamespace(label="fixture"), owner_team_id=team,
        receipt={"methods": {ESTIMATOR: {
            "scope": scope,
            "evidence": {"statistics_generation": report["generation"]},
        }}},
    )
    with postgres_db.begin() as db:
        tables, _ = read_scope(db, saved, ESTIMATOR)
        edge = next(row for row in tables["match_sequence_transitions"] if row["facts"].get("winner_team") in ("A", "B"))
        changed = "B" if edge["facts"]["winner_team"] == "A" else "A"
        edges = Base.metadata.tables["match_sequence_transitions"]
        db.execute(edges.update().where(edges.c.id == edge["id"]).values(
            facts={**edge["facts"], "winner_team": changed},
        ))
    with postgres_db.connect() as db:
        snapshots = export_records(db, owner_team_id=team, match_context_id=match_id)["metric_snapshots"]
        assert len(snapshots) == len(report["metric_snapshots"])
        assert {row["filters"]["generation"] for row in snapshots} == {report["generation"]}
        with pytest.raises(ValueError, match="DB statistics generation differs"):
            read_scope(db, saved, ESTIMATOR)


def test_c15_held_window_contacts_survive_statistics_and_evidence(
    postgres_db: Engine, tmp_path: Path,
) -> None:
    command.upgrade(Config(str(PROJECT_ROOT / "alembic.ini")), "0009")
    with postgres_db.begin() as connection:
        team = _access_rows(connection)["teams"]
    original = _observations(tmp_path)
    [label_clip] = original.release.clips
    moved, unchanged = label_clip.events
    edited_clip = replace(label_clip, events=(replace(moved, frame=23), unchanged))
    observed = replace(
        original,
        release=replace(original.release, clips=(edited_clip,)),
        match=replace(original.match, clips=(replace(original.match.clips[0], events=annotation_events(edited_clip.events)),)),
    )
    [clip] = observed.match.clips
    # The candidate covers the moved frame 23 without a confirmed serve. Frame 40 is outside.
    prediction = MatchPrediction((
        ClipPrediction(
            clip.clip_id,
            (LocalPoint(10, 30, PointOutcome(hold_reason="serve_not_observed")),),
            (CandidateStep(hold_reason="point_missing"),),
        ),
    ))
    projection = project_score_prefix(observed.match, prediction)
    comparison = SequenceComparison(BASELINE_VERSION, "1" * 64, "2" * 64)
    [option] = projection.options
    missing_sources = {
        **option,
        "evidence": {
            key: value for key, value in option["evidence"].items() if key != "source_event_ids"
        },
    }
    with pytest.raises(ValueError, match="source_event_ids"):
        persist_annotated_sequence(
            postgres_db, team, observed, replace(projection, options=(missing_sources,)),
            identity_condition="match_default", source_head="f" * 40, comparison=comparison,
        )
    receipt = persist_annotated_sequence(
        postgres_db, team, observed, projection,
        identity_condition="match_default", source_head="f" * 40, comparison=comparison,
    )
    match_id = receipt["match_context_id"]
    read_contacts = _assessment_script("scope_writer")["_db_contacts"]
    with postgres_db.begin() as connection:
        database = export_records(connection, owner_team_id=team, match_context_id=match_id)
        [stored_clip] = database["clips"]
        stored = read_contacts(connection, team, [stored_clip], {edited_clip.clip_id: edited_clip})
        assert {row["source_event_id"]: row["frame"] for row in stored[stored_clip["id"]]} == {
            "opening": 23, "second": 40,
        }
        with pytest.raises(ValueError, match="stored contacts or their coverage differ"):
            read_contacts(connection, team, [stored_clip], {label_clip.clip_id: label_clip})
        _scoped_identity(connection, team, stored_clip["id"])

    report = generate_statistics(
        postgres_db, match_context_id=match_id, owner_team_id=team,
        manifest_sha256=V6_MANIFEST, identity_manifest_sha256=V6_MANIFEST,
        mode=ANNOTATED_SEQUENCE, comparison_estimator=BASELINE_VERSION,
    )
    assert {
        view["frame"]: view["serve_context_hold"]
        for shot in report["shot_results"] for view in shot["views"]
    } == {23: "point_correspondence_unresolved", 40: None}
    [cell] = [
        row for row in report["metric_snapshots"]
        if row["metric_id"] == "point.played_count" and row["subject_type"] == "team"
        and row["subject_id"] == "A"
    ]
    with postgres_db.connect() as connection:
        trace = statistics_evidence(connection, owner_team_id=team, snapshot_id=cell["id"])
    [held] = [
        item["record"] for item in trace["evidence"] if item["table"] == "match_sequence_points"
    ]
    assert held["projection"]["point_id"] is None
    assert [item["event"]["source_event_id"] for item in held["events"]] == ["opening"]
    audit = _assessment_script("resume_c15")["read_back_c15"]
    assert audit(postgres_db, receipt, report) == (
        receipt["result_sha256"], report["generation"], [],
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
    projection = project_sequence(observed.match, PlayerEvidence({}, {}, {}), terminal_mode="unconstrained", sequence_rules="legacy")
    result = persist_annotated_sequence(
        postgres_db, team, observed, projection,
        identity_condition="match_default", source_head="f" * 40,
    )
    assert (
        persist_annotated_sequence(
            postgres_db, team, observed, projection,
            identity_condition="match_default", source_head="f" * 40,
        )
        == result
    )
    with pytest.raises(ValueError, match="differs from the fixed projection"):
        persist_annotated_sequence(
            postgres_db,
            team,
            observed,
            replace(projection, rejected_groups=projection.rejected_groups + 1),
            identity_condition="match_default",
            source_head="f" * 40,
        )
    match_id = result["match_context_id"]
    with postgres_db.begin() as connection:
        db = export_records(connection, owner_team_id=team, match_context_id=match_id)
        by_anchor = {row["anchor_frame"]: row for row in db["match_sequence_points"]}
        assert set(by_anchor) == {20, 40}
        assert by_anchor[20]["facts"]["score_after"]["bounds"]["points"] == [0, 1, 0, 1]
        assert set(by_anchor[20]["facts"]["winner_team"]["candidates"]) == {"A", "B"}
        assert set(by_anchor[20]["facts"]["server_team"]["candidates"]) == {"A", "B"}
        assert by_anchor[20]["facts"]["server_team"]["confirmed"] is None
        assert by_anchor[20]["facts"]["winner_team"]["confirmed"] is None
        [sequence] = db["match_sequence_runs"]
        assert sequence["settings"]["terminal_mode"] == "unconstrained"
        assert sequence["settings"]["opening"] == "unknown"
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
        _scoped_identity(connection, team, clip["id"])
    metrics = generate_statistics(
        postgres_db,
        match_context_id=match_id,
        owner_team_id=team,
        manifest_sha256=V6_MANIFEST,
        identity_manifest_sha256=V6_MANIFEST,
        mode=ANNOTATED_SEQUENCE,
    )
    assert {row["metric_id"] for row in metrics["metric_snapshots"]} == set(METRIC_DEFINITIONS) - {POSITION_METRIC}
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
    for row in metrics["metric_snapshots"]:
        if row["subject_type"] == "team" and row["metric_id"] in (
            "serve.point_win_rate",
            "return.point_win_rate",
        ):
            assert (
                row["lower_bound"],
                row["upper_bound"],
                row["value"],
                row["denominator"],
            ) == (0.0, 1.0, None, 0)
            units = row["filters"]["confirmation_evidence"]["excluded_units"]
            assert units[str(point["id"])]["score_candidate_outcomes"] == [
                "lost",
                "outside",
                "won",
            ]
    unreturned = team_a["shot.unreturned_point_count"]
    holds = unreturned["filters"]["confirmation_evidence"]["by_route"]["unconfirmed"][
        "unknown_by_reason"
    ]
    assert holds["point_correspondence_unresolved"] == 1
    assert (
        by_anchor[40]["id"]
        in unreturned["source_ids"]["support_match_sequence_point_ids"]
    )
    with postgres_db.connect() as connection:
        trace = statistics_evidence(
            connection, owner_team_id=team, snapshot_id=unreturned["id"]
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
    with postgres_db.begin() as connection:
        snapshots = Base.metadata.tables["metric_snapshots"]
        newer_metrics = {*SHOT_ANALYSIS_METRICS, *SERVE_METRIC_AXES}
        connection.execute(snapshots.delete().where(snapshots.c.metric_id.in_(newer_metrics)))
    with pytest.raises(CommandError, match="annotated sequence data"):
        command.downgrade(config, "0008")
    with postgres_db.connect() as connection:
        assert (
            connection.execute(
                select(Base.metadata.tables["match_sequence_runs"].c.id)
            ).scalar_one()
            == result["sequence_run_id"]
        )


_FIRST_OBSERVED_RETURN = V4Event(
    "return", 32, "shot", "groundstroke_forehand", "certain", 0, -1, True, True, None, {}
)


def _missing_opening_observations(tmp_path: Path, first: V4Event) -> MeijiObservations:
    observed = _observations(tmp_path)
    [clip] = observed.release.clips
    [local] = observed.match.clips
    events = (first, clip.events[1])
    match = replace(
        observed.match, clips=(replace(local, events=annotation_events(events)),)
    )
    return replace(
        observed,
        match=match,
        release=replace(observed.release, clips=(replace(clip, events=events),)),
    )


@pytest.mark.parametrize(
    ("first_contact", "hold_reason"),
    [
        (
            V4Event("landing", 32, "bounce", "bounce", "certain", 0, 0, True, True, None, {}),
            "point_start_unresolved",
        ),
        (_FIRST_OBSERVED_RETURN, "serve_not_observed"),
    ],
)
def test_sequence_stores_a_held_start_with_its_later_serve_anchor(
    postgres_db: Engine, tmp_path: Path, first_contact: V4Event, hold_reason: str
) -> None:
    command.upgrade(Config(str(PROJECT_ROOT / "alembic.ini")), "0009")
    observed = _missing_opening_observations(tmp_path, first_contact)
    projection = project_sequence(
        observed.match, PlayerEvidence({}, {}, {}), terminal_mode="unconstrained", sequence_rules="legacy"
    )
    with postgres_db.begin() as connection:
        team = _access_rows(connection)["teams"]
    scope = persist_annotated_sequence(
        postgres_db,
        team,
        observed,
        projection,
        identity_condition="match_default",
        source_head="f" * 40,
    )
    with postgres_db.begin() as connection:
        stored = export_records(
            connection, owner_team_id=team, match_context_id=scope["match_context_id"]
        )
        [stored_clip] = stored["clips"]
        _scoped_identity(connection, team, stored_clip["id"])
        [point] = stored["points"]
        [anchor] = [
            row for row in stored["ball_events"] if row["source_event_id"] == "second"
        ]
        [sequence] = [
            row for row in stored["match_sequence_points"]
            if row["anchor_event_id"] == anchor["id"]
        ]
        assert point["start_frame"] is None
        assert sequence["point_id"] == point["id"]
        assert sequence["anchor_frame"] == 40
        assert sequence["facts"]["point_start"]["confirmed"] is None
        assert any(
            row["status"] == "supported"
            and row["evidence"]["local_outcome"]["hold_reason"] == hold_reason
            for row in stored["match_sequence_options"]
        )

    statistics = generate_statistics(
        postgres_db,
        match_context_id=scope["match_context_id"],
        owner_team_id=team,
        manifest_sha256=V6_MANIFEST,
        identity_manifest_sha256=V6_MANIFEST,
        mode=ANNOTATED_SEQUENCE,
    )
    assert statistics["metric_snapshots"]


def test_reingest_preserves_the_previous_start_projection_generation(
    postgres_db: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    command.upgrade(Config(str(PROJECT_ROOT / "alembic.ini")), "0009")
    observed = _missing_opening_observations(tmp_path, _FIRST_OBSERVED_RETURN)
    evidence = PlayerEvidence({}, {}, {})
    with postgres_db.begin() as connection:
        owner = _access_rows(connection)["teams"]
    persist = partial(
        persist_annotated_sequence,
        postgres_db,
        owner,
        observed,
        identity_condition="match_default",
    )

    def legacy_start(graph, arc):
        opening = joint_evaluation.observed_opening(graph, arc)
        return None if opening is None else opening[0]

    with monkeypatch.context() as legacy:
        legacy.setattr(joint_evaluation, "_start_frame", legacy_start)
        legacy.setattr(sequence_store, "RESULT_VERSION", "match_sequence.v1")
        previous = project_sequence(observed.match, evidence, terminal_mode="unconstrained", sequence_rules="legacy")
        previous_scope = persist(previous, source_head="e" * 40)
    with postgres_db.begin() as connection:
        clips = Base.metadata.tables["clips"]
        clip_id = connection.execute(
            select(clips.c.id).where(clips.c.match_context_id == previous_scope["match_context_id"])
        ).scalar_one()
        _scoped_identity(connection, owner, clip_id)
        previous_records = export_records(
            connection, owner_team_id=owner,
            match_context_id=previous_scope["match_context_id"],
        )
    [previous_point] = previous_records["points"]
    [previous_run] = previous_records["match_sequence_runs"]
    assert previous_point["start_frame"] == 40
    assert previous_run["result_version"] == "match_sequence.v1"

    current = project_sequence(observed.match, evidence, terminal_mode="unconstrained", sequence_rules="legacy")
    current_scope = persist(current, source_head="f" * 40)
    assert persist(current, source_head="f" * 40) == current_scope
    for key in ("ingest_run_id", "match_context_id", "sequence_run_id", "result_sha256"):
        assert previous_scope[key] != current_scope[key]
    with postgres_db.connect() as connection:
        assert export_records(
            connection, owner_team_id=owner,
            match_context_id=previous_scope["match_context_id"],
        ) == previous_records
        previous_tables, _ = read_statistics_tables(
            connection, previous_scope["match_context_id"], owner,
            ANNOTATED_SEQUENCE, None, None,
        )
        current_records = export_records(
            connection, owner_team_id=owner,
            match_context_id=current_scope["match_context_id"],
        )
    [current_point] = current_records["points"]
    [current_run] = current_records["match_sequence_runs"]
    [current_ingest] = current_records["ingest_runs"]
    assert current_point["start_frame"] is None
    assert previous_tables["points"][0]["start_frame"] == 40
    assert current_run["result_version"] == "match_sequence.v2"
    assert current_ingest["definition_version"] == current_run["result_version"]
    assert current_run["settings"] == previous_run["settings"]
    assert current_run["input_pins"] == previous_run["input_pins"]
    assert current_run["input_sha256"] != previous_run["input_sha256"]


def test_sequence_keeps_attempt_alternatives_and_audits_the_terminal_link(
    postgres_db: Engine,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    command.upgrade(Config(str(PROJECT_ROOT / "alembic.ini")), "0009")
    observed = _observations(tmp_path)
    [clip] = observed.release.clips
    terminal = V4Event(
        "terminal", 54, "bounce", "bounce", "certain", 1, 0, True, True, None, {}
    )
    events = (*clip.events, terminal)
    setup = replace(
        observed.match.setup, initial=(InitialCondition(ScoreCount(), "A", 1),)
    )
    match = replace(
        observed.match,
        setup=setup,
        clips=(replace(observed.match.clips[0], events=annotation_events(events)),),
    )
    observed = replace(
        observed,
        match=match,
        release=replace(observed.release, clips=(replace(clip, events=events),)),
    )
    outcome = PointOutcome(
        winner_side=1,
        terminal_frame=54,
        terminal_event_id="terminal",
        deciding_contact_event_id="second",
    )
    replay = (
        ObservedServe(20, 1, None, ServeAttempt(1, 0, "let", None, "opening", None)),
        ObservedServe(
            40, 1, None, ServeAttempt(1, 1, "in", None, "second", "terminal")
        ),
    )
    second_serve = (
        ObservedServe(20, 1, None, ServeAttempt(1, 0, "fault", "net", "opening", None)),
        ObservedServe(
            40, 1, None, ServeAttempt(2, 0, "in", None, "second", "terminal")
        ),
    )
    options = tuple(
        PointOption(
            1,
            LocalPoint(20, 59, outcome, serves),
            (None, None),
            start_frame=20,
            stop_frame=60,
        )
        for serves in (replay, second_serve)
    )
    monkeypatch.setattr(joint, "clip_options", lambda *_, **__: (options,))
    projected = project_sequence(match, PlayerEvidence({}, {}, {}), terminal_mode="unconstrained", sequence_rules="legacy")
    [point] = projected.points
    assert point["facts"]["terminal_cause"]["confirmed"] is None
    assert point["facts"]["terminal_event_id"]["confirmed"] == "terminal"
    with postgres_db.begin() as connection:
        team = _access_rows(connection)["teams"]
    result = persist_annotated_sequence(
        postgres_db,
        team,
        observed,
        projected,
        identity_condition="match_default",
        source_head="f" * 40,
    )
    with postgres_db.begin() as connection:
        stored = export_records(
            connection, owner_team_id=team, match_context_id=result["match_context_id"]
        )
        [stored_clip] = stored["clips"]
        _scoped_identity(connection, team, stored_clip["id"])
        [stored_point] = stored["points"]
        assert stored_point["terminal_cause"] == "unknown"
        event_sources = {
            row["source_event_id"]: row["id"] for row in stored["ball_events"]
        }
        assert (
            stored_point["evidence_json"]["terminal_ball_event_id"]
            == event_sources["terminal"]
        )
        [stored_attempt] = [
            row
            for row in stored["serve_attempts"]
            if row["ball_event_id"] == event_sources["second"]
        ]
        assert (
            stored_attempt["serve_number"] is None and stored_attempt["result"] == "in"
        )
    metrics = generate_statistics(
        postgres_db,
        match_context_id=result["match_context_id"],
        owner_team_id=team,
        manifest_sha256=V6_MANIFEST,
        identity_manifest_sha256=V6_MANIFEST,
        mode=ANNOTATED_SEQUENCE,
    )
    for metric, alternatives in {
        "serve.first_in_rate": ["lost", "won"],
        "serve.first_point_win_rate": ["outside", "won"],
        "serve.second_point_win_rate": ["outside", "won"],
    }.items():
        [row] = [
            row
            for row in metrics["metric_snapshots"]
            if (row["metric_id"], row["subject_type"], row["subject_id"])
            == (metric, "team", "A")
        ]
        assert (
            row["lower_bound"],
            row["upper_bound"],
            row["value"],
            row["denominator"],
        ) == (0.0, 1.0, None, 0)
        units = row["filters"]["confirmation_evidence"]["excluded_units"]
        assert (
            units[str(stored_point["id"])]["score_candidate_outcomes"] == alternatives
        )

    audit = run_path(
        str(
            PROJECT_ROOT
            / "knowledge/runs/run-i3392-match-sequence-analytics/audit_db.py"
        )
    )
    expected = {
        "terminal_event_id": ["terminal", 54],
        "deciding_contact_event_id": ["second", 40],
    }
    comparison = audit["Comparison"]()
    _, _, _, _, [common], _ = audit["_read"](team, result["sequence_run_id"])
    audit["compare_common_events"](
        comparison, (clip.clip_id, 20, "opening"), expected, common
    )
    assert not comparison.mismatches
    point_table = Base.metadata.tables["points"]
    with postgres_db.begin() as connection:
        connection.execute(
            point_table.update()
            .where(point_table.c.id == stored_point["id"])
            .values(
                evidence_json={
                    key: value
                    for key, value in stored_point["evidence_json"].items()
                    if key != "terminal_ball_event_id"
                },
            )
        )
    _, _, _, _, [common], _ = audit["_read"](team, result["sequence_run_id"])
    audit["compare_common_events"](
        comparison, (clip.clip_id, 20, "opening"), expected, common
    )
    assert comparison.mismatches == {"common_point_event": 1}
    assert comparison.examples[0]["key"][-1] == "terminal_event_id"


@pytest.mark.parametrize(
    ("flag", "value", "message"),
    [
        ("--match-directory", "projects.json", "accepts pinned observations only"),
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
        (None, None, "requires --sequence-terminal-mode"),
        ("--sequence-terminal-mode", "unconstrained", "requires --sequence-rules"),
    ],
)
def test_sequence_ingest_rejects_incompatible_inputs(
    flag: str | None,
    value: str | None,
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
    if flag is not None and value is not None:
        args.extend((flag, value))
    assert main(args) == 1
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
