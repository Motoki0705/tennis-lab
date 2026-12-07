"""Run automatic analytics from observations on a database without a GT ledger."""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict, replace
from functools import partial
from importlib import import_module
from pathlib import Path
from shutil import rmtree
from typing import Any
from uuid import uuid4

import numpy as np
import pytest
from sqlalchemy import Engine, insert, select, update
from sqlalchemy.exc import IntegrityError

from src.tennis_scene.analytics.__main__ import main
from src.tennis_scene.analytics.comparison.contact_alignment import (
    align_contact_hypotheses,
)
from src.tennis_scene.analytics.comparison.contact_edits import (
    check_edited_contacts,
    delete_contacts,
)
from src.tennis_scene.analytics.comparison.inputs import FrozenRelease
from src.tennis_scene.analytics.comparison.report import compare_cells, index_cells
from src.tennis_scene.analytics.comparison.stream_evidence import (
    read_excluded_unit_references,
    read_stream_fingerprints,
    resolve_stream_evidence,
)
from src.tennis_scene.analytics.contact_refinement import REFINED_SOURCE
from src.tennis_scene.analytics.db.connection import analytics_engine
from src.tennis_scene.analytics.db.models import Base
from src.tennis_scene.analytics.db.statistics import (
    generate_statistics,
    read_statistics_tables,
)
from src.tennis_scene.analytics.events import stream_coverage
from src.tennis_scene.analytics.export import export_records
from src.tennis_scene.analytics.facts.reader import read_facts
from src.tennis_scene.analytics.geometry import (
    BallTrajectory,
    FittedRacketContact,
    GeometryEvent,
)
from src.tennis_scene.analytics.ingest.auto import (
    read_auto_identities,
    read_auto_release,
    read_settings,
)
from src.tennis_scene.analytics.ingest.auto_store import persist_auto_ingest
from src.tennis_scene.analytics.ingest.projection import project_auto_clip
from src.tennis_scene.analytics.ingest.score_adapter import read_scores
from src.tennis_scene.analytics.ingest.terminal_cause import derive_terminal_cause
from src.tennis_scene.analytics.ingest.v4_reader import (
    V4Release,
    _BenchmarkFiles,
    _read_clip,
)
from src.tennis_scene.analytics.input_policy import InputPolicy, validate_inputs
from src.tennis_scene.analytics.point_outcome import auto_point
from src.tennis_scene.analytics.point_outcome.auto_point import stored_outcome
from src.tennis_scene.analytics.point_outcome.inputs import digest_json
from src.tennis_scene.analytics.point_outcome.rules import PointOutcome
from src.tennis_scene.analytics.point_outcome.stored import (
    read_persisted_run,
)
from src.tennis_scene.analytics.profiles import resolve_profile
from src.tennis_scene.analytics.serve_conditions import SERVE_METRIC_AXES
from src.tennis_scene.analytics.shot_analysis import SHOT_ANALYSIS_METRICS
from src.tennis_scene.analytics.statistics import aggregate_statistics
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.player_identity.descriptors import ClipAppearance
from src.tennis_scene.player_identity.export import write_pipeline_identity_outputs
from src.tennis_scene.player_identity.linking import ClipDescriptors, link_players
from src.tennis_scene.player_identity.linking_config import (
    CLIP_CACHED,
    PlayerIdentityLinkingConfig,
)
from src.tennis_scene.schema import SceneResult
from src.utils.physics.ball.localization import fit_ball_event
from tests.support.tennis_scene.analytics_ingest import (
    _create_clip,
    _event,
    digest,
    make_ingest_fixture,
    read_fixture_annotation,
    write_fixture_annotation,
    write_json,
    write_sums,
)
from tests.support.tennis_scene.auto_scene import (
    FPS,
    FRAMES,
    LANDING,
    SECOND_BOUNCE,
    SERVE,
    ace_arrays,
)
from tests.support.tennis_scene.window_release import detector_window_release

pytestmark = [pytest.mark.integration, pytest.mark.postgres]
_TABLES = Base.metadata.tables


def _call(capsys: pytest.CaptureFixture[str], *args: str, expected: int = 0) -> Any:
    status = main(args)
    output = capsys.readouterr()
    assert status == expected, output.err
    return json.loads(output.out) if expected == 0 and output.out else output.err


def _owner(engine: Engine) -> str:
    with engine.begin() as connection:
        orgs, teams = _TABLES["organizations"], _TABLES["teams"]
        org = connection.scalar(
            insert(orgs).values(slug="auto", name="Auto").returning(orgs.c.id)
        )
        owner = connection.scalar(
            insert(teams)
            .values(organization_id=org, slug="auto", name="Auto")
            .returning(teams.c.id)
        )
    return str(owner)


def _observation_clip(
    root: Path, name: str, *, start: float = 10.0, held: bool = False,
) -> tuple[dict[str, Any], str, ClipDescriptors, tuple[str, object]]:
    frames = FRAMES
    row = _create_clip(root, name, start, [], [], [], num_frames=frames)
    clip_id = row["clip_id"]
    index = root / row["scene"]["path"]
    doc = json.loads(index.read_bytes())
    rmtree(index.parent)
    component = index.parent / "components/scene_assembly/one/scene_assembly.json"
    component.parent.mkdir(parents=True)

    # Track 12 serves an ace from +Y. Track 19 waits on the far half.
    arrays = ace_arrays()
    if held:
        arrays["ball_3d_valid"][LANDING - 4 :] = False
    roots, ids = arrays["player_position"], arrays["player_track_ids"]
    scene = SceneResult(
        num_frames=frames,
        fps=FPS,
        width=30,
        height=20,
        court_kp=np.zeros((1, frames, 1, 2), np.float32),
        court_vis=np.zeros((1, frames, 1), np.float32),
        player_position=roots,
        player_yaw=np.zeros((2, frames), np.float32),
        player_valid=np.ones((2, frames), bool),
        player_track_ids=ids,
        player_kp_3d=arrays["player_kp_3d"],
        player_kp_3d_vis=arrays["player_kp_3d_vis"],
        ball_3d=arrays["ball_3d"],
        ball_3d_valid=arrays["ball_3d_valid"],
        metadata={"dataset_clip_id": clip_id},
    )
    payload, arrays = ArtifactCodec(SceneResult).dump(scene, component.parent)
    write_json(
        component,
        {
            "node": "scene_assembly",
            "artifact_id": "b" * 64,
            "source_sha256": doc["source_sha256"],
            "output_schema": "scene_result",
            "output_version": 2,
            "payload": payload,
            "arrays": arrays,
        },
    )
    assembly_pin = digest(component)
    doc["artifacts"] = {
        "scene_assembly": {
            "artifact_id": "b" * 64,
            "path": str(component.relative_to(index.parent)),
            "schema": "scene_result",
            "version": 2,
            "sha256": assembly_pin,
        }
    }
    appearance = ClipAppearance(
        ids,
        ("cam0",),
        CLIP_CACHED,
        "3" * 64,
        np.eye(2, dtype=np.float64).reshape((2, 1, 1, 2)),
        np.ones((2, 1, 1), bool),
        np.ones(2, np.float64),
    )
    feature_path = index.parent / "components/player_identity_features/one/identity.json"
    feature_path.parent.mkdir(parents=True)
    payload, arrays = ArtifactCodec(ClipAppearance).dump(appearance, feature_path.parent)
    write_json(
        feature_path,
        {
            "node": "player_identity_features",
            "artifact_id": "f" * 64,
            "source_sha256": doc["source_sha256"],
            "output_schema": "clip_player_identity_features",
            "output_version": 1,
            "status": "complete",
            "dependencies": {"scene": doc["artifacts"]["scene_assembly"]},
            "payload": payload,
            "arrays": arrays,
        },
    )
    feature_ref = {
        "artifact_id": "f" * 64,
        "path": str(feature_path.relative_to(index.parent)),
        "schema": "clip_player_identity_features",
        "version": 1,
        "sha256": digest(feature_path),
    }
    doc["artifacts"]["player_identity_features"] = feature_ref
    del doc["exports"]
    write_json(index, doc)
    row["scene"]["sha256"] = digest(index)
    del row["ball_events"], row["exports"]
    return row, assembly_pin, ClipDescriptors(clip_id, start, appearance), (row["clip_json"]["sha256"], feature_ref)


def _observations(
    tmp_path: Path, *, overlapping: bool = False,
    include_held: bool = False, held_opening: bool = False,
) -> tuple[Path, str, dict[str, str], Path, str, Path]:
    root = tmp_path / "release"
    names = ["clip_000", "clip_001"] if overlapping else ["clip_000"]
    clips = [_observation_clip(root, name, held=held_opening) for name in names]
    if include_held:
        clips.append(_observation_clip(root, "clip_001", start=20.0, held=True))
    ids = [record["clip_id"] for record, _, _, _ in clips]
    manifest = root / "manifest.json"
    write_json(manifest, {
        "schema": "tennis_multiview_benchmark_v1",
        "benchmark_id": "meiji_4cam/multiview-v5",
        "scene_schema_version": 5,
        "clips": [row for row, _, _, _ in clips],
        "totals": {"clips": len(ids)},
        "splits": {
            "train": {"clips": len(ids), "clip_ids": ids},
            "val": {"clips": 0, "clip_ids": []},
            "test": {"clips": 0, "clip_ids": []},
        },
    })
    write_sums(root)
    pin = digest(manifest)
    settings = tmp_path / "settings.json"
    write_json(
        settings,
        {
            "rules": {"type": "soft_tennis", "match_games": 9},
            "match_format": "singles",
            "team_a_court_side": 1,
            "first_server": "A",
            "initial_score": {"games": [0, 0], "points": [0, 0]},
        },
    )
    config = PlayerIdentityLinkingConfig.preset("match_default")
    links = link_players(
        [descriptors for _, _, descriptors, _ in clips],
        config,
        identity_scope="meiji_4cam/video_000",
    )
    directory = tmp_path / "auto_link"
    path_pins = write_pipeline_identity_outputs(
        directory, links, config, inputs={row["clip_id"]: binding for row, _, _, binding in clips},
    )
    assert path_pins.open(directory).links["base_manifest_sha256"] != pin
    assert not list(tmp_path.rglob("projects.json"))
    assert not list(root.rglob("event_detection.json"))
    assert not (root / "identity_registry.json").exists()
    return root, pin, {row["clip_id"]: assembly for row, assembly, _, _ in clips}, directory, path_pins.links_sha256, settings


def test_detector_window_release_uses_observed_boundaries_and_scene_v2(
    postgres_db: Engine, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    _call(capsys, "db", "upgrade")
    owner = _owner(postgres_db)
    root, pin, _, links, links_pin, settings = detector_window_release(tmp_path)
    ingest = [
        "ingest", "--mode", "auto", "--owner-team", owner,
        "--release-root", str(root), "--manifest-sha256", pin,
        "--match-settings", str(settings), "--auto-identity-dir", str(links),
        "--identity-links-sha256", links_pin, "--clip-boundaries",
    ]
    assert "requires observed point boundaries" in _call(capsys, *ingest, "oracle", expected=1)
    run = _call(capsys, *ingest, "observed")
    assert run["point_inference"]["boundaries"] == "observed"
    assert _call(capsys, *ingest, "observed") == run
    where = ["--owner-team", owner, "--match-context", str(run["match_context_id"])]
    saved = _call(capsys, "export", *where)
    [clip] = saved["clips"]
    assert (clip["scene_schema_version"], clip["split"]) == (2, "unassigned")
    [point] = saved["points"]
    assert point["winner_team"] == "A"
    assert point["terminal_cause"] == "unreturned"
    [attempt] = saved["serve_attempts"]
    assert (attempt["serve_number"], attempt["result"]) == (1, "in")
    report = _call(capsys, "metrics", "generate", "--mode", "auto", *where,
                   "--manifest-sha256", pin, "--identity-manifest-sha256", pin)
    assert report["input_policy"]["oracle_clip_boundaries"] is False
    assert report["metric_snapshots"]


def test_auto_cli_accepts_unmodified_pipeline_sidecars_without_gt(
    postgres_db: Engine,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    sql_statements: list[str],
) -> None:
    _call(capsys, "db", "upgrade")
    owner = _owner(postgres_db)
    root, pin, assemblies, links, links_pin, settings = _observations(tmp_path, include_held=True)
    operator_settings = json.loads(settings.read_bytes())
    # The video starts on a break point. A's ace saves it.
    before = {"games": [0, 0], "points": [0, 3]}
    after = {"games": [0, 0], "points": [1, 3]}
    operator_settings["initial_score"] = before
    write_json(settings, {**operator_settings, "score_anchor_policy": "P2"})
    ingest = [
        "ingest",
        "--mode",
        "auto",
        "--owner-team",
        owner,
        "--release-root",
        str(root),
        "--manifest-sha256",
        pin,
        "--match-settings",
        str(settings),
        "--auto-identity-dir",
        str(links),
        "--identity-links-sha256",
        links_pin,
        "--clip-boundaries",
        "observed",
    ]
    assert "rejects match annotation and manual supplement inputs" in _call(
        capsys, *ingest, "--match-directory", "missing.json", expected=1
    )
    assert "Match settings accept only" in _call(capsys, *ingest, expected=1)
    write_json(settings, operator_settings)
    annotated = links / "player_identity_links.json"
    original = annotated.read_bytes()
    write_json(annotated, {**json.loads(original), "source": "annotation"})
    reject = [digest(annotated) if arg == links_pin else arg for arg in ingest]
    assert "source=auto_link" in _call(capsys, *reject, expected=1)
    annotated.write_bytes(original)

    run = _call(capsys, *ingest)
    assert _call(capsys, *ingest) == run
    assert run["point_inference"]["boundaries"] == "observed"
    assert run["point_inference"]["missing_reason"] is None
    assert run["score_reconstruction"]["anchor_policy"] == "P0"
    where = ["--owner-team", owner, "--match-context", str(run["match_context_id"])]
    sql_statements.clear()
    saved = _call(capsys, "export", *where)
    assert not any("point_outcome_gt_" in statement for statement in sql_statements)
    assert len(saved["event_streams"]) == 2
    clip = next(row for row in saved["clips"] if row["clip_id"] == "video_000/clip_000")
    stream = next(row for row in saved["event_streams"] if row["clip_id"] == clip["id"])
    clip_events = [row for row in saved["ball_events"] if row["clip_id"] == clip["id"]]
    assert (stream["source_kind"], stream["input_sha256"], stream["status"]) == (
        "rule",
        assemblies["video_000/clip_000"],
        "partial",
    )
    assert sorted((event["kind"], event["frame"]) for event in clip_events) == [
        ("bounce", LANDING),
        ("bounce", SECOND_BOUNCE),
        ("shot", SERVE),
    ]
    shot = next(event for event in clip_events if event["kind"] == "shot")
    assert shot["event_stream_id"] == stream["id"]
    assert shot["adopted_in_v4"] is None and shot["statistical_eligible"]
    assert 0 < shot["confidence"] < 1
    assert any(row["status"] == "crossed" for row in saved["net_plane_crossings"])
    attributed = next(
        row for row in saved["shot_attributions"] if row["ball_event_id"] == shot["id"]
    )
    assert (attributed["local_player_id"], attributed["scoring_team"]) == (12, "A")
    assert attributed["global_player_id"] == attributed["pair_key"]
    assert attributed["player_identity_map_id"] is not None

    # The state machine reads only this stream and the trajectory, and decides
    # an ace by the +Y server. Team A holds +Y in the match settings.
    [prediction] = [row for row in saved["point_outcome_predictions"] if row["clip_id"] == clip["id"]]
    [point] = [row for row in saved["points"] if row["clip_id"] == clip["id"]]
    [attempt] = [row for row in saved["serve_attempts"] if row["clip_id"] == clip["id"]]
    [held_point] = [row for row in saved["points"] if row["clip_id"] != clip["id"]]
    assert (held_point["winner_team"], held_point["terminal_cause"]) == (None, "unknown")
    assert (prediction["event_stream_id"], prediction["input_mode"]) == (
        stream["id"],
        "auto_events",
    )
    assert (prediction["terminal_cause"], prediction["winner_side"]) == ("unreturned", 1)
    assert prediction["terminal_frame"] == SECOND_BOUNCE
    assert prediction["provenance_json"]["boundaries"] == "observed"
    assert point["outcome_prediction_id"] == prediction["id"]
    assert point["match_point_key"] == "auto:video_000/clip_000:segment:0"
    assert (point["start_frame"], point["end_frame"]) == (0, SECOND_BOUNCE)
    assert (point["score_status"], point["score_source"]) == ("auto", "auto_score")
    assert (point["score_before_json"], point["score_after_json"]) == (before, after)
    score = point["evidence_json"]["score_reconstruction"]
    [transition] = score["transitions"]
    assert (transition["server"], transition["before"]["team_a_court_side"]) == ("A", 1)
    assert score["game_counts"]["after"] == {"estimate_kind": "reference", "value": [0, 0]}
    assert score["hold_reason"] is None
    assert (point["terminal_cause"], point["terminal_cause_source"]) == (
        "unreturned",
        "point_rule",
    )
    assert (point["server_team"], point["winner_team"]) == ("A", "A")
    assert point["evidence_json"]["segment"] == {
        "start": 0,
        "end": 120,
        "opening": "clip_start",
        "opening_frame": SERVE,
        "opening_side": 1,
        "merged_segments": 1,
    }
    assert point["evidence_json"]["cause_detail"] == "serve_ace"
    assert point["evidence_json"]["deciding_contact_ball_event_id"] == shot["id"]
    assert point["evidence_json"]["winner_pair_assignment_id"] is not None
    assert (attempt["ball_event_id"], attempt["point_id"]) == (shot["id"], point["id"])
    assert (attempt["serve_number"], attempt["result"], attempt["source_kind"]) == (
        1,
        "in",
        "point_rule",
    )
    assert attempt["evidence_json"]["number_reason"] == "rule_first_serve_after_clip_start"
    assert all(event["point_id"] == point["id"] for event in clip_events)
    assert shot["in_point"]

    # The stored evaluator reads the GT-free statistics scope and rebuilds the
    # rule outcome with the persisted serve frames and scoring teams.
    with postgres_db.connect() as connection:
        records = export_records(
            connection,
            ingest_run_id=run["ingest_run_id"],
            owner_team_id=int(owner),
            include_metric_snapshots=False,
            mode="auto",
        )
    persisted = read_persisted_run(records)
    assert persisted.boundaries == "observed"
    [stored] = persisted.clips["video_000/clip_000"].points
    assert stored.outcome == stored_outcome(prediction)
    assert (stored.outcome.cause_detail, stored.outcome.winner_side) == ("serve_ace", 1)
    assert [(item.frame, item.attempt.result) for item in stored.attempts] == [
        (SERVE, "in")
    ]
    assert (stored.server_team, stored.winner_team) == ("A", "A")
    policy = InputPolicy.for_mode("auto", event_source="rule", oracle=False)
    for table, change, error in (
        ("event_streams", {"coverage": [[8, SERVE]]}, "outside stream coverage"),
        ("points", {"outcome_prediction_id": None}, "must belong to a state-machine point"),
        ("points", {"winner_team": "B"}, "disagrees with the court pair"),
        ("points", {"score_after_json": before}, "score disagrees with the stored rule point"),
        ("points", {"score_source": "projects_json"}, "rejects score source"),
        ("match_contexts", {"first_server": "B"}, "match settings disagree with the ingest"),
        ("serve_attempts", {"serve_number": 2}, "differ from the cited prediction"),
    ):
        tampered = deepcopy(records)
        tampered[table][0].update(change)
        with pytest.raises(ValueError, match=error):
            validate_inputs(tampered, policy)
    with postgres_db.begin() as connection, pytest.raises(IntegrityError, match="ck_points_rule_point"):
        connection.execute(
            update(_TABLES["points"]).where(_TABLES["points"].c.id == point["id"])
            .values(score_source="projects_json")
        )

    generate = [
        "metrics",
        "generate",
        *where,
        "--manifest-sha256",
        pin,
        "--identity-manifest-sha256",
        pin,
    ]
    assert "gt requires an ingest with a pinned match annotation" in _call(
        capsys, *generate, expected=1
    )
    sql_statements.clear()
    assert "Auto input policy rejects outcome GT" in _call(
        capsys, *generate, "--mode", "auto",
        "--terminal-gt-sha256", "a" * 64,
        "--terminal-gt-sources", "ai_draft",
        "--terminal-gt-min-confidence", "high",
        expected=1,
    )
    assert not any("point_outcome_gt_" in statement for statement in sql_statements)
    sql_statements.clear()
    report = _call(capsys, *generate, "--mode", "auto")
    assert report["input_policy"]["oracle_clip_boundaries"] is False
    assert report["input_policy"]["outcome_gt"] is None
    sources = report["input_policy"]["sources"]
    assert sources["score"] == ["auto_score"]
    assert report["input_policy"]["score_anchor_policy"] == "P0"
    assert sources["events"] == ["rule"]
    assert sources["point_winner"] == sources["terminal_cause"] == ["point_rule"]
    assert sources["serve_attempt"] == ["point_rule"]
    cells = {
        (row["metric_id"], row["subject_id"], row["filters"].get("terminal_cause")): row
        for row in report["metric_snapshots"]
        if row["subject_type"] == "team" and not row["filters"].get("bins")
    }
    count = cells["shot.count", "A", None]
    assert (count["estimate_kind"], count["value"]) == ("reference", 2.0)
    assert count["filters"]["input_policy"] == report["input_policy"]
    assert report["coverage"][0]["unknown_reason"] is None

    def route(cell: dict[str, Any]) -> set[str]:
        return set(cell["filters"]["confirmation_evidence"]["by_route"])

    for metric, subject, cause, value, used in (
        ("point.played_count", "A", None, 2.0, "point_rule_segment"),
        ("point.terminal_cause_count", "B", "unreturned", 1.0, "point_rule_terminal_cause"),
    ):
        cell = cells[metric, subject, cause]
        assert (cell["estimate_kind"], cell["value"]) == ("reference", value), metric
        assert used in route(cell), metric
    for metric, subject, used in (
        ("point.win_rate", "A", "point_rule_winner"),
        ("point.win_rate", "B", "point_rule_winner"),
        ("serve.point_win_rate", "A", "point_rule_winner"),
        ("return.point_win_rate", "B", "point_rule_winner"),
        ("serve.first_in_rate", "A", "point_rule_serve_outcome"),
        ("serve.double_fault_rate", "A", "point_rule_terminal_cause"),
        ("serve.ace_rate", "A", "point_rule_terminal_cause"),
    ):
        cell = cells[metric, subject, None]
        assert (cell["estimate_kind"], cell["value"], cell["denominator"]) == (
            "bounds", None, 0,
        ), metric
        assert (cell["lower_bound"], cell["upper_bound"], cell["unknown_count"]) == (0, 1, 1)
        assert cell["source_ids"]["excluded_point_ids"] == [point["id"]]
        held = cell["filters"]["confirmation_evidence"]["excluded_units"]
        assert held[str(point["id"])]["route"] == used, metric
        assert held[str(point["id"])]["reason"] == "outcome_dependent_confirmation"
        assert str(held_point["id"]) not in held
    for metric, subject, first_outcome in (
        ("score.break_point_saved_rate", "A", "won"),
        ("score.break_point_conversion_rate", "B", "lost"),
    ):
        cell = cells[metric, subject, None]
        assert (cell["estimate_kind"], cell["value"], cell["denominator"]) == ("bounds", None, 0)
        assert (cell["lower_bound"], cell["upper_bound"]) == (0, 1)
        assert set(cell["source_ids"]["excluded_point_ids"]) == {point["id"], held_point["id"]}
        held = cell["filters"]["confirmation_evidence"]["excluded_units"]
        assert held == {
            str(p["id"]): {
                "route": "auto_pre_point_score",
                "reason": "outcome_dependent_confirmation",
                "score_candidate_outcomes": outcomes,
            }
            for p, outcomes in ((point, [first_outcome]), (held_point, ["lost", "won"]))
        }

    # A full game and reviewed error assessment are unavailable in this fixture.
    for metric, subject, reason in (
        ("game.service_win_rate", "A", "game_boundaries_unresolved"),
        ("point.forced_error_count", "B", "error_assessment_undetermined"),
        ("shot.terminal_error_rate", "A", None),
    ):
        cell = cells[metric, subject, None]
        assert cell["estimate_kind"] == "unavailable", metric
        if reason is not None:
            assert reason in cell["unknown_by_reason"], metric
    evidence = _call(
        capsys, "metrics", "evidence", "--owner-team", owner, "--id", str(count["id"])
    )
    assert evidence["evidence"][0]["record"]["event_stream"]["id"] == stream["id"]
    assert sql_statements
    assert not any("point_outcome_gt_" in statement for statement in sql_statements)
    winner_cell = cells["point.win_rate", "A", None]
    evidence = _call(
        capsys, "metrics", "evidence", "--owner-team", owner, "--id", str(winner_cell["id"])
    )
    views = [item["record"]["views"][0] for item in evidence["evidence"]]
    assert views
    assert all(view["outcome_prediction"]["id"] == prediction["id"] for view in views)
    assert all(view["event_stream"]["id"] == stream["id"] for view in views)
    saved_break = cells["score.break_point_saved_rate", "A", None]
    evidence = _call(
        capsys, "metrics", "evidence", "--owner-team", owner, "--id", str(saved_break["id"])
    )
    [view] = next(
        row["record"]["views"]
        for row in evidence["evidence"]
        if row["group"] == "excluded_point_ids" and row["id"] == point["id"]
    )
    assert view["point"]["score_source"] == "auto_score"
    assert view["point"]["evidence_json"]["score_reconstruction"] == score
    assert _call(capsys, *generate, "--mode", "auto") == report
    _call(capsys, "db", "check")
    replay = partial(
        generate_statistics,
        postgres_db,
        match_context_id=run["match_context_id"],
        owner_team_id=int(owner),
        manifest_sha256=pin,
        identity_manifest_sha256=pin,
        mode="auto",
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert [
            json.loads(json.dumps(result))
            for result in pool.map(lambda _: replay(), range(2))
        ] == [report, report]

    # Clear the 0011 and 0012 snapshots so the downgrade reaches the Auto score guard.
    newer_metrics = SHOT_ANALYSIS_METRICS | SERVE_METRIC_AXES.keys()
    with postgres_db.begin() as connection:
        snapshots = Base.metadata.tables["metric_snapshots"]
        connection.execute(snapshots.delete().where(snapshots.c.metric_id.in_(newer_metrics)))
    refusal = _call(capsys, "db", "downgrade", "0006", expected=1)
    assert "Cannot downgrade analytics to 0006 without losing data" in refusal
    assert "Auto score ingests: 1" in refusal
    assert "automatic scores: 1" in refusal
    assert "snapshots using Auto scores or new definitions:" in refusal

    # Oracle evaluation has its own scope and also holds a conflicting server.
    oracle = [*ingest[:-1], "oracle"]
    write_json(settings, {**operator_settings, "first_server": "B"})
    evaluation = _call(capsys, *oracle)
    assert evaluation["ingest_run_id"] != run["ingest_run_id"]
    assert evaluation["point_inference"]["boundaries"] == "oracle_clip"
    found = _call(
        capsys,
        "export",
        "--owner-team",
        owner,
        "--match-context",
        str(evaluation["match_context_id"]),
    )
    point = next(row for row in found["points"] if row["match_point_key"] == "auto:video_000/clip_000:point")
    held_point = next(row for row in found["points"] if row["match_point_key"] == "auto:video_000/clip_001:point")
    assert held_point["evidence_json"]["score_reconstruction"]["hold_reason"] == "score_chain_interrupted"
    assert (point["terminal_cause"], point["winner_team"]) == ("unreturned", "A")
    assert point["score_status"] == "unknown" and point["score_after_json"] is None
    score = point["evidence_json"]["score_reconstruction"]
    assert (score["observations"]["service"]["team"], score["hold_reason"]) == (
        "A", "score_server_conflict",
    )

    # Even a row inserted directly in the correct scope must carry permitted provenance.
    with postgres_db.begin() as conn:
        table = _TABLES["player_identity_maps"]
        map_id = attributed["player_identity_map_id"]
        conn.execute(
            update(table)
            .where(table.c.id == map_id)
            .values(evidence_json={"source": "annotation"})
        )
    assert "rejects player_id source 'annotation'" in _call(
        capsys, *generate, "--mode", "auto", expected=1
    )

    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    row = manifest["clips"][0]
    index_path = root / row["scene"]["path"]
    index = json.loads(index_path.read_bytes())
    assembly_ref = index["artifacts"]["scene_assembly"]
    assembly_path = index_path.parent / assembly_ref["path"]
    descriptor = json.loads(assembly_path.read_bytes())
    write_json(assembly_path, {**descriptor, "fixture_revision": 2})
    assembly_ref["sha256"] = digest(assembly_path)
    write_json(index_path, index)
    row["scene"]["sha256"] = digest(index_path)
    write_json(manifest_path, manifest)
    write_sums(root)
    changed_release = [digest(manifest_path) if arg == pin else arg for arg in ingest]
    assert "Identity features do not bind the active scene_assembly" in _call(
        capsys, *changed_release, expected=1
    )


def test_held_rule_winner_produces_a_score_rate_interval_without_gt(
    postgres_db: Engine,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    sql_statements: list[str],
) -> None:
    _call(capsys, "db", "upgrade")
    owner = _owner(postgres_db)
    root, pin, _, links, links_pin, settings = _observations(tmp_path, held_opening=True)
    write_json(settings, {
        **json.loads(settings.read_bytes()),
        "initial_score": {"games": [0, 0], "points": [0, 3]},
    })
    auto = _call(
        capsys, "ingest", "--mode", "auto", "--owner-team", owner,
        "--release-root", str(root), "--manifest-sha256", pin,
        "--match-settings", str(settings), "--auto-identity-dir", str(links),
        "--identity-links-sha256", links_pin, "--clip-boundaries", "observed",
    )
    sql_statements.clear()
    run = _call(
        capsys, "metrics", "generate", "--mode", "auto", "--owner-team", owner,
        "--match-context", str(auto["match_context_id"]), "--manifest-sha256", pin,
        "--identity-manifest-sha256", pin,
    )
    bound = next(
        row for row in run["metric_snapshots"]
        if (row["metric_id"], row["subject_type"], row["subject_id"])
        == ("score.break_point_conversion_rate", "team", "B")
    )
    assert (bound["estimate_kind"], bound["value"], bound["lower_bound"], bound["upper_bound"]) == (
        "bounds", None, 0.0, 1.0,
    )
    assert bound["excluded_by_reason"] == {"outcome_dependent_confirmation": 1}
    report = _call(capsys, "metrics", "evidence", "--owner-team", owner, "--id", str(bound["id"]))
    [view] = next(item["record"]["views"] for item in report["evidence"] if item["group"] == "excluded_point_ids")
    row = view["point"]
    assert row["winner_team"] is None and row["score_status"] == "unknown"
    score = row["evidence_json"]["score_reconstruction"]
    assert {edge["winner"] for edge in score["transitions"]} == {"A", "B"}
    assert score["game_counts"]["after"] == {
        "estimate_kind": "bounds", "lower_bound": [0, 0], "upper_bound": [0, 1],
    }
    assert not any("point_outcome_gt_" in statement for statement in sql_statements)


def test_projected_contact_and_ball_conditions_use_the_same_database_and_cell_keys(
    postgres_db: Engine,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    sql_statements: list[str],
) -> None:
    _call(capsys, "db", "upgrade")
    owner = int(_owner(postgres_db))
    root, pin, _, links, links_pin, settings_path = _observations(tmp_path)
    settings = read_settings(settings_path)
    sidecars = read_auto_identities(links, links_pin)
    release = read_auto_release(root, pin, settings, sidecars)
    [clip] = release.clips
    assert clip.stream.producer == REFINED_SOURCE
    originally_available = clip.observed.arrays["ball_3d_valid"]
    positions = clip.observed.arrays["ball_3d"]
    unedited = project_auto_clip(
        clip, trajectory=BallTrajectory(positions, originally_available, FPS)
    )
    assert unedited.stream == clip.stream
    assert unedited.provenance == clip.provenance
    valid = originally_available.copy()
    valid[SERVE + 1] = False
    projected = project_auto_clip(
        clip,
        trajectory=BallTrajectory(positions, valid, FPS),
        contacts=[(SERVE + 1, "shot"), (LANDING, "bounce"), (SECOND_BOUNCE, "bounce")],
    )
    aligned = align_contact_hypotheses(
        clip.observed,
        [(SERVE, "shot"), (LANDING + 2, "bounce"), (65, "bounce"), (SECOND_BOUNCE, "bounce")],
    )
    assert [(row.original_frame, row.selected_frame) for row in aligned] == [
        (SERVE, SERVE), (LANDING + 2, LANDING), (65, None), (SECOND_BOUNCE, SECOND_BOUNCE),
    ]
    selected, _ = check_edited_contacts(clip.observed, delete_contacts(aligned, {(SERVE, "shot")}))
    deletion = project_auto_clip(clip, contacts=selected)

    assert clip.observed.arrays["ball_3d_valid"][SERVE + 1]
    sql_statements.clear()
    indexes = {}
    for name, source in (("control", unedited), ("changed", projected), ("deletion", deletion)):
        result = persist_auto_ingest(
            postgres_db,
            owner,
            replace(release, clips=(source,)),
            settings,
            sidecars,
            oracle_clip_boundaries=True,
        )
        with postgres_db.connect() as connection:
            tables, policy = read_statistics_tables(
                connection, result["match_context_id"], owner, "auto", None, None, pin
            )
        [event_stream] = tables["event_streams"]
        assert event_stream["input_sha256"] == source.observed.observation_sha256
        if name == "control":
            [stored_clip] = tables["clips"]
            other_clip = {**stored_clip, "id": stored_clip["id"] + 1}
            mixed = {
                **tables,
                "clips": [stored_clip, other_clip],
                "event_streams": [event_stream, {
                    **event_stream, "id": event_stream["id"] + 1, "clip_id": other_clip["id"],
                    "producer": deletion.stream.producer, "producer_version": deletion.stream.producer_version,
                }],
            }
            with pytest.raises(ValueError, match="cannot mix contact refinement"):
                validate_inputs(mixed, policy)
        _, cells = aggregate_statistics(tables, generation="conditions", input_policy=policy)
        indexes[name] = index_cells(cells, tables)
        [point] = tables["points"]
        if name == "control":
            assert point["winner_team"] == "A"
        elif name == "deletion":
            assert point["winner_team"] is None
            assert not tables["serve_attempts"]
            assert [(row["frame"], row["kind"]) for row in tables["ball_events"]] == [
                (LANDING, "bounce"), (SECOND_BOUNCE, "bounce"),
            ]
        else:
            assert point["winner_team"] is None
            assert not tables["serve_attempts"]
            assert not any(row["frame"] == SERVE for row in tables["ball_events"])
            edited = next(row for row in tables["ball_events"] if row["frame"] == SERVE + 1)
            assert not edited["statistical_eligible"]
            assert edited["provenance_json"]["ball_observation_sha256"] == event_stream["input_sha256"]

    report = compare_cells(indexes)
    assert report["metrics"]["point.played_count"]["cells"]
    assert not any("point_outcome_gt_" in statement for statement in sql_statements)


def test_mixed_contact_producers_are_rejected_at_ingest_and_fact_read(
    postgres_db: Engine, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    _call(capsys, "db", "upgrade")
    owner = int(_owner(postgres_db))
    root, pin, _, links, links_pin, settings_path = _observations(tmp_path, include_held=True)
    settings = read_settings(settings_path)
    sidecars = read_auto_identities(links, links_pin)
    release = read_auto_release(root, pin, settings, sidecars)
    first, second = release.clips
    legacy = auto_point.rule_stream(second.observed)
    mixed = replace(release, clips=(first, replace(second, stream=legacy)))
    runs = _TABLES["ingest_runs"]
    with pytest.raises(ValueError, match="cannot mix contact refinement"):
        persist_auto_ingest(postgres_db, owner, mixed, settings, sidecars, oracle_clip_boundaries=True)
    with postgres_db.connect() as connection:
        assert connection.scalars(select(runs.c.id)).all() == []

    scoped = persist_auto_ingest(postgres_db, owner, release, settings, sidecars, oracle_clip_boundaries=True)
    match_id = scoped["match_context_id"]
    streams, clips = (_TABLES[name] for name in ("event_streams", "clips"))
    with postgres_db.begin() as connection:
        assert read_facts(connection, match_context_id=match_id, owner_team_id=owner).records
        clip_id = connection.scalar(select(clips.c.id).where(
            clips.c.clip_id == second.clip.clip_id, clips.c.match_context_id == match_id,
        ))
        connection.execute(update(streams).where(streams.c.clip_id == clip_id).values(
            producer=legacy.producer, producer_version=legacy.producer_version,
        ))
        with pytest.raises(ValueError, match="cannot mix contact refinement"):
            read_facts(connection, match_context_id=match_id, owner_team_id=owner)


def test_fitted_contact_is_shared_by_point_geometry_and_hitter(
    postgres_db: Engine, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    _call(capsys, "db", "upgrade")
    owner = int(_owner(postgres_db))
    root, pin, _, links, links_pin, settings_path = _observations(tmp_path)
    settings = read_settings(settings_path)
    sidecars = read_auto_identities(links, links_pin)
    release = read_auto_release(root, pin, settings, sidecars)
    [clip] = release.clips
    raw_shot = next(row for row in clip.stream.events if row.contact.kind == "shot")
    frame = raw_shot.contact.frame
    arrays = clip.observed.arrays
    result = fit_ball_event(
        arrays["ball_3d"], arrays["ball_3d_valid"], fps=FPS,
        center_frame=frame, frame_uncertainty=1, first_frame=0,
        last_frame=LANDING - 1, drag_per_m=0.035,
    )
    assert result.estimate is not None
    # Set the fixed contact anchor deliberately apart from the raw sample.
    time = frame + 0.3
    position = (1.75, 11.4, 2.2)
    assert tuple(arrays["ball_3d"][frame]) != position
    fit = replace(result.estimate, fractional_frame=time, position_xyz_m=position)
    fitted = FittedRacketContact(
        raw_shot.contact.source_event_id, frame, "shot", status="probable",
        fractional_frame=time, fit=fit,
    )
    localized = replace(raw_shot, contact=fitted, evidence={
        **raw_shot.evidence,
        "features": {**raw_shot.evidence["features"], "ball_position_m": list(position),
                     "refined_contact_time": time},
    })
    stream = replace(clip.stream, events=tuple(
        localized if row is raw_shot else row for row in clip.stream.events
    ))
    scoped = persist_auto_ingest(
        postgres_db, owner, replace(release, clips=(replace(clip, stream=stream),)),
        settings, sidecars, oracle_clip_boundaries=True,
    )
    with postgres_db.connect() as connection:
        rows, _ = read_statistics_tables(
            connection, scoped["match_context_id"], owner, "auto", None, None, pin,
        )
    saved = next(row for row in rows["ball_events"] if row["kind"] == "shot")
    assert saved["time_s"] == pytest.approx(time / FPS)
    [prediction] = rows["point_outcome_predictions"]
    event = next(row for row in prediction["evidence_json"]["input_events"] if row["kind"] == "shot")
    assert event["fractional_frame"] == time
    assert event["fit"]["position_xyz_m"] == list(position)
    geometry = next(row for row in rows["shot_geometry_features"] if row["ball_event_id"] == saved["id"])
    assert geometry["contact_time_s"] == pytest.approx(time / FPS)
    assert geometry["quality_json"]["contact"]["position_xyz_m"] == list(position)
    hitter = next(row for row in rows["shot_hitter_estimates"] if row["ball_event_id"] == saved["id"])
    assert hitter["local_player_id"] == 12, hitter["rejection_reason"]
    assert event["court_side"] == geometry["quality_json"]["hitter_court_side"] == 1
    assert hitter["evidence_json"]["refined_contact_xyz_m"] == list(position)
    assert hitter["evidence_json"]["refined_contact_frame"] == time


def test_e_control_inference_is_independent_of_annotation_and_scoring_labels(
    tmp_path: Path,
) -> None:
    root, pin, _, links, links_pin, settings_path = _observations(tmp_path)
    settings = read_settings(settings_path)
    release = read_auto_release(
        root, pin, settings, read_auto_identities(links, links_pin)
    )
    [clip] = release.clips
    profile = resolve_profile(dataset_id=release.dataset_id, sport_type="soft_tennis")
    pilot = import_module("knowledge.runs.run-meiji-v6-error-propagation-pilot.pilot")
    reference = make_ingest_fixture(tmp_path / "reference")
    match = read_fixture_annotation(reference.match_directory)
    fixture_score = next(row for row in match["clips"] if row["name"] == "clip_009")

    inferences = []
    decoded_details = []
    for index, (serve, side, status, cause_label, winner) in enumerate(
        (
            ("serve_overhead", "near", "certain", "net_fault", "A"),
            ("serve_underhand", "far", "probable", "net_in", "B"),
        )
    ):
        annotations = reference.data_root / f"annotations-{index}"
        row = _create_clip(
            annotations,
            clip.clip.clip_name,
            clip.start,
            [
                _event("e01", SERVE, serve, hint=side, status=status),
                _event("e02", LANDING, "bounce"),
                _event("e03", LANDING + 8, "groundstroke_forehand", hint="far"),
                _event("e04", SECOND_BOUNCE - 2, cause_label),
                _event("e05", SECOND_BOUNCE, "bounce", in_point=False),
            ],
            [],
            [],
            end=clip.end,
            num_frames=FRAMES,
        )
        write_sums(annotations)
        files = _BenchmarkFiles(annotations, (annotations / "SHA256SUMS").read_bytes())
        annotated = _read_clip(
            files,
            row,
            clip.split,
            release.dataset_id,
            scene_evidence="component",
            scene_schema_version=5,
        )
        match["clips"] = [
            {
                **fixture_score,
                "name": clip.clip.clip_name,
                "start_sec": clip.start,
                "end_sec": clip.end,
                "score": {**fixture_score["score"], "winner": winner},
            }
        ]
        match_directory = annotations / "match_001"
        write_fixture_annotation(match_directory, match)
        [scored] = read_scores(
            V4Release(
                "fixture",
                release.dataset_id,
                release.video_id,
                pin,
                digest(annotations / "SHA256SUMS"),
                0,
                0,
                (annotated,),
            ),
            match_directory,
            reference.resolver(),
        ).clips
        e01 = annotated.events[0]
        decoded_details.append(
            (
                e01.subtype,
                e01.court_side,
                e01.status,
                derive_terminal_cause(scored).cause,
                scored.score_after,
            )
        )

        benchmark = FrozenRelease(annotations, pin, {clip.clip.clip_id: row}, {})
        coarse = pilot.AnnotatedContacts.read(benchmark, files, clip)
        rows = align_contact_hypotheses(clip.observed, coarse.contacts)
        accepted, _ = check_edited_contacts(
            clip.observed, delete_contacts(rows, frozenset())
        )
        projected = project_auto_clip(clip, contacts=accepted)
        estimates = {
            boundary: auto_point.infer_points(
                projected.observed.hitter_scene(),
                projected.observed.trajectory(stream_coverage(projected.stream)),
                projected.stream,
                profile=profile,
                match_format=settings.match_format,
                boundaries=boundary,
            )
            for boundary in auto_point.BOUNDARY_KINDS
        }
        inferences.append(
            digest_json(
                {
                    "stream": asdict(projected.stream),
                    "points": {
                        boundary: [
                            {
                                **asdict(point),
                                "retry_candidates": sorted(point.retry_candidates),
                            }
                            for point in points
                        ]
                        for boundary, points in estimates.items()
                    },
                }
            )
        )

    original, swapped = decoded_details
    assert original[:4] == ("serve_overhead", -1, "certain", "net_error")
    assert swapped[:4] == ("serve_underhand", 1, "probable", "unknown")
    assert original[-1] != swapped[-1] and all(
        row[-1] is not None for row in decoded_details
    )
    assert inferences[0] == inferences[1]


@pytest.fixture
def separate_stream_databases(postgres_db: Engine) -> Iterator[list[Engine]]:
    created: list[Engine] = []
    with postgres_db.connect().execution_options(isolation_level="AUTOCOMMIT") as admin:
        try:
            for _ in range(2):
                name = f"analytics_streams_{uuid4().hex}"
                admin.exec_driver_sql(f"CREATE DATABASE {name} TEMPLATE template0")
                url = postgres_db.url.set(database=name).difference_update_query(["options"])
                created.append(analytics_engine(url))
            yield created
        finally:
            for engine in created:
                engine.dispose()
                admin.exec_driver_sql(f"DROP DATABASE {engine.url.database}")


def test_stream_evidence_preserves_content_across_database_insert_orders(
    separate_stream_databases: list[Engine],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, pin, _, links, links_pin, settings_path = _observations(tmp_path)
    settings = read_settings(settings_path)
    sidecars = read_auto_identities(links, links_pin)
    target = read_auto_release(root, pin, settings, sidecars)
    [clip] = target.clips
    other = replace(target, clips=(project_auto_clip(clip, contacts=[(SERVE, "shot")]),))
    cases = ((target, "a" * 64), (other, "b" * 64))

    indexes, references, units = [], [], []
    for engine, ordered in zip(separate_stream_databases, (cases, cases[::-1]), strict=True):
        with monkeypatch.context() as environment:
            environment.setenv("DATABASE_URL", engine.url.render_as_string(hide_password=False))
            _call(capsys, "db", "upgrade")
        owner = int(_owner(engine))
        contexts = {
            condition: persist_auto_ingest(
                engine, owner, source, settings, sidecars,
                oracle_clip_boundaries=True, condition_sha256=condition,
            )["match_context_id"]
            for source, condition in ordered
        }
        context = contexts["a" * 64]
        with engine.connect() as connection:
            tables, policy = read_statistics_tables(connection, context, owner, "auto", None, None, pin)
            fingerprints = read_stream_fingerprints(connection, match_context_id=context, owner_team_id=owner)
            units.append(read_excluded_unit_references(
                connection, match_context_id=context, owner_team_id=owner,
            ))
        _, cells = aggregate_statistics(tables, generation="conditions", input_policy=policy)
        index = index_cells(cells, tables)
        indexes.append({metric: index[metric] for metric in ("shot.count", "point.win_rate")})
        references.append(fingerprints)

    assert indexes[0] != indexes[1]
    assert references[0].keys() != references[1].keys()
    assert set(references[0].values()) == set(references[1].values())
    assert units[0]["point"].keys() != units[1]["point"].keys()
    expected = resolve_stream_evidence(indexes[0], references[0], units[0])
    assert resolve_stream_evidence(indexes[1], references[1], units[1]) == expected
    with pytest.raises(ValueError, match="Unresolved C5 event stream ID"):
        resolve_stream_evidence(indexes[1], references[0], units[1])
    with pytest.raises(ValueError, match="Unresolved C5 excluded point ID"):
        resolve_stream_evidence(indexes[1], references[1], units[0])

    events, points = (_TABLES[name] for name in ("ball_events", "points"))
    with separate_stream_databases[1].begin() as connection:
        [stream_id] = references[1]
        event_id, clip_id, point_id, provenance = connection.execute(
            select(events.c.id, events.c.clip_id, events.c.point_id, events.c.provenance_json)
            .where(
                events.c.event_stream_id == stream_id,
                events.c.point_id.is_not(None),
                events.c.kind == "bounce",
            )
            .order_by(events.c.frame).limit(1)
        ).one()
        alternate = connection.execute(insert(points).values(
            owner_team_id=owner, clip_id=clip_id, match_context_id=context,
            point_key="alternate-point",
        ).returning(points.c.id)).scalar_one()
        with_alternate = read_excluded_unit_references(
            connection, match_context_id=context, owner_team_id=owner,
        )
        index_with_different_exclusion = deepcopy(indexes[1])
        evidence = next(
            row["value"]["confirmation_evidence"]
            for row in index_with_different_exclusion["point.win_rate"].values()
            if row["value"]["confirmation_evidence"].get("excluded_units")
        )
        reason = evidence["excluded_units"].pop(str(point_id))
        evidence["excluded_units"][str(alternate)] = reason
        assert resolve_stream_evidence(
            index_with_different_exclusion, references[1], with_alternate,
        ) != expected

        connection.execute(update(events).where(events.c.id == event_id).values(point_id=alternate))
        reassigned = read_stream_fingerprints(connection, match_context_id=context, owner_team_id=owner)
        assert reassigned.keys() == references[1].keys()
        assert resolve_stream_evidence(indexes[1], reassigned, units[1]) != expected

        # Alter one cited observation while preserving its stream and point IDs.
        provenance["event_evidence"]["features"]["ball_position_m"][0] += 0.2
        connection.execute(update(events).where(events.c.id == event_id).values(
            point_id=point_id, provenance_json=provenance,
        ))
        changed = read_stream_fingerprints(connection, match_context_id=context, owner_team_id=owner)
        with pytest.raises(ValueError, match="rule stream contact digest"):
            read_statistics_tables(connection, context, owner, "auto", None, None, pin)
    assert changed.keys() == references[1].keys()
    assert resolve_stream_evidence(indexes[1], changed, units[1]) != expected


def test_observed_rule_point_conflict_interrupts_auto_score_ledger(
    postgres_db: Engine,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _call(capsys, "db", "upgrade")
    owner = _owner(postgres_db)
    root, pin, _, links, links_pin, settings = _observations(tmp_path, include_held=True)
    predict = auto_point.predict_point

    def predict_with_conflict(
        trajectory: BallTrajectory, events: Sequence[GeometryEvent], **kwargs: Any,
    ) -> PointOutcome:
        outcome = predict(trajectory, events, **kwargs)
        if outcome.winner_side is None:
            return outcome
        # Replace the first segment's outcome at the C3 boundary, keeping its
        # detected serve and cited contact for production persistence.
        return PointOutcome(
            server_side=outcome.server_side,
            serve_attempts=outcome.serve_attempts,
            evidence_event_ids=outcome.evidence_event_ids,
            hold_reason="multiple_points_or_server_conflict",
        )

    monkeypatch.setattr(auto_point, "predict_point", predict_with_conflict)
    auto = _call(
        capsys, "ingest", "--mode", "auto", "--owner-team", owner,
        "--release-root", str(root), "--manifest-sha256", pin,
        "--match-settings", str(settings), "--auto-identity-dir", str(links),
        "--identity-links-sha256", links_pin, "--clip-boundaries", "observed",
    )
    assert auto["point_inference"]["boundaries"] == "observed"
    scope = ["--owner-team", owner, "--match-context", str(auto["match_context_id"])]
    saved = _call(capsys, "export", *scope)
    by_key = {row["match_point_key"]: row for row in saved["points"]}
    first = by_key["auto:video_000/clip_000:segment:0"]
    later = by_key["auto:video_000/clip_001:segment:0"]
    assert first["evidence_json"]["hold_reason"] == "multiple_points_or_server_conflict"
    assert (first["server_team"], later["server_team"]) == ("A", "A")
    for point, reason in (
        (first, "multiple_points_or_server_conflict"), (later, "score_chain_interrupted"),
    ):
        score = point["evidence_json"]["score_reconstruction"]
        assert (score["hold_reason"], score["transitions"]) == (reason, [])
        assert point["score_status"] == "unknown"
        assert point["score_before_json"] is point["score_after_json"] is None
    report = _call(
        capsys, "metrics", "generate", "--mode", "auto", *scope,
        "--manifest-sha256", pin, "--identity-manifest-sha256", pin,
    )
    cell = next(
        row for row in report["metric_snapshots"]
        if (row["metric_id"], row["subject_type"], row["subject_id"])
        == ("score.break_point_conversion_rate", "team", "B")
    )
    assert cell["estimate_kind"] == "unavailable"
    assert cell["unknown_by_reason"] == {
        "multiple_points_or_server_conflict": 1, "score_chain_interrupted": 1,
    }


def test_model_stream_is_registered_in_its_own_input_scope(
    postgres_db: Engine,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _call(capsys, "db", "upgrade")
    owner = _owner(postgres_db)
    root, pin, assemblies, links, links_pin, settings = _observations(tmp_path, overlapping=True)
    model_path = tmp_path / "model.json"
    document: dict[str, Any] = {
            "schema": "analytics_model_events_v1",
            "source_kind": "model",
            "producer": "test-detector",
            "producer_version": "v1",
            "manifest_sha256": pin,
            "clips": {
                clip_id: {
                    "input_sha256": assembly,
                    "coverage": [[8, 64]],
                    "events": [
                        {
                            "source_event_id": "hit",
                            "frame": SERVE,
                            "kind": "shot",
                            "subtype": "volley_backhand",
                            "status": "probable",
                            "confidence": 0.8,
                            "statistical_eligible": True,
                        },
                        {
                            "source_event_id": "touch",
                            "frame": 70,
                            "kind": "net",
                            "status": "uncertain",
                            "confidence": 0.2,
                            "statistical_eligible": False,
                        },
                    ],
                } for clip_id, assembly in assemblies.items()
            },
        }
    args = [
        "ingest",
        "--mode",
        "auto",
        "--owner-team",
        owner,
        "--release-root",
        str(root),
        "--manifest-sha256",
        pin,
        "--match-settings",
        str(settings),
        "--auto-identity-dir",
        str(links),
        "--identity-links-sha256",
        links_pin,
        "--clip-boundaries",
        "observed",
        "--model-events",
        str(model_path),
        "--model-events-sha256",
    ]
    first = document["clips"]["video_000/clip_000"]
    first["coverage"] = []
    write_json(model_path, document)
    assert "outside stream coverage" in _call(capsys, *args, digest(model_path), expected=1)
    first["coverage"] = [[8, 64]]
    write_json(model_path, document)
    run = _call(capsys, *args, digest(model_path))
    where = ["--owner-team", owner, "--match-context", str(run["match_context_id"])]
    saved = _call(capsys, "export", *where)
    stream = saved["event_streams"][0]
    assert (stream["source_kind"], stream["producer"], stream["producer_version"]) == (
        "model",
        "test-detector",
        "v1",
    )
    assert len(saved["event_streams"]) == 2
    assert all(row["status"] == "partial" and row["coverage"] == [[8, 64]] for row in saved["event_streams"])
    assert sorted(
        (row["kind"], row["statistical_eligible"]) for row in saved["ball_events"]
    ) == [("net", False), ("net", False), ("shot", True), ("shot", True)]
    assert any(row["status"] == "crossed" for row in saved["net_plane_crossings"])
    # The state machine reads V3 detector evidence that a model stream lacks.
    missing = "point_inference_requires_rule_stream"
    assert run["point_inference"]["missing_reason"] == missing
    assert not saved["points"] and not saved["point_outcome_predictions"]
    assert saved["clips"][0]["metadata_json"]["point_inference"]["missing_reason"] == missing
    assert [
        clip["metadata_json"]["score_reconstruction"]["hold_reason"]
        for clip in saved["clips"]
    ] == [missing, "score_chain_interrupted"]
    report = _call(
        capsys,
        "metrics",
        "generate",
        *where,
        "--mode",
        "auto",
        "--manifest-sha256",
        pin,
        "--identity-manifest-sha256",
        pin,
    )
    assert report["input_policy"]["sources"]["events"] == ["model"]
    assert report["input_policy"]["oracle_clip_boundaries"] is False
    cells = report["metric_snapshots"]
    team_a = [row for row in cells if (row["subject_type"], row["subject_id"]) == ("team", "A")]
    count = next(row for row in team_a if row["metric_id"] == "shot.count")
    share = next(
        row for row in team_a if row["metric_id"] == "shot.type_share"
        and row["filters"]["shot_subtype"] == "volley_backhand"
    )
    assert (count["value"], share["value"]) == (2.0, 1.0)
    for metric, route, population in (
        (count, "predicted_contact", "covered_clip_local_predicted_contacts_with_attribution"),
        (share, "predicted_subtype", "covered_clip_local_predicted_contacts_with_attribution_and_subtype"),
    ):
        assert metric["estimate_kind"] == "reference"
        confirmation = metric["filters"]["confirmation_evidence"]
        assert confirmation["population"] == population
        assert confirmation["unit"] == "clip_local_predicted_contact"
        assert confirmation["by_route"][route]["adopted"] == 2
        assert {"annotated_subtype", "confirmed_contact"}.isdisjoint(confirmation["by_route"])
        assert confirmation["stream_coverage"] == {
            "source": "model", "event_stream_ids": [row["id"] for row in saved["event_streams"]],
            "clips_by_status": {"partial": 2}, "covered_frames": 112, "total_frames": 2 * FRAMES,
        }
    evidence = _call(
        capsys, "metrics", "evidence", "--owner-team", owner, "--id", str(share["id"])
    )
    denominator = [item["record"] for item in evidence["evidence"] if item["group"] == "denominator_ball_event_ids"]
    assert len(denominator) == 2
    assert {row["clip"]["clip_id"] for row in denominator} == set(assemblies)
    assert {row["event_stream"]["id"] for row in denominator} == {row["id"] for row in saved["event_streams"]}
    assert {row["source"]["global_time_s"] for row in denominator} == {10.0 + SERVE / FPS}
    assert report["coverage"][0]["unknown_reason"] == missing
    with postgres_db.connect() as conn:
        assert set(
            conn.scalars(select(_TABLES["metric_snapshots"].c.estimate_kind))
        ) == {"reference", "unavailable"}
