"""Run automatic analytics from observations on a database without a GT ledger."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from shutil import rmtree
from typing import Any

import numpy as np
import pytest
from sqlalchemy import Engine, insert, select, update

from src.tennis_scene.analytics.__main__ import main
from src.tennis_scene.analytics.db.models import Base
from src.tennis_scene.analytics.db.statistics import generate_statistics
from src.tennis_scene.analytics.export import export_records
from src.tennis_scene.analytics.point_outcome.stored import (
    read_persisted_run,
    stored_outcome,
)
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.player_identity.descriptors import ClipAppearance
from src.tennis_scene.player_identity.export import write_identity_outputs
from src.tennis_scene.player_identity.linking import ClipDescriptors, link_players
from src.tennis_scene.player_identity.linking_config import (
    CLIP_CACHED,
    PlayerIdentityLinkingConfig,
)
from src.tennis_scene.schema import SceneResult
from tests.support.tennis_scene.analytics_ingest import (
    _create_clip,
    digest,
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


def _observations(tmp_path: Path) -> tuple[Path, str, str, Path, str, Path]:
    root = tmp_path / "release"
    frames = FRAMES
    row = _create_clip(root, "clip_000", 10.0, [], [], [], num_frames=frames)
    clip_id = row["clip_id"]
    index = root / row["scene"]["path"]
    doc = json.loads(index.read_bytes())
    rmtree(index.parent)
    component = index.parent / "components/scene_assembly/one/scene_assembly.json"
    component.parent.mkdir(parents=True)

    # Track 12 serves an ace from +Y. Track 19 waits on the far half.
    arrays = ace_arrays()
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
    del doc["exports"]
    write_json(index, doc)
    row["scene"]["sha256"] = digest(index)
    del row["ball_events"], row["exports"]
    manifest = root / "manifest.json"
    write_json(
        manifest,
        {
            "schema": "tennis_multiview_benchmark_v1",
            "benchmark_id": "meiji_4cam/multiview-v5",
            "scene_schema_version": 5,
            "clips": [row],
            "totals": {"clips": 1},
            "splits": {
                "train": {"clips": 1, "clip_ids": [clip_id]},
                "val": {"clips": 0, "clip_ids": []},
                "test": {"clips": 0, "clip_ids": []},
            },
        },
    )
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
    appearance = ClipAppearance(
        ids,
        ("cam0",),
        CLIP_CACHED,
        "3" * 64,
        np.eye(2, dtype=np.float64).reshape((2, 1, 1, 2)),
        np.ones((2, 1, 1), bool),
        np.ones(2, np.float64),
    )
    config = PlayerIdentityLinkingConfig.preset("match_default")
    links = link_players(
        [ClipDescriptors(clip_id, 10.0, appearance)],
        config,
        identity_scope="meiji_4cam/video_000",
    )
    directory = tmp_path / "auto_link"
    path_pins = write_identity_outputs(
        directory, links, config, base_manifest_sha256=pin
    )
    assert not list(tmp_path.rglob("projects.json"))
    assert not list(root.rglob("event_detection.json"))
    assert not (root / "identity_registry.json").exists()
    return root, pin, assembly_pin, directory, path_pins.links_sha256, settings


def test_auto_cli_without_gt_preserves_stream_policy_and_s3_evidence(
    postgres_db: Engine,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _call(capsys, "db", "upgrade")
    owner = _owner(postgres_db)
    root, pin, assembly, links, links_pin, settings = _observations(tmp_path)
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
        "oracle",
    ]
    assert "rejects projects.json" in _call(
        capsys, *ingest, "--projects", "missing.json", expected=1
    )
    annotated = links / "player_identity_links.json"
    original = annotated.read_bytes()
    write_json(annotated, {**json.loads(original), "source": "annotation"})
    reject = [digest(annotated) if arg == links_pin else arg for arg in ingest]
    assert "source=auto_link" in _call(capsys, *reject, expected=1)
    annotated.write_bytes(original)

    run = _call(capsys, *ingest)
    assert _call(capsys, *ingest) == run
    assert run["point_inference"]["boundaries"] == "oracle_clip"
    assert run["point_inference"]["missing_reason"] is None
    where = ["--owner-team", owner, "--match-context", str(run["match_context_id"])]
    saved = _call(capsys, "export", *where)
    assert len(saved["event_streams"]) == 1
    stream = saved["event_streams"][0]
    assert (stream["source_kind"], stream["input_sha256"], stream["status"]) == (
        "rule",
        assembly,
        "partial",
    )
    assert sorted((event["kind"], event["frame"]) for event in saved["ball_events"]) == [
        ("bounce", LANDING),
        ("bounce", SECOND_BOUNCE),
        ("shot", SERVE),
    ]
    shot = next(event for event in saved["ball_events"] if event["kind"] == "shot")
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
    [prediction] = saved["point_outcome_predictions"]
    [point] = saved["points"]
    [attempt] = saved["serve_attempts"]
    assert (prediction["event_stream_id"], prediction["input_mode"]) == (
        stream["id"],
        "auto_events",
    )
    assert (prediction["terminal_cause"], prediction["winner_side"]) == ("unreturned", 1)
    assert prediction["terminal_frame"] == SECOND_BOUNCE
    assert prediction["provenance_json"]["boundaries"] == "oracle_clip"
    assert point["outcome_prediction_id"] == prediction["id"]
    assert point["match_point_key"] == "auto:video_000/clip_000:point"
    assert (point["start_frame"], point["end_frame"]) == (0, SECOND_BOUNCE)
    assert (point["score_status"], point["score_source"]) == ("unknown", None)
    assert (point["terminal_cause"], point["terminal_cause_source"]) == (
        "unreturned",
        "point_rule",
    )
    assert (point["server_team"], point["winner_team"]) == ("A", "A")
    assert point["evidence_json"]["cause_detail"] == "serve_ace"
    assert point["evidence_json"]["deciding_contact_ball_event_id"] == shot["id"]
    assert point["evidence_json"]["winner_pair_assignment_id"] is not None
    assert (attempt["ball_event_id"], attempt["point_id"]) == (shot["id"], point["id"])
    assert (attempt["serve_number"], attempt["result"], attempt["source_kind"]) == (
        1,
        "in",
        "point_rule",
    )
    assert attempt["evidence_json"]["number_reason"] == "rule_first_serve_after_oracle_clip"
    assert all(event["point_id"] == point["id"] for event in saved["ball_events"])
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
    assert persisted.boundaries == "oracle_clip"
    [stored] = persisted.clips["video_000/clip_000"].points
    assert stored.outcome == stored_outcome(prediction)
    assert (stored.outcome.cause_detail, stored.outcome.winner_side) == ("serve_ace", 1)
    assert [(item.frame, item.attempt.result) for item in stored.attempts] == [
        (SERVE, "in")
    ]
    assert (stored.server_team, stored.winner_team) == ("A", "A")

    generate = [
        "metrics",
        "generate",
        *where,
        "--manifest-sha256",
        pin,
        "--identity-manifest-sha256",
        pin,
    ]
    assert "rejects events source 'rule'" in _call(capsys, *generate, expected=1)
    report = _call(capsys, *generate, "--mode", "auto")
    assert report["input_policy"]["oracle_clip_boundaries"] is True
    sources = report["input_policy"]["sources"]
    assert sources["score"] == []
    assert sources["events"] == ["rule"]
    assert sources["point_winner"] == sources["terminal_cause"] == ["point_rule"]
    assert sources["serve_attempt"] == ["point_rule"]
    cells = {
        (row["metric_id"], row["subject_id"], row["filters"].get("terminal_cause")): row
        for row in report["metric_snapshots"]
        if row["subject_type"] == "team" and not row["filters"].get("bins")
    }
    count = cells["shot.count", "A", None]
    assert (count["estimate_kind"], count["value"]) == ("reference", 1.0)
    assert count["filters"]["input_policy"] == report["input_policy"]
    assert report["coverage"][0]["unknown_reason"] is None

    def route(cell: dict[str, Any]) -> set[str]:
        return set(cell["filters"]["confirmation_evidence"]["by_route"])

    for metric, subject, cause, value, used in (
        ("point.played_count", "A", None, 1.0, "point_rule_segment"),
        ("point.win_rate", "A", None, 1.0, "point_rule_winner"),
        ("point.win_rate", "B", None, 0.0, "point_rule_winner"),
        ("serve.point_win_rate", "A", None, 1.0, "point_rule_winner"),
        ("return.point_win_rate", "B", None, 0.0, "point_rule_winner"),
        ("serve.first_in_rate", "A", None, 1.0, "point_rule_serve_outcome"),
        ("serve.double_fault_rate", "A", None, 0.0, "point_rule_terminal_cause"),
        ("serve.ace_rate", "A", None, 1.0, "point_rule_terminal_cause"),
        ("point.terminal_cause_count", "B", "unreturned", 1.0, "point_rule_terminal_cause"),
    ):
        cell = cells[metric, subject, cause]
        assert (cell["estimate_kind"], cell["value"]) == ("reference", value), metric
        assert route(cell) == {used}, metric
    # Score, error assessment and contact-level results remain unavailable.
    for metric, subject, reason in (
        ("score.break_point_conversion_rate", "B", "score_reconstruction_unavailable"),
        ("game.service_win_rate", "A", "score_reconstruction_unavailable"),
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

    # Without oracle boundaries, the serve after the clip start opens the segment.
    observed = [*ingest[:-1], "observed"]
    segmented = _call(capsys, *observed)
    assert segmented["ingest_run_id"] != run["ingest_run_id"]
    assert segmented["point_inference"]["boundaries"] == "observed"
    found = _call(
        capsys,
        "export",
        "--owner-team",
        owner,
        "--match-context",
        str(segmented["match_context_id"]),
    )
    [point] = found["points"]
    assert point["match_point_key"] == "auto:video_000/clip_000:segment:0"
    assert point["evidence_json"]["segment"] == {
        "start": 0,
        "end": 120,
        "opening": "clip_start",
        "opening_frame": SERVE,
        "opening_side": 1,
        "merged_segments": 1,
    }
    assert (point["terminal_cause"], point["winner_team"]) == ("unreturned", "A")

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


def test_model_stream_is_registered_in_its_own_input_scope(
    postgres_db: Engine,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _call(capsys, "db", "upgrade")
    owner = _owner(postgres_db)
    root, pin, assembly, links, links_pin, settings = _observations(tmp_path)
    model_path = tmp_path / "model.json"
    write_json(
        model_path,
        {
            "schema": "analytics_model_events_v1",
            "source_kind": "model",
            "producer": "test-detector",
            "producer_version": "v1",
            "manifest_sha256": pin,
            "clips": {
                "video_000/clip_000": {
                    "input_sha256": assembly,
                    "coverage": [[0, 120]],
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
                }
            },
        },
    )
    run = _call(
        capsys,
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
        digest(model_path),
    )
    where = ["--owner-team", owner, "--match-context", str(run["match_context_id"])]
    saved = _call(capsys, "export", *where)
    stream = saved["event_streams"][0]
    assert (stream["source_kind"], stream["producer"], stream["producer_version"]) == (
        "model",
        "test-detector",
        "v1",
    )
    assert sorted(
        (row["kind"], row["statistical_eligible"]) for row in saved["ball_events"]
    ) == [("net", False), ("shot", True)]
    assert any(row["status"] == "crossed" for row in saved["net_plane_crossings"])
    # The state machine reads V3 detector evidence that a model stream lacks.
    missing = "point_inference_requires_rule_stream"
    assert run["point_inference"]["missing_reason"] == missing
    assert not saved["points"] and not saved["point_outcome_predictions"]
    assert saved["clips"][0]["metadata_json"]["point_inference"]["missing_reason"] == missing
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
    assert report["coverage"][0]["unknown_reason"] == missing
    with postgres_db.connect() as conn:
        assert set(
            conn.scalars(select(_TABLES["metric_snapshots"].c.estimate_kind))
        ) == {"reference", "unavailable"}
