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
from numpy.typing import NDArray
from sqlalchemy import Engine, insert, select, update

from src.tennis_scene.analytics.__main__ import main
from src.tennis_scene.analytics.db.models import Base
from src.tennis_scene.analytics.db.statistics import generate_statistics
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.player_identity.descriptors import ClipAppearance
from src.tennis_scene.player_identity.export import write_pipeline_identity_outputs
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
    root: Path, name: str
) -> tuple[dict[str, Any], str, ClipDescriptors, tuple[str, object]]:
    frames = 45
    row = _create_clip(root, name, 10.0, [], [], [], num_frames=frames)
    clip_id = row["clip_id"]
    index = root / row["scene"]["path"]
    doc = json.loads(index.read_bytes())
    rmtree(index.parent)
    component = index.parent / "components/scene_assembly/one/scene_assembly.json"
    component.parent.mkdir(parents=True)

    # At frame 12 the ball reverses beside track 12, then crosses Y=0 in flight.
    t: NDArray[np.float32] = np.arange(frames, dtype=np.float32)
    ball = np.column_stack((0 * t, -6.0 + 0.35 * np.abs(t - 12), 0.9 + 0 * t))
    roots = np.broadcast_to(
        np.array([[0.0, -6.0, 0.9], [1.0, 6.0, 0.9]], np.float32)[:, None],
        (2, frames, 3),
    ).copy()
    ids = np.array([12, 19], dtype=np.int32)
    scene = SceneResult(
        num_frames=frames,
        fps=30.0,
        width=30,
        height=20,
        court_kp=np.zeros((1, frames, 1, 2), np.float32),
        court_vis=np.zeros((1, frames, 1), np.float32),
        player_position=roots,
        player_yaw=np.zeros((2, frames), np.float32),
        player_valid=np.ones((2, frames), bool),
        player_track_ids=ids,
        player_kp_3d=np.broadcast_to(roots[:, :, None], (2, frames, 17, 3)).copy(),
        player_kp_3d_vis=np.ones((2, frames, 17), bool),
        ball_3d=ball,
        ball_3d_valid=np.ones(frames, bool),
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
    return row, assembly_pin, ClipDescriptors(clip_id, 10.0, appearance), (row["clip_json"]["sha256"], feature_ref)


def _observations(
    tmp_path: Path, *, overlapping: bool = False
) -> tuple[Path, str, dict[str, str], Path, str, Path]:
    root = tmp_path / "release"
    names = ["clip_000", "clip_001"] if overlapping else ["clip_000"]
    clips = [_observation_clip(root, name) for name in names]
    ids = [record["clip_id"] for record, _, _, _ in clips]
    manifest = root / "manifest.json"
    write_json(
        manifest,
        {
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
            "team_a_court_side": -1,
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


def test_auto_cli_accepts_unmodified_pipeline_sidecars_without_gt(
    postgres_db: Engine,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    sql_statements: list[str],
) -> None:
    _call(capsys, "db", "upgrade")
    owner = _owner(postgres_db)
    root, pin, assemblies, links, links_pin, settings = _observations(tmp_path)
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
    where = ["--owner-team", owner, "--match-context", str(run["match_context_id"])]
    sql_statements.clear()
    saved = _call(capsys, "export", *where)
    assert not any("point_outcome_gt_" in statement for statement in sql_statements)
    assert not saved["points"] and not saved["serve_attempts"]
    assert (
        run["serve_attempt_missing_reason"] == "point_and_serve_inference_unavailable"
    )
    assert len(saved["event_streams"]) == 1
    stream = saved["event_streams"][0]
    assert (stream["source_kind"], stream["input_sha256"], stream["status"]) == (
        "rule",
        assemblies["video_000/clip_000"],
        "partial",
    )
    shot = next(event for event in saved["ball_events"] if event["kind"] == "shot")
    assert shot["frame"] == 12 and shot["event_stream_id"] == stream["id"]
    assert shot["adopted_in_v4"] is None and shot["statistical_eligible"]
    assert 0 < shot["confidence"] < 1 and not shot["in_point"]
    assert any(row["status"] == "crossed" for row in saved["net_plane_crossings"])
    assert not any(event["kind"] == "net" for event in saved["ball_events"])
    attributed = next(
        row for row in saved["shot_attributions"] if row["ball_event_id"] == shot["id"]
    )
    assert (attributed["local_player_id"], attributed["scoring_team"]) == (12, "A")
    assert attributed["global_player_id"] == attributed["pair_key"]
    assert attributed["player_identity_map_id"] is not None

    generate = [
        "metrics",
        "generate",
        *where,
        "--manifest-sha256",
        pin,
        "--identity-manifest-sha256",
        pin,
    ]
    assert "gt requires an ingest with a pinned projects.json" in _call(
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
    assert report["input_policy"]["oracle_clip_boundaries"] is True
    assert report["input_policy"]["sources"]["score"] == []
    assert report["input_policy"]["sources"]["events"] == ["rule"]
    assert report["input_policy"]["outcome_gt"] is None
    count = next(
        row
        for row in report["metric_snapshots"]
        if row["metric_id"] == "shot.count" and row["subject_id"] == "A"
    )
    assert (count["estimate_kind"], count["value"]) == ("reference", 1.0)
    assert count["filters"]["input_policy"] == report["input_policy"]
    assert report["coverage"][0]["unknown_reason"] == "point_inference_unavailable"
    evidence = _call(
        capsys, "metrics", "evidence", "--owner-team", owner, "--id", str(count["id"])
    )
    assert evidence["evidence"][0]["record"]["event_stream"]["id"] == stream["id"]
    assert sql_statements
    assert not any("point_outcome_gt_" in statement for statement in sql_statements)
    refusal = _call(capsys, "db", "downgrade", "0004", expected=1)
    assert "Cannot downgrade analytics to 0004 without losing data" in refusal
    assert "non-GT ingest runs: 1" in refusal
    assert "bounds or reference snapshots:" in refusal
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
                    "coverage": [[8, 40]],
                    "events": [
                        {
                            "source_event_id": "hit",
                            "frame": 12,
                            "kind": "shot",
                            "subtype": "volley_backhand",
                            "status": "probable",
                            "confidence": 0.8,
                            "statistical_eligible": True,
                        },
                        {
                            "source_event_id": "touch",
                            "frame": 42,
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
    first["coverage"] = [[8, 40]]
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
    assert all(row["status"] == "partial" and row["coverage"] == [[8, 40]] for row in saved["event_streams"])
    assert sorted(
        (row["kind"], row["statistical_eligible"]) for row in saved["ball_events"]
    ) == [("net", False), ("net", False), ("shot", True), ("shot", True)]
    assert any(row["status"] == "crossed" for row in saved["net_plane_crossings"])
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
            "clips_by_status": {"partial": 2}, "covered_frames": 64, "total_frames": 90,
        }
    evidence = _call(
        capsys, "metrics", "evidence", "--owner-team", owner, "--id", str(share["id"])
    )
    denominator = [item["record"] for item in evidence["evidence"] if item["group"] == "denominator_ball_event_ids"]
    assert len(denominator) == 2
    assert {row["clip"]["clip_id"] for row in denominator} == set(assemblies)
    assert {row["event_stream"]["id"] for row in denominator} == {row["id"] for row in saved["event_streams"]}
    assert {row["source"]["global_time_s"] for row in denominator} == {10.4}
    with postgres_db.connect() as conn:
        assert set(
            conn.scalars(select(_TABLES["metric_snapshots"].c.estimate_kind))
        ) == {"reference", "unavailable"}
