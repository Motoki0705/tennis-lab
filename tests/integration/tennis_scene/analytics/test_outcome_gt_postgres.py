"""Store the point outcome GT beside an ingest and replay statistics under a policy."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from shutil import copyfile
from typing import Any

import numpy as np
import pytest
from sqlalchemy import Engine, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src.tennis_scene.analytics.__main__ import main
from src.tennis_scene.analytics.db.models import (
    BallEvent,
    Clip,
    Organization,
    PointOutcomeGtLabel,
    PointOutcomeGtRelease,
    PointOutcomeGtServeAttempt,
    ServeAttempt,
    Team,
)
from src.tennis_scene.analytics.ingest.match_reader import read_annotated_match
from src.tennis_scene.analytics.ingest.score_adapter import ScoredVideo, read_scores
from src.tennis_scene.analytics.input_policy import InputPolicy
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.match_manifest import generate_match_manifest
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.point_outcomes import (
    outcome_annotation_sha256,
    point_sha256,
    read_match_point_outcomes,
    review_input_sha256,
)
from src.tennis_scene.schema import SceneResult
from tests.support.tennis_scene.analytics_identity import make_identity_fixture
from tests.support.tennis_scene.analytics_ingest import (
    IngestFixture,
    digest,
    make_ingest_fixture,
    write_json,
)
from tests.support.tennis_scene.analytics_outcome_gt import (
    outcome_gt_document,
    write_match_outcome_fixture,
)

pytestmark = [pytest.mark.integration, pytest.mark.postgres]


def _cli(capsys: pytest.CaptureFixture[str], *args: str) -> Any:
    result = main(list(args))
    capture = capsys.readouterr()
    assert result == 0, capture.err
    return json.loads(capture.out)


def _fails(capsys: pytest.CaptureFixture[str], *args: str) -> str:
    assert main(list(args)) == 1
    error: str = capsys.readouterr().err
    return error


@dataclass
class _Stored:
    inputs: IngestFixture
    owner: int
    ids: dict[str, Any]
    document: dict[str, Any]
    video: ScoredVideo

    def store_args(self, overrides: dict[str, str] | None = None) -> list[str]:
        values = {
            "--match-directory": str(self.inputs.match_directory),
            "--manifest-sha256": self.inputs.manifest_sha256,
            "--ingest-run": str(self.ids["ingest_run_id"]),
            "--owner-team": str(self.owner),
            **(overrides or {}),
        }
        return ["outcome-gt", "store", *(item for pair in values.items() for item in pair)]

    def write_annotations(self) -> None:
        write_match_outcome_fixture(
            self.inputs.layout, self.video, self.document,
            first_serve_observations=({"source_event_id": "e001", "result": "let", "fault_cause": None},),
        )
        generate_match_manifest(self.inputs.root)

    @property
    def gt_digest(self) -> str:
        digest: str = read_match_point_outcomes(self.inputs.layout).sha256
        return digest

    def policy_args(
        self, sources: str = "ai_draft,human_reviewed,human_corrected", *, minimum: str = "high"
    ) -> list[str]:
        return [
            "--terminal-gt-sha256",
            self.gt_digest,
            "--terminal-gt-sources",
            sources,
            "--terminal-gt-min-confidence",
            minimum,
        ]

    def generate_args(self) -> list[str]:
        return [
            "metrics",
            "generate",
            "--owner-team",
            str(self.owner),
            "--match-context",
            str(self.ids["match_context_id"]),
            "--manifest-sha256",
            self.inputs.manifest_sha256,
        ]


@pytest.fixture
def stored(
    postgres_db: Engine, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> _Stored:
    assert main(["db", "upgrade"]) == 0
    with Session(postgres_db) as session, session.begin():
        org = Organization(slug="gt", name="GT")
        session.add(org)
        session.flush()
        team = Team(organization_id=org.id, slug="one", name="one")
        session.add(team)
        session.flush()
        owner = team.id
    inputs = make_ingest_fixture(tmp_path)
    ids = _cli(capsys, "ingest", *inputs.cli_args(), "--owner-team", str(owner))
    release = read_annotated_match(inputs.root, manifest_sha256=inputs.manifest_sha256)
    video = read_scores(release, inputs.match_directory, inputs.resolver())
    document = outcome_gt_document(video)
    # The deciding net error is an AI draft. Drafts still keep their own kind.
    document["points"][0].update(
        confidence="high", provenance="ai_draft", reviewer="ai:fixture"
    )
    fixture = _Stored(inputs, owner, ids, document, video)
    fixture.write_annotations()
    return fixture


def _counts(db: Engine) -> tuple[int, ...]:
    with db.connect() as connection:
        return tuple(
            connection.execute(select(func.count()).select_from(model)).scalar_one()
            for model in (
                PointOutcomeGtRelease,
                PointOutcomeGtLabel,
                PointOutcomeGtServeAttempt,
            )
        )


def _attach_scene_observations(layout: MatchLayout, clip_id: str) -> None:
    directory = layout.clip_scene_dir(layout.clip_name(clip_id))
    index_path = directory / "scene.json"
    index = json.loads(index_path.read_bytes())
    assembly = directory / "components/scene_assembly/fixture/scene_assembly.json"
    assembly.parent.mkdir(parents=True)
    columns = (
        "court_kp",
        "court_vis",
        "player_position",
        "player_yaw",
        "player_valid",
        "player_track_ids",
        "player_kp_3d",
        "player_kp_3d_vis",
        "ball_3d",
        "ball_3d_valid",
    )
    with np.load(
        directory / "exports/adopted/scene.npz", allow_pickle=False
    ) as archive:
        scene = SceneResult(
            num_frames=int(archive["num_frames"]),
            fps=float(archive["fps"]),
            width=30,
            height=20,
            player_smpl_valid=archive["player_valid"],
            metadata={"dataset_clip_id": clip_id, "scene_schema_version": 2},
            **{column: archive[column] for column in columns},
        )
    payload, arrays = ArtifactCodec(SceneResult).dump(scene, assembly.parent)
    write_json(
        assembly,
        {
            "node": "scene_assembly",
            "artifact_id": "a" * 64,
            "source_sha256": index["source_sha256"],
            "output_schema": "scene_result",
            "output_version": 2,
            "payload": payload,
            "arrays": arrays,
            "dependencies": {},
        },
    )
    reference = {
        "path": assembly.relative_to(directory).as_posix(),
        "artifact_id": "a" * 64,
        "schema": "scene_result",
        "version": 2,
        "sha256": digest(assembly),
    }
    index["artifacts"]["scene_assembly"] = reference
    event_reference = index["artifacts"]["event_detection"]
    event_path = directory / event_reference["path"]
    event = json.loads(event_path.read_bytes())
    event["dependencies"]["scene"] = reference
    for column in columns:
        member = payload[column]["array"]
        name = f"assembly-{member}"
        copyfile(assembly.parent / member, event_path.parent / name)
        event["payload"][column] = {"array": name}
        event["arrays"][name] = arrays[member]
    write_json(event_path, event)
    event_reference["sha256"] = digest(event_path)
    index["exports"]["scene"]["inputs"]["event_detection"] = event_reference
    write_json(index_path, index)


def test_store_preserves_missing_score_winner_and_winner_end(
    postgres_db: Engine,
    stored: _Stored,
    capsys: pytest.CaptureFixture[str],
) -> None:
    first, last = stored.document["points"][0], stored.document["points"][-1]
    layout = stored.inputs.layout
    last_name = layout.clip_name(last["clip_id"])
    scores = layout.score_json
    document = json.loads(scores.read_bytes())
    document["scores"][last_name].update(status="auto", winner=None)
    write_json(scores, document)
    first["winner_side"] = None
    last.update(match_point_key=None, winner_team=None, winner_consistency="conflict")
    stored.write_annotations()
    review = json.loads(layout.point_outcome_review_json.read_bytes())
    write_json(layout.point_outcome_review_json, {**review, "rounds": []})
    published = MatchLayout(
        make_identity_fixture(
            stored.inputs,
            automatic_only=True,
            rebuilt=True,
            point_outcomes={
                row["clip_id"]: json.loads(
                    layout.ball_events_json(
                        layout.clip_name(row["clip_id"])
                    ).read_bytes()
                )["point_outcome"]
                for row in stored.inputs.clips
            },
        )
    )
    for row in stored.inputs.clips:
        _attach_scene_observations(published, row["clip_id"])
    generate_match_manifest(published.root)
    ingest_args = {
        "--match-directory": str(published.root),
        "--manifest-sha256": digest(published.manifest_json),
        "--owner-team": str(stored.owner),
    }
    ingested = _cli(
        capsys,
        "ingest",
        *(item for pair in ingest_args.items() for item in pair),
        "--mode",
        "annotated_sequence",
        "--clip-boundaries",
        "observed",
        "--sequence-terminal-mode",
        "unconstrained",
        "--sequence-rules",
        "bounded_single_point",
        "--sequence-identity",
        "match_default",
    )

    result = _cli(
        capsys,
        *stored.store_args(
            {**ingest_args, "--ingest-run": str(ingested["ingest_run_id"])}
        ),
    )

    with postgres_db.connect() as connection:
        stored_winners = {
            row.clip_id: (row.winner_team, row.winner_side, row.terminal_cause)
            for row in connection.execute(
                select(
                    Clip.clip_id,
                    PointOutcomeGtLabel.winner_team,
                    PointOutcomeGtLabel.winner_side,
                    PointOutcomeGtLabel.terminal_cause,
                )
                .join(Clip, Clip.id == PointOutcomeGtLabel.clip_id)
                .where(
                    PointOutcomeGtLabel.release_id
                    == result["point_outcome_gt_release_id"]
                )
            )
        }
    assert len(stored_winners) == len(stored.document["points"])
    assert stored_winners[first["clip_id"]] == (first["winner_team"], None, "net_error")
    assert stored_winners[last["clip_id"]] == (None, -1, "unknown")


def test_store_is_idempotent_and_rejects_tampered_or_conflicting_gt(
    postgres_db: Engine, stored: _Stored, capsys: pytest.CaptureFixture[str]
) -> None:
    with postgres_db.connect() as connection:
        serve_attempts = connection.execute(select(ServeAttempt)).all()
    first = _cli(capsys, *stored.store_args())
    clips = len(stored.document["points"])
    assert first["created"] is True
    assert first["lineage"] == "same_release"
    clip_name = stored.video.clips[0].annotated_clip.clip.clip_name
    clip_id = stored.inputs.layout.clip_id(clip_name)
    assert first["serve_observations_sha256"] == point_sha256(
        {clip_id: {"e001": ("let", None)}}
    )
    assert first["serve_result_bases"] == {
        "selected_visual_observation": 1,
        "returned_after_bounce": 1,
    }
    assert _counts(postgres_db) == (1, clips, 2)
    again = _cli(capsys, *stored.store_args())
    assert (again["created"], again["point_outcome_gt_release_id"]) == (
        False,
        first["point_outcome_gt_release_id"],
    )
    assert _counts(postgres_db) == (1, clips, 2)
    with postgres_db.connect() as connection:
        assert connection.execute(select(ServeAttempt)).all() == serve_attempts
        label = connection.execute(
            select(
                PointOutcomeGtLabel.id,
                PointOutcomeGtLabel.label_source_kind,
                PointOutcomeGtLabel.reviewer,
            ).order_by(PointOutcomeGtLabel.id)
        ).first()
    assert label is not None
    assert (label.label_source_kind, label.reviewer) == ("ai_draft", "ai:fixture")

    native = stored.inputs.layout.ball_events_json(clip_name)
    raw = native.read_bytes()
    altered = json.loads(raw)
    altered["point_outcome"]["serve_observations"][0].update(result="fault", fault_cause="net")
    write_json(native, altered)
    assert "Match file checksum mismatch" in _fails(capsys, *stored.store_args())
    generate_match_manifest(stored.inputs.root)
    assert "visual observation and GT differ" in _fails(capsys, *stored.store_args())
    native.write_bytes(raw)
    generate_match_manifest(stored.inputs.root)
    assert "differs from --terminal-gt-sha256" in _fails(
        capsys, *stored.store_args({"--terminal-gt-sha256": "6" * 64}),
    )
    stored.document["points"][0]["rationale"] = "A different review."
    stored.write_annotations()
    revised = _cli(capsys, *stored.store_args())
    assert revised["created"] is True and revised["gt_version"] == first["gt_version"]
    assert revised["gt_sha256"] != first["gt_sha256"]
    assert _counts(postgres_db) == (2, 2 * clips, 4)
    native.write_bytes(raw)
    generate_match_manifest(stored.inputs.root)
    assert _cli(capsys, *stored.store_args())["point_outcome_gt_release_id"] == first["point_outcome_gt_release_id"]
    assert "Match manifest SHA-256 mismatch" in _fails(
        capsys, *stored.store_args(overrides={"--manifest-sha256": "5" * 64})
    )
    manifest = stored.inputs.layout.manifest_json
    sums = stored.inputs.layout.checksums
    original_sums = sums.read_text(encoding="utf-8")
    original_sha = stored.inputs.manifest_sha256
    original_manifest = manifest.read_bytes()
    manifest.write_bytes(original_manifest + b"\n")
    sums.write_text(
        original_sums.replace(
            f"{original_sha}  manifest.json",
            f"{stored.inputs.manifest_sha256}  manifest.json",
        ), encoding="utf-8",
    )
    try:
        assert "disagrees with the selected ingest run" in _fails(capsys, *stored.store_args())
    finally:
        manifest.write_bytes(original_manifest)
        sums.write_text(original_sums, encoding="utf-8")
    with postgres_db.begin() as connection:
        connection.execute(
            update(PointOutcomeGtLabel)
            .where(PointOutcomeGtLabel.id == label.id)
            .values(rationale="Edited in place.")
        )
    assert "Stored outcome GT rows differ from the pinned file" in _fails(
        capsys, *stored.store_args()
    )
    assert _counts(postgres_db) == (2, 2 * clips, 4)


def test_reviewed_service_change_uses_same_release_and_preserves_original_observations(
    stored: _Stored, postgres_db: Engine, capsys: pytest.CaptureFixture[str],
) -> None:
    original = _cli(capsys, *stored.store_args())
    layout = stored.inputs.layout
    outcomes = read_match_point_outcomes(layout)
    first_clip = stored.video.clips[0].annotated_clip.clip.clip_name
    clip_id = layout.clip_id(first_clip)
    point = outcomes.points[clip_id]
    first, second = point["serve_attempts"]
    review = outcomes.review.model_dump(mode="json")
    review["rounds"].append({
        "date": "2026-12-06", "reviewer": {"kind": "human", "role": "human"}, "points": [{
            "clip_name": first_clip, "provenance": "human_corrected", "reviewed": None, "note": None,
            "input_sha256": review_input_sha256(point, outcome_annotation_sha256(outcomes.annotations[clip_id])),
            "changes": {"serve_attempts": [
                {**first, "result": "fault", "fault_cause": "net"},
                {**second, "serve_number": 2, "replay_index": 0},
            ]},
        }],
    })
    write_json(layout.point_outcome_review_json, review)
    generate_match_manifest(layout.root)
    revised = _cli(capsys, *stored.store_args())
    assert revised["serve_result_bases"] == {
        "human_review_correction": 1,
        "returned_after_bounce": 1,
    }
    assert revised["serve_observations_sha256"] == original["serve_observations_sha256"]
    assert revised["point_outcome_gt_release_id"] != original["point_outcome_gt_release_id"]
    assert _counts(postgres_db) == (2, 2 * len(outcomes.points), 4)


def test_store_upgrades_a_database_with_a_legacy_reviewed_release(
    stored: _Stored, postgres_db: Engine, capsys: pytest.CaptureFixture[str],
) -> None:
    initial = _cli(capsys, *stored.store_args())
    release_id = initial["point_outcome_gt_release_id"]
    with postgres_db.begin() as connection:
        connection.execute(
            update(PointOutcomeGtRelease).where(PointOutcomeGtRelease.id == release_id)
            .values(gt_sha256="e" * 64, adapter_version="point_outcome_gt_store.v3"),
        )
    assert main(["db", "downgrade", "0015_fact_test_score_receipts"]) == 0
    assert main(["db", "upgrade"]) == 0
    capsys.readouterr()
    revised = _cli(capsys, *stored.store_args())
    assert revised["created"] is True and revised["gt_version"] == initial["gt_version"]
    assert revised["gt_sha256"] == initial["gt_sha256"]
    with postgres_db.connect() as connection:
        previous = connection.execute(
            select(PointOutcomeGtRelease.gt_sha256, PointOutcomeGtRelease.adapter_version)
            .where(PointOutcomeGtRelease.id == release_id),
        ).one()
    assert previous == ("e" * 64, "point_outcome_gt_store.v3")


@pytest.mark.parametrize(
    ("values", "constraint"),
    [
        ({"label_source_kind": "manual_confirmed"}, "label_source_kind"),
        ({"reviewer": "human:fixture"}, "reviewer"),
    ],
    ids=["manual_kind", "draft_with_human_reviewer"],
)
def test_store_schema_keeps_drafts_out_of_manual_review(
    postgres_db: Engine,
    stored: _Stored,
    capsys: pytest.CaptureFixture[str],
    values: dict[str, str],
    constraint: str,
) -> None:
    _cli(capsys, *stored.store_args())
    with pytest.raises(IntegrityError, match=constraint), postgres_db.begin() as conn:
        conn.execute(
            update(PointOutcomeGtLabel)
            .where(PointOutcomeGtLabel.label_source_kind == "ai_draft")
            .values(**values)
        )


def _gt_snapshot(report: dict[str, Any]) -> dict[str, Any]:
    return next(
        row
        for row in report["metric_snapshots"]
        if row["metric_id"] == "point.terminal_cause_count"
        and row["filters"].get("terminal_cause") == "net_error"
        and "outcome_gt_terminal_cause"
        in row["filters"]["confirmation_evidence"]["by_route"]
    )


def test_store_keeps_the_pending_human_review_hold(
    postgres_db: Engine, stored: _Stored, capsys: pytest.CaptureFixture[str],
) -> None:
    stored.document["points"][1]["review_conflict"] = {
        "status": "pending_human_review", "reason": "winner disagrees with the reviewed cause",
    }
    stored.write_annotations()
    receipt = _cli(capsys, *stored.store_args())
    assert receipt["gt_version"] == 2
    with postgres_db.connect() as connection:
        evidence = connection.scalars(select(PointOutcomeGtLabel.evidence_json)
            .where(PointOutcomeGtLabel.release_id == receipt["point_outcome_gt_release_id"])).all()
        assert [row["human_review_conflict"] for row in evidence if "human_review_conflict" in row] == [
            "winner disagrees with the reviewed cause",
        ]
    assert "GT v2" in _fails(capsys, "db", "downgrade", "0009")


def test_medium_gt_reference_policy_persists_and_retraces_the_label(
    postgres_db: Engine, stored: _Stored, capsys: pytest.CaptureFixture[str]
) -> None:
    stored.document["points"][0]["confidence"] = "medium"
    stored.write_annotations()
    receipt = _cli(capsys, *stored.store_args())
    assert receipt["confidence"]["medium"] == 1
    assert "requires an outcome GT selection" in _fails(
        capsys, *stored.generate_args(), "--terminal-gt-reference-below-high"
    )

    high_args = [*stored.generate_args(), *stored.policy_args()]
    high = _cli(capsys, *high_args)
    assert "reference_below_high" not in high["outcome_gt_policy"]
    assert all(
        ref["confidence"] == "high"
        for snapshot in high["metric_snapshots"]
        for ref in snapshot["filters"]["confirmation_evidence"].get("outcome_gt_labels", ())
    )
    medium = _cli(
        capsys, *stored.generate_args(), *stored.policy_args(minimum="medium"),
        "--terminal-gt-reference-below-high",
    )
    snapshot = _gt_snapshot(medium)
    assert (snapshot["value"], snapshot["estimate_kind"]) == (1.0, "reference")
    assert snapshot["filters"]["input_policy"]["outcome_gt"] == medium["outcome_gt_policy"]
    assert medium["outcome_gt_policy"]["reference_below_high"] is True
    assert medium["generation"] != high["generation"]

    evidence = _cli(
        capsys, "metrics", "evidence", "--id", str(snapshot["id"]), "--owner-team", str(stored.owner)
    )
    adopted = next(
        item for item in evidence["evidence"]
        if item["group"] == "denominator_support_outcome_gt_label_ids"
    )
    assert (adopted["record"]["label"]["confidence"], adopted["record"]["label"]["label_source_kind"]) == ("medium", "ai_draft")
    assert adopted["record"]["release"]["gt_sha256"] == stored.gt_digest
    assert _cli(capsys, *high_args)["metric_snapshots"] == high["metric_snapshots"]


def test_legacy_medium_gt_blocks_downgrade(
    postgres_db: Engine, stored: _Stored, capsys: pytest.CaptureFixture[str],
) -> None:
    stored.document["points"][0]["confidence"] = "medium"
    stored.write_annotations()
    receipt = _cli(capsys, *stored.store_args())
    # Retain coverage of the earlier migration with a database-only legacy release.
    with postgres_db.begin() as connection:
        connection.execute(
            update(PointOutcomeGtRelease)
            .where(PointOutcomeGtRelease.id == receipt["point_outcome_gt_release_id"])
            .values(gt_version=1)
        )
    assert "medium-confidence outcome GT labels (1)" in _fails(capsys, "db", "downgrade", "0007")


def test_statistics_record_the_run_policy_and_trace_gt_labels(
    postgres_db: Engine,
    stored: _Stored,
    capsys: pytest.CaptureFixture[str],
    sql_statements: list[str],
    tmp_path: Path,
) -> None:
    _cli(capsys, *stored.store_args())
    sql_statements.clear()
    plain = _cli(capsys, *stored.generate_args())
    assert sql_statements
    assert not any("point_outcome_gt_" in statement for statement in sql_statements)
    assert {
        row["filters"]["input_policy"]["outcome_gt"] for row in plain["metric_snapshots"]
    } == {None}
    assert "together, or none of them" in _fails(
        capsys, *stored.generate_args(), "--terminal-gt-min-confidence", "high"
    )
    explicit = tmp_path / "hybrid-policy.json"
    sources = InputPolicy.for_mode("gt").to_record()["sources"]
    write_json(explicit, sources)
    sql_statements.clear()
    assert "rejects outcome GT source 'ai_draft'" in _fails(
        capsys, *stored.generate_args(), "--mode", "hybrid",
        "--input-policy", str(explicit), *stored.policy_args("ai_draft"),
    )
    assert not any("point_outcome_gt_" in statement for statement in sql_statements)

    # The same source can be allowed for a terminal cause alone.
    sources["terminal_cause"].append("ai_draft")
    sources["line_call"] = []
    write_json(explicit, sources)
    terminal_only = _cli(
        capsys, *stored.generate_args(), "--mode", "hybrid",
        "--input-policy", str(explicit), *stored.policy_args("ai_draft"),
    )
    assert _gt_snapshot(terminal_only)["value"] == 1.0
    assert terminal_only["input_policy"]["sources"]["line_call"] == []
    assert "ai_draft" not in terminal_only["input_policy"]["sources"]["serve_attempt"]
    sql_statements.clear()
    with_gt = _cli(capsys, *stored.generate_args(), *stored.policy_args())
    assert any("point_outcome_gt_labels" in statement for statement in sql_statements)
    assert with_gt["outcome_gt_policy"]["sources"] == [
        "ai_draft",
        "human_reviewed",
        "human_corrected",
    ]
    assert with_gt["generation"] != plain["generation"]
    snapshot = _gt_snapshot(with_gt)
    assert snapshot["filters"]["input_policy"] == with_gt["input_policy"]
    assert snapshot["filters"]["input_policy"]["outcome_gt"] == with_gt["outcome_gt_policy"]
    assert snapshot["filters"]["confirmation_evidence"]["outcome_gt_labels"] == [{
        "label_id": snapshot["source_ids"]["denominator_support_outcome_gt_label_ids"][0],
        "source_kind": "ai_draft", "confidence": "high",
    }]
    route = snapshot["filters"]["confirmation_evidence"]["by_route"][
        "outcome_gt_terminal_cause"
    ]
    assert route["outcome_gt_sources"] == {"ai_draft": {"candidates": 1, "adopted": 1}}
    assert len(route["draft_unit_ids"]) == 1
    evidence = _cli(
        capsys,
        "metrics",
        "evidence",
        "--id",
        str(snapshot["id"]),
        "--owner-team",
        str(stored.owner),
    )
    labels = [
        item
        for item in evidence["evidence"]
        if item["group"] == "denominator_support_outcome_gt_label_ids"
    ]
    assert [item["record"]["label"]["label_source_kind"] for item in labels] == [
        "ai_draft"
    ]
    assert labels[0]["record"]["release"]["gt_sha256"] == stored.gt_digest
    assert labels[0]["record"]["label"]["confidence"] == "high"
    assert [row["result"] for row in labels[0]["record"]["serve_attempts"]] == [
        "let",
        "in",
    ]
    visual, returned = labels[0]["record"]["serve_attempts"]
    assert visual["result_basis"] == "selected_visual_observation"
    assert returned["result_basis"] == "returned_after_bounce"
    with postgres_db.connect() as connection:
        event_ids = returned["result_evidence_json"]["ball_event_ids"]
        assert list(
            connection.scalars(
                select(BallEvent.source_event_id)
                .where(BallEvent.id.in_(event_ids))
                .order_by(BallEvent.frame)
            )
        ) == ["e005", "e006"]
    # Only the run that read the GT depends on the GT rows.
    with postgres_db.begin() as connection:
        connection.execute(
            update(PointOutcomeGtLabel)
            .where(PointOutcomeGtLabel.label_source_kind != "ai_draft")
            .values(rationale="Edited after the snapshot.")
        )
    evidence_args = ["metrics", "evidence", "--owner-team", str(stored.owner), "--id"]
    assert "does not match the current input rows" in _fails(
        capsys, *evidence_args, str(snapshot["id"])
    )
    sql_statements.clear()
    _cli(capsys, *evidence_args, str(plain["metric_snapshots"][0]["id"]))
    assert sql_statements
    assert not any("point_outcome_gt_" in statement for statement in sql_statements)

    report = _cli(
        capsys,
        "outcome-gt",
        "line-calls",
        "--match-context",
        str(stored.ids["match_context_id"]),
        "--owner-team",
        str(stored.owner),
        *stored.policy_args(),
    )
    assert report["outcome_gt_policy"] == with_gt["outcome_gt_policy"]
    assert set(report["sources"]) == {
        "gt_terminal_out",
        "gt_terminal_in",
        "gt_serve",
        "returned_in",
    }
