"""Store the point outcome GT beside an ingest and replay statistics under a policy."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src.tennis_scene.analytics.__main__ import main
from src.tennis_scene.analytics.db.models import (
    BallEvent,
    Organization,
    PointOutcomeGtLabel,
    PointOutcomeGtRelease,
    PointOutcomeGtServeAttempt,
    ServeAttempt,
    Team,
)
from src.tennis_scene.analytics.ingest.score_adapter import ScoredVideo, read_scores
from src.tennis_scene.analytics.ingest.v4_reader import read_v4
from src.tennis_scene.analytics.input_policy import InputPolicy
from src.tennis_scene.ball_events.annotation import read_event_annotation
from src.tennis_scene.point_outcomes import (
    draft_point,
    point_sha256,
    read_match_point_outcomes,
)
from tests.support.tennis_scene.analytics_ingest import (
    IngestFixture,
    make_ingest_fixture,
    write_json,
)
from tests.support.tennis_scene.analytics_outcome_gt import outcome_gt_document
from tests.support.tennis_scene.video_dataset import write_clip_metadata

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
            "--benchmark": str(self.inputs.root),
            "--manifest-sha256": self.inputs.manifest_sha256,
            "--ingest-run": str(self.ids["ingest_run_id"]),
            "--owner-team": str(self.owner),
            **(overrides or {}),
        }
        return ["outcome-gt", "store", *(item for pair in values.items() for item in pair)]

    def write_annotations(self) -> None:
        layout = self.inputs.layout
        reviewed = []
        for row, scored in zip(self.document["points"], self.video.clips, strict=True):
            clip = scored.v4.clip
            name = clip.clip_name
            point = {k: v for k, v in row.items() if k not in ("clip_id", "reviewer", "provenance", "review_conflict")}
            contacts = [
                {"id": event.source_event_id, "kind": event.kind, "subtype": event.subtype,
                 "frame": event.frame, "frame_uncertainty": 1, "status": event.status,
                 "cameras": [], "evidence": "Fixture contact."}
                for event in scored.v4.events if event.adopted_in_v4
            ]
            visual = [{"source_event_id":"e001", "result":"let", "fault_cause":None}] if row is self.document["points"][0] else []
            path = layout.ball_events_json(name)
            write_json(path, {
                "schema_version":1, "clip_id":layout.clip_id(name), "created_by":"fixture", "fps":clip.fps,
                "num_frames":clip.num_frames, "media_sha256":dict.fromkeys(clip.camera_ids, "b"*64),
                "player_hint_camera":None, "events":contacts, "excluded_events":[], "unlabelable":[],
                "point_outcome":{**point, "created_by":"fixture", "protocol":self.document["protocol"], "serve_observations":visual},
            })
            if row["provenance"] == "human_reviewed":
                reviewed.append({
                    "clip_name":name, "input_sha256":point_sha256(draft_point(read_event_annotation(path))),
                    "provenance":"human_reviewed", "changes":{"review_conflict":row["review_conflict"]} if "review_conflict" in row else {},
                    "reviewed":None, "note":None,
                })
        write_json(layout.point_outcome_review_json, {
            "schema_version":1, "match_id":layout.match_id, "created_by":"human",
            "rounds":[{"date":"2026-12-05", "reviewer":{"kind":"human","role":"human"}, "points":reviewed}],
        })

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
    release = read_v4(
        inputs.root, manifest_sha256=inputs.manifest_sha256, verify_scene_exports=False
    )
    video = read_scores(release, inputs.match_directory, inputs.resolver())
    for scored in video.clips:
        clip = scored.v4.clip
        write_clip_metadata(
            inputs.match_directory, inputs.layout.clip_id(clip.clip_name),
            frames=clip.num_frames, cameras=len(clip.camera_ids), fps=clip.fps,
        )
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


def test_store_is_idempotent_and_rejects_tampered_or_conflicting_gt(
    postgres_db: Engine, stored: _Stored, capsys: pytest.CaptureFixture[str]
) -> None:
    with postgres_db.connect() as connection:
        serve_attempts = connection.execute(select(ServeAttempt)).all()
    first = _cli(capsys, *stored.store_args())
    clips = len(stored.document["points"])
    assert first["created"] is True
    assert first["lineage"] == "same_release"
    clip_name = stored.video.clips[0].v4.clip.clip_name
    clip_id = stored.inputs.layout.clip_id(clip_name)
    assert first["serve_observations_sha256"] == point_sha256({clip_id: {"e001": ("let", None)}})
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
    assert "visual observation and GT differ" in _fails(capsys, *stored.store_args())
    native.write_bytes(raw)
    assert "differs from --terminal-gt-sha256" in _fails(
        capsys, *stored.store_args({"--terminal-gt-sha256": "6" * 64}),
    )
    stored.document["points"][0]["rationale"] = "A different review."
    stored.write_annotations()
    assert "Stored outcome GT of the same version differs: gt_sha256" in _fails(capsys, *stored.store_args())
    native.write_bytes(raw)
    assert "Release manifest SHA-256 differs" in _fails(
        capsys, *stored.store_args(overrides={"--manifest-sha256": "5" * 64})
    )
    manifest = stored.inputs.root / "manifest.json"
    original_manifest = manifest.read_bytes()
    manifest.write_bytes(original_manifest + b"\n")
    try:
        assert "disagrees with the selected ingest run" in _fails(capsys, *stored.store_args())
    finally:
        manifest.write_bytes(original_manifest)
    with postgres_db.begin() as connection:
        connection.execute(
            update(PointOutcomeGtLabel)
            .where(PointOutcomeGtLabel.id == label.id)
            .values(rationale="Edited in place.")
        )
    assert "Stored outcome GT rows differ from the pinned file" in _fails(
        capsys, *stored.store_args()
    )
    assert _counts(postgres_db) == (1, clips, 2)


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
