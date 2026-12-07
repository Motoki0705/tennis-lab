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
    IngestRun,
    Organization,
    PointOutcomeGtLabel,
    PointOutcomeGtRelease,
    PointOutcomeGtServeAttempt,
    ServeAttempt,
    Team,
)
from src.tennis_scene.analytics.ingest.published_clip import (
    MATCH_ANNOTATION_SHA256,
    PUBLISHED_SCORE_SHA256,
)
from src.tennis_scene.analytics.ingest.score_adapter import read_scores
from src.tennis_scene.analytics.ingest.v4_reader import read_v4
from src.tennis_scene.analytics.input_policy import InputPolicy
from tests.support.tennis_scene.analytics_ingest import (
    IngestFixture,
    digest,
    make_ingest_fixture,
    write_json,
)
from tests.support.tennis_scene.analytics_outcome_gt import outcome_gt_document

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
    gt: Path
    serve_observations: Path

    def store_args(
        self, gt: Path | None = None, overrides: dict[str, str] | None = None
    ) -> list[str]:
        gt = gt or self.gt
        values = {
            "--terminal-gt": str(gt),
            "--terminal-gt-sha256": digest(gt),
            "--serve-observations": str(self.serve_observations),
            "--serve-observations-sha256": digest(self.serve_observations),
            "--benchmark": str(self.inputs.root),
            "--manifest-sha256": self.inputs.manifest_sha256,
            "--ingest-run": str(self.ids["ingest_run_id"]),
            "--owner-team": str(self.owner),
            **(overrides or {}),
        }
        return [
            "outcome-gt",
            "store",
            *(item for pair in values.items() for item in pair),
        ]

    def policy_args(
        self, sources: str = "ai_draft,human_reviewed,human_corrected", *, minimum: str = "high"
    ) -> list[str]:
        return [
            "--terminal-gt-sha256",
            digest(self.gt),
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
    document = outcome_gt_document(
        read_scores(release, inputs.match_directory, inputs.resolver())
    )
    # The deciding net error is an AI draft. Drafts still keep their own kind.
    document["points"][0].update(
        confidence="high", provenance="ai_draft", reviewer="ai:fixture"
    )
    gt = tmp_path / "terminal_cause_gt.v1.json"
    write_json(gt, document)
    serve_observations = tmp_path / "serves.tsv"
    clip = document["points"][0]["clip_id"].rsplit("_", 1)[1]
    serve_observations.write_text(
        f"clip\tevent\tresult\tfault_cause\n{clip}\t001\tlet\t-\n"
    )
    return _Stored(inputs, owner, ids, document, gt, serve_observations)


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
    assert first["serve_observations_sha256"] == digest(stored.serve_observations)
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

    wrong_observations = stored.gt.parent / "wrong-serves.tsv"
    wrong_observations.write_text(
        stored.serve_observations.read_text().replace("let\t-", "fault\tnet")
    )
    assert "Serve observations SHA-256 differs" in _fails(
        capsys,
        *stored.store_args(overrides={"--serve-observations": str(wrong_observations)}),
    )
    assert "visual observation and GT differ" in _fails(
        capsys,
        *stored.store_args(
            overrides={
                "--serve-observations": str(wrong_observations),
                "--serve-observations-sha256": digest(wrong_observations),
            }
        ),
    )
    tampered = stored.gt.parent / "tampered.json"
    tampered.write_bytes(stored.gt.read_bytes() + b"\n")
    assert "differs from --terminal-gt-sha256" in _fails(
        capsys,
        *stored.store_args(tampered, {"--terminal-gt-sha256": digest(stored.gt)}),
    )
    changed = json.loads(json.dumps(stored.document))
    changed["points"][0]["rationale"] = "A different review."
    revised = stored.gt.parent / "revised.json"
    write_json(revised, changed)
    assert "Stored outcome GT of the same version differs: gt_sha256" in _fails(
        capsys, *stored.store_args(revised)
    )
    other = json.loads(json.dumps(stored.document))
    other["inputs"]["v4_manifest_sha256"] = "4" * 64
    unrelated = stored.gt.parent / "unrelated.json"
    write_json(unrelated, other)
    assert "neither the ingested release nor its base" in _fails(
        capsys, *stored.store_args(unrelated)
    )
    other = json.loads(json.dumps(stored.document))
    other["inputs"]["projects_sha256"] = "6" * 64
    write_json(unrelated, other)
    assert "annotation pin differs from the ingest run" in _fails(
        capsys, *stored.store_args(unrelated)
    )
    assert "disagrees with the selected ingest run" in _fails(
        capsys, *stored.store_args(overrides={"--manifest-sha256": "5" * 64})
    )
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
    assert main(["db", "downgrade", "0004"]) == 0
    assert _counts(postgres_db) == (1, clips, 2)
    assert main(["db", "upgrade"]) == 0
    assert _counts(postgres_db) == (1, clips, 2)


def test_replay_fixed_gt_across_verified_match_migration(
    postgres_db: Engine, stored: _Stored, capsys: pytest.CaptureFixture[str]
) -> None:
    stored.document["inputs"]["projects_sha256"] = PUBLISHED_SCORE_SHA256
    write_json(stored.gt, stored.document)
    run = update(IngestRun).where(IngestRun.id == stored.ids["ingest_run_id"])
    with postgres_db.begin() as connection:
        connection.execute(run.values(projects_json_sha256=PUBLISHED_SCORE_SHA256))

    first = _cli(capsys, *stored.store_args())
    assert first["created"] is True
    assert first["projects_json_sha256"] == PUBLISHED_SCORE_SHA256
    legacy_replay = _cli(capsys, *stored.store_args())
    assert legacy_replay == {**first, "created": False}

    with postgres_db.begin() as connection:
        connection.execute(run.values(projects_json_sha256=MATCH_ANNOTATION_SHA256))
    assert _cli(capsys, *stored.store_args()) == legacy_replay

    release = update(PointOutcomeGtRelease).where(
        PointOutcomeGtRelease.id == first["point_outcome_gt_release_id"]
    )
    with postgres_db.begin() as connection:
        connection.execute(release.values(projects_json_sha256=MATCH_ANNOTATION_SHA256))
    assert _cli(capsys, *stored.store_args()) == {
        **legacy_replay, "projects_json_sha256": MATCH_ANNOTATION_SHA256,
    }

    with postgres_db.begin() as connection:
        connection.execute(release.values(projects_json_sha256="6" * 64))
    assert "Stored outcome GT of the same version differs: projects_json_sha256" in _fails(
        capsys, *stored.store_args()
    )
    assert _counts(postgres_db) == (1, len(stored.document["points"]), 2)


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


def test_store_keeps_v1_and_v2_releases_independent(
    postgres_db: Engine, stored: _Stored, capsys: pytest.CaptureFixture[str], tmp_path: Path,
) -> None:
    v1 = _cli(capsys, *stored.store_args())
    v2_path = tmp_path / "terminal_cause_gt.v2.json"
    stored.document["version"] = 2
    stored.document["points"][1]["review_conflict"] = {
        "status": "pending_human_review", "reason": "winner disagrees with the reviewed cause",
    }
    write_json(v2_path, stored.document)
    v2 = _cli(capsys, *stored.store_args(v2_path))
    assert v2["point_outcome_gt_release_id"] != v1["point_outcome_gt_release_id"]
    assert _cli(capsys, *stored.store_args())["created"] is False
    assert _cli(capsys, *stored.store_args(v2_path))["created"] is False
    with postgres_db.connect() as connection:
        releases = connection.execute(select(
            PointOutcomeGtRelease.gt_version, PointOutcomeGtRelease.gt_sha256,
        ).order_by(PointOutcomeGtRelease.gt_version)).all()
        assert releases == [(1, digest(stored.gt)), (2, digest(v2_path))]
        evidence = connection.scalars(select(PointOutcomeGtLabel.evidence_json)
            .where(PointOutcomeGtLabel.release_id == v2["point_outcome_gt_release_id"])).all()
        assert [row["human_review_conflict"] for row in evidence if "human_review_conflict" in row] == [
            "winner disagrees with the reviewed cause"
        ]
    assert "GT v2" in _fails(capsys, "db", "downgrade", "0009")


def test_medium_gt_reference_policy_persists_and_retraces_the_label(
    postgres_db: Engine, stored: _Stored, capsys: pytest.CaptureFixture[str]
) -> None:
    stored.document["points"][0]["confidence"] = "medium"
    write_json(stored.gt, stored.document)
    receipt = _cli(capsys, *stored.store_args())
    assert receipt["confidence"]["medium"] == 1
    assert "medium-confidence outcome GT labels (1)" in _fails(capsys, "db", "downgrade", "0007")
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
    assert adopted["record"]["release"]["gt_sha256"] == digest(stored.gt)
    assert _cli(capsys, *high_args)["metric_snapshots"] == high["metric_snapshots"]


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
    assert labels[0]["record"]["release"]["gt_sha256"] == digest(stored.gt)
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
