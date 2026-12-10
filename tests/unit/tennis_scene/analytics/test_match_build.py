"""Exercise the analytics receipt workflow without requiring PostgreSQL."""

from __future__ import annotations

import json
import subprocess
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.tennis_scene.analytics.__main__ import main as analytics_main
from src.tennis_scene.analytics.match_build import build
from src.tennis_scene.analytics.match_build.build import (
    PolicyChoice,
    build_match_analytics,
)
from src.tennis_scene.analytics.match_build.database import DatabaseSpec
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.match_manifest import (
    generate_match_manifest,
    verify_match_manifest,
)
from src.tennis_scene.point_outcomes import (
    read_match_point_outcomes,
    review_input_sha256,
)
from src.utils.checksum import dual_sha256
from src.utils.io import write_json_atomic
from tests.support.tennis_scene.analytics_ingest import make_ingest_fixture


@pytest.fixture
def match(tmp_path: Path) -> MatchLayout:
    layout = make_ingest_fixture(tmp_path).layout
    write_json_atomic(
        layout.point_outcome_review_json,
        {
            "schema_version": 1,
            "match_id": layout.match_id,
            "created_by": "human",
            "rounds": [],
        },
    )
    splits = json.loads(layout.evaluation_splits_json.read_bytes())
    splits["splits"] = {"train": [], "val": [], "test": list(layout.clip_names())}
    write_json_atomic(layout.evaluation_splits_json, splits)
    generate_match_manifest(layout.root)
    return layout


@pytest.fixture
def calls(match: MatchLayout, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    log: list[str] = []

    def start(spec: DatabaseSpec, *, data: Path) -> SimpleNamespace:
        log.append("start-database")
        data.mkdir()
        return SimpleNamespace(
            receipt=lambda: {"instance": spec.instance, "container": spec.container},
            environment=dict,
            psql=lambda *args, **kwargs: (
                "7" if kwargs.get("input_text") == build._OWNER_TEAM else "f"
            ),
        )

    def remove(spec: DatabaseSpec) -> None:
        assert spec.instance is not None
        log.append("remove-database")

    run_system = subprocess.run

    def run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        if argv[1:3] != ["-m", "src.tennis_scene.analytics"]:
            return run_system(argv, **kwargs)
        _, _, _, command, *args = argv
        log.append(command)
        if command == "audit":
            with redirect_stdout(StringIO()) as capture:
                code = analytics_main([command, *args])
            return subprocess.CompletedProcess(argv, code, capture.getvalue().encode(), b"")
        if command == "db":
            stdout = (
                b"" if args == ["upgrade"] else b"No new upgrade operations detected.\n"
            )
            return subprocess.CompletedProcess(argv, 0, stdout, b"")
        receipt: dict[str, Any] = {}
        if command == "ingest":
            players = (
                Path(kwargs["cwd"]) / args[args.index("--sequence-player-output") + 1]
            )
            write_json_atomic(players, {"observations": []})
            receipt = {"match_context_id": 23, "ingest_run_id": 31}
        if command == "outcome-gt":
            reviewed = bool(
                json.loads(match.point_outcome_review_json.read_bytes())["rounds"]
            )
            receipt = {
                "gt_sha256": "f" * 64,
                "label_source_kinds": {"human_reviewed": 1, "ai_draft": 2}
                if reviewed
                else {"ai_draft": 3},
            }
        if command == "metrics":
            mode = args[args.index("--mode") + 1]
            reviewed = "--terminal-gt-sha256" in args
            assert reviewed == (mode == "reviewed_sequence")
            assert "--fact-policy" not in args
            receipt = {
                "mode": mode,
                "clip_count": 3,
                "fact_policy_sha256": None,
                "statistics_version": "fixture",
                "outcome_gt_policy": {"sources": ["human_reviewed", "human_corrected"]}
                if reviewed
                else None,
                "point_outcomes": [{}] * 3 if reviewed else [],
                "metric_snapshots": [{"status": "unavailable"}],
            }
        return subprocess.CompletedProcess(argv, 0, json.dumps(receipt).encode(), b"")

    monkeypatch.setattr(build, "start_database", start)
    monkeypatch.setattr(build, "remove_database", remove)
    monkeypatch.setattr(build.subprocess, "run", run)
    return log


def _save_review(layout: MatchLayout) -> None:
    outcome = read_match_point_outcomes(layout)
    clip_id, draft = next(iter(outcome.drafts.items()))
    write_json_atomic(
        layout.point_outcome_review_json,
        {
            "schema_version": 1,
            "match_id": layout.match_id,
            "created_by": "human",
            "rounds": [
                {
                    "date": "2026-12-09",
                    "reviewer": {"kind": "human", "role": "human"},
                    "points": [
                        {
                            "clip_name": layout.clip_name(clip_id),
                            "input_sha256": review_input_sha256(
                                draft, outcome.annotation_digests()[clip_id]
                            ),
                            "provenance": "human_reviewed",
                            "changes": {},
                            "reviewed": None,
                            "note": None,
                        }
                    ],
                }
            ],
        },
    )


def test_reviewed_waits_resumes_and_verifies_completed_statistics(
    match: MatchLayout,
    tmp_path: Path,
    calls: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    output = tmp_path / "statistics"
    folder = output / "reviewed_sequence"
    strict = PolicyChoice("strict")
    argv = [
        "match-build",
        "run",
        str(match.root),
        "--output",
        str(output),
        "--database",
        "cleanup",
        "--strict",
    ]
    assert analytics_main(argv) == 3
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "waiting_for_input"
    assert "human_annotation/point_outcome_review.json" in result["resume"]
    assert calls[-2:] == ["outcome-gt", "remove-database"]
    assert not (folder / "statistics.json").exists()
    state = json.loads((folder / "progress.json").read_bytes())
    assert state["stages"]["outcome-gt"]["status"] == "complete"
    assert state["stages"]["statistics"]["status"] == "not_run"
    assert state["database"]["state"] == "removed"
    assert json.loads((folder / "upgrade.json").read_bytes())["stdout"] == ""
    assert (
        "No new upgrade operations"
        in json.loads((folder / "schema.json").read_bytes())["stdout"]
    )
    audit = folder / "ingest-audit.json"
    before_review = audit.read_bytes()
    assert json.loads(before_review)["input_hashes"]["match_sha256sums_sha256"] == dual_sha256(
        match.checksums
    )

    _save_review(match)
    assert analytics_main(argv) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "complete"
    assert calls.count("audit") == 2
    assert calls[-3:] == ["positioning", "metrics", "remove-database"]
    state = json.loads((folder / "progress.json").read_bytes())
    new_checksums = json.loads(audit.read_bytes())["input_hashes"]["match_sha256sums_sha256"]
    assert new_checksums == state["match"]["checksums_sha256"] == dual_sha256(match.checksums)
    assert before_review != audit.read_bytes()
    receipt = folder / "statistics.json"
    report = json.loads(receipt.read_bytes())
    assert report["mode"] == "reviewed_sequence"
    assert report["outcome_gt_policy"]["sources"] == [
        "human_reviewed",
        "human_corrected",
    ]
    assert report["fact_policy_selection"] == "strict"
    assert report["fact_policy_sha256"] is None
    verify_match_manifest(match.root)

    # Reopen a completed receipt produced by the old resume path, which pinned
    # the pre-review audit even after rebuilding the database with the new review.
    audit.write_bytes(before_review)
    state["stages"]["ingest-audit"]["sha256"][audit.name] = dual_sha256(audit)
    write_json_atomic(folder / "progress.json", state)
    commands = (folder / "commands.sh").read_bytes()
    calls.clear()
    assert build_match_analytics(
        match.root, output, choice=strict, database_lifetime="cleanup"
    ) == result
    assert calls == ["audit"]
    assert json.loads(audit.read_bytes())["input_hashes"]["match_sha256sums_sha256"] == new_checksums
    assert (folder / "commands.sh").read_bytes().startswith(commands)

    calls.clear()
    assert (
        build_match_analytics(
            match.root, output, choice=strict, database_lifetime="cleanup"
        )
        == result
    )
    assert not calls
    receipt.write_text("{}")
    with pytest.raises(ValueError, match="Completed analytics receipt has changed"):
        build_match_analytics(
            match.root, output, choice=strict, database_lifetime="cleanup"
        )


def test_annotation_only_requires_an_explicit_policy_and_does_not_use_reviewed_sources(
    match: MatchLayout,
    tmp_path: Path,
    calls: list[str],
) -> None:
    output = tmp_path / "statistics"
    folder = output / "annotated_sequence"
    mode = "annotated_sequence"
    missing = build_match_analytics(
        match.root, output, mode=mode, database_lifetime="cleanup"
    )
    assert missing["status"] == "waiting_for_input"
    assert "--strict" in missing["resume"]
    derive = build_match_analytics(
        match.root,
        output,
        mode=mode,
        choice=PolicyChoice("derive"),
        database_lifetime="cleanup",
    )
    assert derive["stage"] == "fact-audit"
    assert "train" in derive["reason"]
    assert not (folder / "statistics.json").exists()
    assert "metrics" not in calls

    result = build_match_analytics(
        match.root,
        output,
        mode=mode,
        choice=PolicyChoice("strict"),
        database_lifetime="cleanup",
    )
    assert result["status"] == "complete"
    report = json.loads((folder / "statistics.json").read_bytes())
    assert report["mode"] == "annotated_sequence"
    assert report["outcome_gt_policy"] is None
    assert report["fact_policy_selection"] == "strict"
    assert not (output / "reviewed_sequence").exists()
    assert "positioning" not in calls


def test_score_gap_holds_reviewed_build_and_leaves_annotated_sequence_available(
    match: MatchLayout,
    tmp_path: Path,
    calls: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    document = json.loads(match.score_json.read_bytes())
    document["scores"]["clip_030"]["before"]["points"] = [2, 1]
    write_json_atomic(match.score_json, document)
    generate_match_manifest(match.root)
    audit = ["audit", "--match-directory", str(match.root)]
    assert analytics_main(audit) == 1
    assert "clip_030: score chain or server order" in capsys.readouterr().err

    output = tmp_path / "statistics"
    strict = PolicyChoice("strict")
    reviewed = build_match_analytics(
        match.root, output, choice=strict, database_lifetime="cleanup"
    )
    folder = output / "reviewed_sequence"
    audit_receipt = json.loads((folder / "ingest-audit.json").read_bytes())
    assert reviewed["status"] == "waiting_for_input"
    assert reviewed["stage"] == "outcome-gt"
    assert reviewed["reason"] == audit_receipt["reason"]
    assert "Publish the corrected inputs" in reviewed["resume"]
    assert audit_receipt["reason_code"] == "human_score_chain_mismatch"
    assert audit_receipt["clip_id"] == "match_001/clip_030"
    state = json.loads((folder / "progress.json").read_bytes())
    assert state["stages"]["identity"]["status"] == "complete"
    assert state["stages"]["statistics"]["status"] == "not_run"
    assert not (folder / "statistics.json").exists()
    assert "outcome-gt" not in calls

    annotated = build_match_analytics(
        match.root,
        output,
        mode="annotated_sequence",
        choice=strict,
        database_lifetime="cleanup",
    )
    folder = output / "annotated_sequence"
    assert annotated["status"] == "complete"
    assert json.loads((folder / "ingest-audit.json").read_bytes()) == audit_receipt
    state = json.loads((folder / "progress.json").read_bytes())
    assert state["stages"]["outcome-gt"]["status"] == "not_run"
    report = json.loads((folder / "statistics.json").read_bytes())
    assert report["mode"] == "annotated_sequence"
    assert report["outcome_gt_policy"] is None
    assert "outcome-gt" not in calls


def test_analytics_refuses_mutated_match_files_before_resuming(
    match: MatchLayout,
    tmp_path: Path,
    calls: list[str],
) -> None:
    output = tmp_path / "statistics"
    strict = PolicyChoice("strict")
    build_match_analytics(
        match.root, output, choice=strict, database_lifetime="cleanup"
    )
    calls.clear()
    match.score_json.write_bytes(match.score_json.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA256SUMS disagrees"):
        build_match_analytics(
            match.root, output, choice=strict, database_lifetime="cleanup"
        )
    assert not calls


def test_first_annotated_build_refuses_replaced_synchronized_media(
    match: MatchLayout,
    tmp_path: Path,
    calls: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    output = tmp_path / "statistics"
    media = match.clip_video("clip_009", "cam0")
    media.write_bytes(b"replacement synchronized video")
    argv = [
        "match-build", "run", str(match.root), "--output", str(output),
        "--mode", "annotated_sequence", "--database", "cleanup", "--strict",
    ]
    assert analytics_main(argv) == 1
    error = capsys.readouterr().err
    assert "clip_009: stale scene media or clip metadata" in error
    assert not (output / "annotated_sequence" / "statistics.json").exists()
    assert not calls


def test_shared_database_names_are_rejected_for_both_resources() -> None:
    for container, volume in (
        ("tennis-web-dev-match", "data"),
        ("temporary-db", "tennis-lab-3714-data"),
    ):
        with pytest.raises(ValueError, match="Shared databases are refused"):
            DatabaseSpec(container, volume, "test-owner")
