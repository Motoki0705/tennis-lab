from __future__ import annotations

import json
from contextlib import nullcontext
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from alembic import command
from sqlalchemy import Engine, select

from src.tennis_scene.analytics.__main__ import main
from src.tennis_scene.analytics.db.connection import migration_config
from src.tennis_scene.analytics.db.models import FactTestScoreReceipt
from src.tennis_scene.analytics.export import DOMAIN_TABLES, Record
from src.tennis_scene.analytics.facts import audit_cli
from src.tennis_scene.analytics.facts.context import Tables
from src.tennis_scene.analytics.facts.contracts import FactKind, FactLedger, Scope
from src.tennis_scene.analytics.facts.policy import (
    FactPolicy,
    Thresholds,
    derive_policy,
)
from src.tennis_scene.analytics.facts.readings import ReadingMode
from src.tennis_scene.analytics.facts.test_scoring import (
    TestScoringReceipt as ScoringReceipt,
)

pytestmark = [pytest.mark.integration, pytest.mark.postgres]


@pytest.mark.parametrize("frozen_before_qa", [False, True], ids=["current", "pre-qa"])
def test_audit_cli_scores_test_once_only_for_the_pinned_policy(
    postgres_db: Engine,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    frozen_before_qa: bool,
) -> None:
    command.upgrade(migration_config(), "head")
    table = FactTestScoreReceipt.__table__
    assert FactTestScoreReceipt.__tablename__ not in DOMAIN_TABLES
    match_directory = tmp_path / "match_001"
    match_directory.mkdir()
    clips: list[Record] = [
        {
            "id": i,
            "clip_id": f"match_001/clip_{i:03}",
            "split": split,
            "match_context_id": 1,
            "fps": 10.0,
            "num_frames": 12,
            "global_start_sec": 2.0 * i,
            "global_end_sec": 2.0 * i + 1.2,
            "metadata_json": {},
        }
        for i, split in enumerate(("train", "test"), start=1)
    ]
    manifest = json.dumps(
        {"clips": [{"clip_id": clip["clip_id"], "cameras": []} for clip in clips]}
    ).encode()
    (match_directory / "manifest.json").write_bytes(manifest)
    manifest_sha = sha256(manifest).hexdigest()
    gt_sha = "a" * 64
    archive = {
        "player_track_ids": np.arange(4),
        "player_position": np.zeros((4, 12, 3), dtype=np.float32),
        "player_valid": np.ones((4, 12), dtype=bool),
        "ball_3d": np.zeros((12, 3), dtype=np.float32),
        "ball_3d_valid": np.ones(12, dtype=bool),
    }
    benchmark = SimpleNamespace(
        manifest_sha256=manifest_sha,
        sidecars=SimpleNamespace(links_sha256="b" * 64),
        clips={
            row["clip_id"]: SimpleNamespace(
                clip_id=row["clip_id"],
                split=row["split"],
                scene=SimpleNamespace(sha256="c" * 64),
                validate_ingest=lambda _: None,
                open_archive=lambda: nullcontext(archive),
            )
            for row in clips
        },
    )
    events = [
        {
            "id": clip["id"] * 10,
            "clip_id": clip["id"],
            "source_event_id": "e1",
            "frame": 5,
            "kind": "bounce",
            "subtype": "bounce",
            "point_id": None,
            "event_source": "rule",
            "status": "probable",
            "court_side": 0,
            "in_point": True,
            "adopted": None,
            "statistical_eligible": True,
        }
        for clip in clips
    ]
    target: dict[str, list[Record]] = {
        "clips": clips,
        "ingest_runs": [
            {
                "id": 1,
                "summary_json": {"input_mode": "gt"},
                "definition_version": "test",
                "match_manifest_sha256": manifest_sha,
                "projects_json_sha256": "d" * 64,
                "derived_inputs_sha256": "e" * 64,
            }
        ],
        "points": [],
        "ball_events": events,
        "shot_hitter_estimates": [],
        "shot_geometry_features": [],
        "player_identity_maps": [],
        "team_pair_assignments": [],
        "serve_attempts": [],
        "point_outcome_gt_releases": [],
        "point_outcome_gt_labels": [],
        "point_outcome_gt_serve_attempts": [],
    }
    truth = {
        **target,
        "ball_events": [
            {
                **row,
                "status": "certain",
                "adopted": True,
                "event_source": "annotation",
            }
            for row in events
        ],
        "point_outcome_gt_releases": [
            {
                "id": 1,
                "gt_version": 2,
                "gt_sha256": gt_sha,
                "projects_json_sha256": "d" * 64,
                "serve_observations_sha256": "f" * 64,
            }
        ],
    }
    monkeypatch.setattr(
        audit_cli, "_read", lambda *_: (target, Scope(1, 1, 1), truth, Scope(1, 1, 2))
    )
    monkeypatch.setattr(
        audit_cli, "read_match_inventory", lambda *_, **__: SimpleNamespace(
            layout=SimpleNamespace(root=match_directory),
            manifest_sha256=manifest_sha,
            scene_index=lambda _: (None, {"source": {"videos": []}}),
        ),
    )
    monkeypatch.setattr(audit_cli.IdentityBenchmark, "load", lambda *_: benchmark)
    monkeypatch.setattr(
        audit_cli.FrozenInputs, "read", lambda *_: SimpleNamespace(
            identity=lambda _: SimpleNamespace(sidecars=benchmark.sidecars),
        ),
    )
    monkeypatch.setattr(audit_cli, "read_match_visual_labels", lambda *_: ({}, "b" * 64))
    monkeypatch.setattr(
        audit_cli,
        "_native_identity_reference",
        lambda *_: {
            "player_identity_maps": [],
            "team_pair_assignments": [],
        },
    )
    scene_path = tmp_path / "scenes.json"
    args = [
        "facts",
        "audit",
        "--match-context",
        "1",
        "--reference-match-context",
        "2",
        "--match-directory",
        str(match_directory),
        "--manifest-sha256",
        manifest_sha,
        "--terminal-gt-sha256",
        gt_sha,
        "--scenes-output",
        str(scene_path),
    ]
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    assert main(args) == 0
    raw = capsys.readouterr().out.encode()
    classifications = {FactKind.CONTACT_KIND, FactKind.CONTACT_SUBTYPE}
    kinds = classifications | {FactKind.CONTACT_COURT_SIDE}
    training_audit = raw
    if frozen_before_qa:
        project_current = audit_cli.project_facts

        def project_before_qa(tables: Tables, scope: Scope, **options: Any) -> FactLedger:
            projected: FactLedger = project_current(tables, scope, **options)
            return replace(
                projected,
                records=tuple(
                    row for row in projected.records if row.kind in classifications
                ),
            )

        with monkeypatch.context() as patch:
            patch.setattr(audit_cli, "project_facts", project_before_qa)
            assert main(args) == 0
            training_audit = capsys.readouterr().out.encode()
        assert (
            json.loads(training_audit)["inputs"]["ledger_sha256"]
            != (json.loads(raw)["inputs"]["ledger_sha256"])
        )
    audit_path = tmp_path / "audit.json"
    audit_path.write_bytes(training_audit)
    policy = tmp_path / "policy.json"
    second = tmp_path / "same-policy.json"
    for path in (policy, second):
        assert (
            main(
                [
                    "facts",
                    "policy",
                    "derive",
                    "--audit",
                    str(audit_path),
                    "--output",
                    str(path),
                ]
            )
            == 0
        )
        capsys.readouterr()
    assert policy.read_bytes() == second.read_bytes()
    digest = sha256(policy.read_bytes()).hexdigest()
    comparison = tmp_path / "comparison.json"
    policy_args = [
        *args,
        "--policy",
        str(policy),
        "--comparison-output",
        str(comparison),
    ]
    wrong_ledger = json.loads(training_audit)
    wrong_ledger["inputs"]["ledger_sha256"] = "f" * 64
    wrong_policy = derive_policy(json.dumps(wrong_ledger).encode())
    policy.write_bytes(wrong_policy)
    assert main([*policy_args, "--score-test", sha256(wrong_policy).hexdigest()]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "scope and inputs pinned" in captured.err
    policy.write_bytes(second.read_bytes())
    for invalid in (
        [*args, "--score-test", digest],
        [*policy_args, "--score-test", "0" * 64],
    ):
        assert main(invalid) == 1
        assert capsys.readouterr().out == ""
        with postgres_db.connect() as connection:
            assert connection.execute(select(table)).first() is None

    for score in (False, True):
        assert main([*policy_args, *(["--score-test", digest] if score else [])]) == 0
        captured = capsys.readouterr()
        report = json.loads(captured.out)
        expected = {"train", "val"} | ({"test"} if score else set())
        assert set(report["scored_splits"]) == expected
        assert report["clips_by_split"] == {"train": 1, "test": 1}
        expected_kinds = classifications if score and frozen_before_qa else kinds
        split_kinds = {
            (split, kind) for split in ("train", "test") for kind in expected_kinds
        }
        records = json.loads(scene_path.read_text(encoding="utf-8"))["records"]
        assert len(report["groups"]) == len(records) == len(split_kinds)
        assert {(group["split"], group["kind"]) for group in report["groups"]} == (
            split_kinds
        )
        assert {(row["split"], row["kind"]) for row in records.values()} == split_kinds
        for group in report["groups"]:
            assert group["count"] == 1
            if group["split"] not in expected:
                assert (
                    "reference_available" not in group
                    and "held_prediction_correct" not in group
                )
            elif group["kind"] in classifications:
                assert (
                    group["held_prediction_correct"]
                    == group["reference_available"]
                    == 1
                )
            else:
                assert group["reason"] == "contact_court_side_unresolved"
                assert group["reference_missing"] == 1
                assert group["held_prediction_evaluated"] == 0
        for row in records.values():
            assert row["policy"]["policy_sha256"] == digest
            if row["split"] not in expected:
                assert {"correct", "reference"}.isdisjoint(row)
            elif row["kind"] in classifications:
                assert row["correct"] is True
                assert row["reference"]["status"] == "independent"
            else:
                assert row["correct"] is None
                assert row["reference"]["status"] == "reference_missing"
        adoption = json.loads(comparison.read_bytes())
        test_groups = [
            entry for entry in adoption["groups"] if entry["split"] == "test"
        ]
        kind_modes = {(kind, mode) for kind in expected_kinds for mode in ReadingMode}
        assert len(test_groups) == len(kind_modes)
        assert {(group["kind"], group["mode"]) for group in test_groups} == kind_modes
        assert all(("wrong" in group) == score for group in test_groups)
        if not score:
            assert captured.out.encode() == raw
            with postgres_db.connect() as connection:
                assert connection.execute(select(table)).first() is None

    with postgres_db.connect() as connection:
        record = connection.execute(select(table.c.receipt)).scalar_one()
    assert record["policy_sha256"] == digest
    assert record["status"] == "completed"
    assert record["inputs"] == json.loads(training_audit)["inputs"]
    assert record["inputs"] == report["inputs"]
    assert record["results"]["readings"] == test_groups
    alternate = derive_policy(training_audit, Thresholds(min_comparisons=1))
    for index, policy_bytes in enumerate((policy.read_bytes(), alternate), start=1):
        monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / f"state-{index}"))
        policy.write_bytes(policy_bytes)
        assert (
            main([*policy_args, "--score-test", sha256(policy_bytes).hexdigest()]) == 1
        )
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "Test scoring has already been reserved or completed" in captured.err
        with postgres_db.connect() as connection:
            assert connection.execute(select(table.c.receipt)).scalar_one() == record

    # A second benchmark reserves the slot without finishing, as after a crash.
    document = json.loads(raw)
    document["inputs"]["ingest"]["benchmark_sha256"] = "9" * 64
    interrupted = FactPolicy.load(derive_policy(json.dumps(document).encode()))
    mismatched = {**interrupted.training_inputs, "other": "reference"}
    with pytest.raises(ValueError, match="scope and inputs pinned"):
        ScoringReceipt.reserve(
            postgres_db, interrupted, interrupted.sha256, document["scope"], mismatched
        )
    ScoringReceipt.reserve(
        postgres_db,
        interrupted,
        interrupted.sha256,
        document["scope"],
        document["inputs"],
    )
    with pytest.raises(ValueError, match="already been reserved"):
        ScoringReceipt.reserve(
            postgres_db,
            interrupted,
            interrupted.sha256,
            document["scope"],
            document["inputs"],
        )
    assert main(["db", "downgrade", "0014_published_match_summaries"]) == 1
    assert "Fact test score receipts require" in capsys.readouterr().err
