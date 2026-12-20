from __future__ import annotations

import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import pytest

from src.tasks.event_vlm.db_qa import (
    ALL_QUESTION_TYPES,
)
from src.tasks.event_vlm.db_qa.__main__ import main
from src.tasks.event_vlm.db_qa.schema import LedgerQaRecord
from src.tasks.event_vlm.db_qa.snapshot import SNAPSHOT_VERSION
from src.tasks.event_vlm.serving.registry import Registry
from src.tennis_scene.analytics.facts.reader import project_facts
from tests.support.tasks.event_qa import (
    _GT_SHA_V1,
    _GT_SHA_V2,
    _SCOPE,
    _camera_origins,
    _minimal_snapshot,
    _project,
)


def test_cli_reads_scoped_snapshot_and_policy(tmp_path: Path) -> None:
    snapshot = _minimal_snapshot()
    ledger = _project(snapshot)
    path = tmp_path / "snapshot.json"
    policy_folder = tmp_path / "policy"
    policy_folder.mkdir()
    policy = policy_folder / "policy.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": SNAPSHOT_VERSION,
                "scope": asdict(_SCOPE),
                "tables": snapshot,
            }
        )
    )
    policy.write_text(
        json.dumps(
            {
                "schema_version": "analytics_fact_policy.v1",
                "thresholds": {},
                "training": {
                    "split": "train",
                    "scope": {},
                    "inputs": {"ingest": ledger.input_configuration},
                },
                "groups": [],
            }
        )
    )
    output = tmp_path / "qa"
    args = [
        "generate",
        "--snapshot",
        str(path),
        "--policy",
        str(policy),
        "--output",
        str(output),
    ]
    assert main(args) == 0
    assert not (output / "test.jsonl").exists()
    rows = (output / "train.jsonl").read_text().splitlines()
    assert {json.loads(row)["v4_manifest_sha256"] for row in rows} == {"b" * 64}
    records = [LedgerQaRecord.model_validate_json(row) for row in rows]
    assert {row.question_type for row in records} == set(ALL_QUESTION_TYPES)
    registry = Registry.model_validate(
        {
            "schema_version": 1,
            "models": [],
            "datasets": [
                {
                    "dataset_id": "qa-fixture",
                    "version": "fixture-v1",
                    "kind": "db_qa",
                    "manifest": {
                        "path": "qa/manifest.json",
                        "sha256": sha256((output / "manifest.json").read_bytes()).hexdigest(),
                    },
                    "splits": ["train"],
                }
            ],
        }
    )
    balanced = [
        json.loads(line)
        for line in (output / "train_balanced.jsonl").read_text().splitlines()
    ]
    samples = registry.list_samples("qa-fixture", "train", data_root=tmp_path)
    assert [sample.sample_id for sample in samples] == [
        f"{row['record']['variant_id']}/repeat-{row['repeat_index']}"
        for row in balanced
    ]
    with pytest.raises(FileExistsError):
        main(args)

    label = snapshot["point_outcome_gt_labels"][0]
    label["evidence_json"] = {"sequence_binding": {"projection_id": None}}
    snapshot["point_outcome_gt_releases"].append({"id": 2, "gt_sha256": _GT_SHA_V2})
    snapshot["point_outcome_gt_labels"].append({**label, "id": 1299, "release_id": 2})
    path.write_text(json.dumps({"schema_version": SNAPSHOT_VERSION, "scope": asdict(_SCOPE), "tables": snapshot}))
    with pytest.raises(ValueError, match="--gt-release-sha256"):
        main([*args[:-1], str(tmp_path / "ambiguous")])
    assert main([*args[:-1], str(tmp_path / "selected"), "--gt-release-sha256", _GT_SHA_V1]) == 0


def test_score_cli_reads_saved_v2_and_v3_records(tmp_path: Path) -> None:
    # Spell the saved fields independently of the generator and current models.
    record = {
        "variant_id": "variant",
        "question_type": "interval_shot_count",
        "split": "val",
        "dataset_id": "example",
        "video_id": "video_000",
        "clip_id": "clip_000",
        "match_point_key": "p000",
        "target_frames": [0],
        "question": "How many shots are in this rally?",
        "answer": {"answer_type": "integer", "value": 3, "answer_bucket": "3"},
        "window": {
            "clip_id": "clip_000",
            "start_frame": 0,
            "stop_frame": 2,
            "start_global_sec": 0.0,
            "stop_global_sec": 0.5,
            "extends_beyond_clip_end": False,
            "fps": 4.0,
            "sampling_mode": "uniform",
            "sample_frames": [0, 1],
            "sample_relative_sec": [0.0, 0.25],
            "camera_ids": ["cam0"],
            "camera_origins": {"cam0": _camera_origins(0, 2, 4.0)[0]},
            "camera_physical_frame_spans": {"cam0": [0, 1]},
            "layout": "separate",
            "cell_size": [32, 32],
            "composed_size": [32, 32],
            "estimated_video_tokens": 1,
        },
        "snapshot_sha256": "a" * 64,
        "v4_manifest_sha256": "b" * 64,
    }
    source = {"table": "ball_events", "row_id": 1}
    saved_rows = [
        {
            **record,
            "question_id": "saved-v2",
            "schema_version": "event_vlm.db_qa_record.v2",
            "evidence": [{**source, "role": "shot", "provenance": "annotation"}],
            "provenance_tier": "tier2_derived",
            "provenance_tags": ["annotation"],
        },
        {
            **record,
            "question_id": "saved-v3",
            "schema_version": "event_vlm.db_qa_record.v3",
            "anchor_events": ["event-1"],
            "evidence": [{
                "record_id": "contact-1",
                "kind": "contact_kind",
                "adoption_basis": "confirmed",
                "source": {**source, "field": "kind", "kind": "annotation"},
            }],
        },
    ]
    records_path = tmp_path / "saved.jsonl"
    records_path.write_text(
        "".join(json.dumps(row) + "\n" for row in saved_rows), encoding="utf-8",
    )
    predictions_path = tmp_path / "predictions.jsonl"
    predictions_path.write_text(
        '{"question_id":"saved-v2","prediction":"3"}\n'
        '{"question_id":"saved-v3","prediction":"4"}\n',
        encoding="utf-8",
    )
    output = tmp_path / "scores.json"

    assert main([
        "score", "--records", str(records_path),
        "--predictions", str(predictions_path), "--output", str(output),
    ]) == 0

    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["overall"]["count"] == 2
    assert report["overall"]["parse_errors"] == 0
    assert report["by_provenance_tier"]["tier2_derived"]["accuracy"] == 1.0
    assert report["by_adoption_basis"]["confirmed"]["accuracy"] == 0.0


def test_annotation_policy_selects_annotation_facts_in_a_reviewed_snapshot(
    tmp_path: Path,
) -> None:
    snapshot = _minimal_snapshot()
    _project(snapshot)
    snapshot["ingest_runs"][0]["summary_json"]["input_mode"] = "annotated_sequence"
    snapshot["point_outcome_gt_labels"][0]["evidence_json"] = {
        "sequence_binding": {"projection_id": None},
    }
    annotation = project_facts(snapshot, _SCOPE, reviewed=False)
    path = tmp_path / "snapshot.json"
    path.write_text(json.dumps({
        "schema_version": SNAPSHOT_VERSION,
        "scope": asdict(_SCOPE),
        "tables": snapshot,
    }))
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({
        "schema_version": "analytics_fact_policy.v1",
        "thresholds": {},
        "training": {
            "split": "train",
            "scope": {},
            "inputs": {
                "ingest": annotation.input_configuration,
                "statistics_mode": "annotated_sequence",
            },
        },
        "groups": [],
    }))
    output = tmp_path / "qa"
    assert main([
        "generate", "--snapshot", str(path), "--policy", str(policy),
        "--output", str(output),
    ]) == 0
    assert (output / "train.jsonl").stat().st_size > 0


@pytest.mark.parametrize(
    ("has_v2", "override", "error"),
    [
        (True, None, None),
        (True, _GT_SHA_V1, "GT release differs from the reviewed fact policy"),
        (False, None, "Expected one outcome GT release with the requested SHA-256"),
    ],
    ids=("uses-policy-pin", "rejects-override", "rejects-missing-release"),
)
def test_reviewed_qa_cli_requires_the_policy_gt(
    tmp_path: Path, has_v2: bool, override: str | None, error: str | None
) -> None:
    snapshot = _minimal_snapshot()
    _project(snapshot)
    snapshot["ingest_runs"][0]["summary_json"]["input_mode"] = "annotated_sequence"
    label = snapshot["point_outcome_gt_labels"][0]
    label["evidence_json"] = {"sequence_binding": {"projection_id": None}}
    if has_v2:
        snapshot["point_outcome_gt_releases"].append({"id": 2, "gt_sha256": _GT_SHA_V2})
        snapshot["point_outcome_gt_labels"].append({
            **label, "release_id": 2, "id": 1299, "terminal_cause": "out_wide",
        })
    ingest = project_facts(snapshot, _SCOPE, reviewed=False).input_configuration
    path = tmp_path / "snapshot.json"
    path.write_text(json.dumps({
        "schema_version": SNAPSHOT_VERSION,
        "scope": asdict(_SCOPE),
        "tables": snapshot,
    }))
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({
        "schema_version": "analytics_fact_policy.v1",
        "thresholds": {},
        "training": {
            "split": "train",
            "scope": {},
            "inputs": {
                "ingest": ingest,
                "statistics_mode": "reviewed_sequence",
                "outcome_gt": {
                    "gt_sha256": _GT_SHA_V2,
                    "sources": ["human_reviewed", "human_corrected"],
                    "min_confidence": "high",
                },
            },
        },
        "groups": [],
    }))
    output = tmp_path / "qa"
    args = [
        "generate",
        "--snapshot",
        str(path),
        "--policy",
        str(policy),
        "--output",
        str(output),
    ]
    if override is not None:
        args.extend(("--gt-release-sha256", override))
    if error is not None:
        with pytest.raises(ValueError, match=error):
            main(args)
        assert not output.exists()
        return
    assert main(args) == 0
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["gt_release_sha256"] == _GT_SHA_V2
    causes = [
        row.answer.value
        for line in (output / "train.jsonl").read_text().splitlines()
        if (row := LedgerQaRecord.model_validate_json(line)).question_type == "point_terminal_cause"
    ]
    assert causes == ["out_wide"]
