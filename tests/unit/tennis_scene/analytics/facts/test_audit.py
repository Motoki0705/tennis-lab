from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.tennis_scene.analytics.__main__ import _parser
from src.tennis_scene.analytics.export import json_export_sha256
from src.tennis_scene.analytics.facts.audit import (
    ReferenceStatus,
    Witness,
    choose_reference,
    summarize,
)
from src.tennis_scene.analytics.facts.contracts import (
    Candidate,
    Chain,
    Decision,
    FactKind,
    FactLedger,
    FactRecord,
    FactSource,
    FactSubject,
    MissingPrediction,
    Scope,
    SourceKind,
)
from src.tennis_scene.analytics.facts.references import (
    References,
    align_events,
    comparison_identity_value,
    for_scored_splits,
)
from src.tennis_scene.analytics.facts.scenes import (
    _scene_row,
    _video,
    _window,
    masked_coordinates,
)
from src.tennis_scene.analytics.statistics_outcome_gt import OutcomeGtPolicy


def _row(
    key: int,
    *,
    value: str | None = None,
    prediction: str | None = None,
    blockers: tuple[str, ...] = (),
    split: str = "train",
    kind: FactKind = FactKind.LANDING_RESULT,
    frame: int = 8,
    end_frame: int | None = None,
) -> FactRecord:
    subject = FactSubject(
        1, 1, "video/clip", split, str(key), frame=frame, end_frame=end_frame
    )
    source = FactSource("evidence", key, SourceKind.GEOMETRY, "value")
    if value is not None:
        return FactRecord(kind, subject, source, Decision.CONFIRMED, value=value)
    candidate = Candidate(prediction, source) if prediction is not None else None
    return FactRecord(
        kind,
        subject,
        source,
        Decision.HELD,
        prediction=candidate,
        candidates=(candidate,) if candidate is not None else (),
        prediction_missing_reason=None if candidate else MissingPrediction.NO_CANDIDATE,
        hold_reason="uncertain",
        chain=Chain.INHERITED if blockers else Chain.ROOT,
        dependencies=blockers,
        blocking_dependencies=blockers,
    )


def _clip() -> dict[str, Any]:
    return {"fps": 10.0, "num_frames": 40, "global_start_sec": 13.5}


def test_counts_separate_provenance_coverage_and_count_only_test() -> None:
    rows = (
        _row(1, prediction="in"),
        _row(2, prediction="out_wide"),
        _row(3),
        _row(4, prediction="in"),
        _row(5, prediction="in"),
        _row(6, prediction="in"),
        _row(7, value="in"),
        _row(8, value="out_long"),
        _row(9, value="in", split="test"),
    )
    kind = FactKind.LANDING_RESULT
    inside = Witness("in", "returned_in", {"frame": 35})
    outside = Witness("out_long", "gt_terminal_out", {"frame": 35})
    independent = choose_reference(kind, (inside,), same_source=False)
    refs = {
        rows[0].id: independent,
        rows[1].id: independent,
        rows[2].id: independent,
        rows[3].id: choose_reference(kind, (inside,), same_source=True),
        rows[4].id: choose_reference(kind, (inside, outside), same_source=False),
        rows[6].id: independent,
        rows[7].id: independent,
        rows[8].id: independent,
    }
    ledger = FactLedger(Scope(1, 1, 1), rows)
    audit, results = summarize(ledger, refs, {"train": 1, "test": 1})
    counts = {(row["split"], row["decision"]): row for row in audit["groups"]}
    assert counts["train", "held"] == {
        "split": "train",
        "kind": kind,
        "decision": "held",
        "reason": "uncertain",
        "count": 6,
        "root": 6,
        "inherited": 0,
        "reference_available": 3,
        "reference_same_source": 1,
        "reference_unresolved": 1,
        "reference_missing": 1,
        "held_prediction_correct": 1,
        "held_prediction_wrong": 1,
        "held_prediction_evaluated": 2,
        "held_without_prediction_with_reference": 1,
        "confirmed_correct": 0,
        "confirmed_wrong": 0,
        "confirmed_evaluated": 0,
    }
    assert counts["train", "confirmed"]["confirmed_correct"] == 1
    assert counts["train", "confirmed"]["confirmed_wrong"] == 1
    assert counts["test", "confirmed"] == {
        "split": "test",
        "kind": kind,
        "decision": "confirmed",
        "reason": None,
        "count": 1,
        "root": 0,
        "inherited": 0,
    }
    assert rows[8].id not in results
    reverse, _ = summarize(
        FactLedger(ledger.scope, rows[::-1]), refs, {"test": 1, "train": 1}
    )
    assert json_export_sha256(audit) == json_export_sha256(reverse)


def test_root_impact_counts_only_its_sole_dependents_as_unblocked() -> None:
    first, other = _row(1), _row(2)
    child = _row(3, blockers=(first.id,))
    grandchild = _row(4, blockers=(first.id, child.id))
    shared = _row(5, blockers=(grandchild.id, other.id))
    ledger = FactLedger(Scope(1, 1, 1), (shared, grandchild, other, child, first))
    report, _ = summarize(ledger, {}, {"train": 1})
    assert {
        item["record_id"]: (item["downstream_unblocked"], item["downstream_reachable"])
        for item in report["roots"]
    } == {first.id: (2, 3), other.id: (0, 1)}


def test_autonomous_event_matching_does_not_use_the_answer_or_cross_clips() -> None:
    def event(
        row_id: int,
        clip: int,
        frame: int,
        kind: str,
        *,
        annotation: bool = False,
    ) -> dict[str, Any]:
        return {
            "id": row_id,
            "clip_id": clip,
            "source_event_id": "e1",
            "frame": frame,
            "kind": kind,
            "adopted_in_v4": True if annotation else None,
            "in_point": True,
            "event_source": "annotation" if annotation else "rule",
            "status": "certain",
        }

    truth = {
        "clips": [{"id": 4, "clip_id": "c1"}, {"id": 5, "clip_id": "c2"}],
        "ball_events": [
            event(1, 4, 9, "bounce", annotation=True),
            event(2, 5, 50, "shot", annotation=True),
        ],
    }
    target = {
        "clips": [{"id": 21, "clip_id": "c1"}, {"id": 22, "clip_id": "c2"}],
        "ball_events": [
            event(11, 21, 10, "shot"),
            event(12, 21, 50, "shot"),
            event(13, 22, 49, "shot"),
        ],
    }
    aligned = align_events(target, truth)
    assert {key: (row["id"], row["kind"]) for key, row in aligned.items()} == {
        11: (1, "bounce"),
        13: (2, "shot"),
    }


def test_an_identity_interval_cannot_hide_a_disagreement_in_one_segment() -> None:
    row = _row(
        1, value="player_04", kind=FactKind.PLAYER_IDENTITY, frame=10, end_frame=30
    )
    ref = choose_reference(
        row.kind,
        (
            Witness(
                "player_02",
                "annotation_identity",
                {"start_frame": 10, "stop_frame_exclusive": 29},
            ),
            Witness(
                "player_01",
                "annotation_identity",
                {"start_frame": 29, "stop_frame_exclusive": 30},
            ),
        ),
        same_source=False,
        interval=True,
    )
    ledger = FactLedger(Scope(1, 1, 1), (row,))
    _, judgments = summarize(
        ledger,
        {row.id: ref},
        {"train": 1},
        normalize=lambda row, value: comparison_identity_value(
            row, value, {"player_04": "player_02"}
        ),
    )
    assert judgments[row.id].correct is False


def test_scene_window_keeps_source_frames_and_missing_coordinates() -> None:
    points = np.array(
        [[1.25, 2.5, -3.5], [71.0, 72.0, 73.0], [-4.5, 5.0, 6.5]], dtype=np.float32
    )
    assert masked_coordinates(points, np.array([True, False, True])) == [
        [1.25, 2.5, -3.5],
        None,
        [-4.5, 5.0, 6.5],
    ]
    row = _row(1, split="test", kind=FactKind.PLAYER_IDENTITY, frame=8, end_frame=10)
    clip = _clip()
    start, stop = _window(row, clip, {}, {})
    assert (start, stop) == (3, 15)
    scene = _scene_row(row, None, clip, start, stop)
    assert scene["fact_frame"] == 8
    assert scene["source_time_start_s"] == 13.8
    assert scene["source_time_end_s"] == 14.9
    assert "reference" not in scene and "correct" not in scene


def test_cli_requires_test_scoring_to_be_explicit() -> None:
    sha = "a" * 64
    args = [
        "facts",
        "audit",
        "--match-context",
        "1",
        "--benchmark",
        "test-benchmark",
        "--manifest-sha256",
        sha,
        "--data-root",
        "root",
        "--terminal-gt-sha256",
        sha,
        "--hitter-reference",
        "labels.csv",
        "--hitter-reference-sha256",
        sha,
    ]
    assert _parser().parse_args(args).score_test is False
    assert _parser().parse_args([*args, "--score-test"]).score_test is True
    tables: dict[str, list[dict[str, Any]]] = {
        "clips": [{"id": 1, "split": "train"}, {"id": 2, "split": "test"}],
        "ball_events": [{"id": 10, "clip_id": 1}, {"id": 11, "clip_id": 2}],
    }
    assert for_scored_splits(tables, frozenset(("train", "val")))["ball_events"] == [
        {"id": 10, "clip_id": 1},
    ]


def test_binary_landing_reference_preserves_details_and_detects_actual_conflict() -> (
    None
):
    witness = (
        Witness("out_wide", "gt_serve", {"row_id": 1}),
        Witness("out_long", "gt_terminal_out", {"row_id": 2}),
    )
    ref = choose_reference(FactKind.LANDING_RESULT, witness, same_source=False)
    assert ref.status == ReferenceStatus.INDEPENDENT and ref.witnesses == witness
    ref = choose_reference(
        FactKind.LANDING_RESULT,
        (*witness, Witness("in", "returned_in", {})),
        same_source=False,
    )
    assert ref.status == ReferenceStatus.UNRESOLVED


def test_score_provenance_and_pending_review_are_not_scored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.tennis_scene.analytics.facts import references

    monkeypatch.setattr(references, "_line_witnesses", lambda *_: {})
    clip = {"id": 1, "clip_id": "video/clip"}
    truth: dict[str, list[dict[str, Any]]] = {
        "clips": [clip],
        "ball_events": [],
        "team_pair_assignments": [],
        "player_identity_maps": [],
        "points": [
            {
                "id": 30,
                "clip_id": 1,
                "score_status": "confirmed",
                "score_source": "projects_json",
                "winner_team": "B",
                "server_team": "A",
                "score_before_json": None,
                "score_after_json": None,
            }
        ],
        "point_outcome_gt_releases": [
            {"id": 1, "gt_sha256": "a" * 64, "projects_json_sha256": "b" * 64}
        ],
        "point_outcome_gt_labels": [{"id": 3, "clip_id": 1, "evidence_json": {}}],
        "point_outcome_gt_serve_attempts": [],
    }
    policy = OutcomeGtPolicy.from_args("a" * 64, ("human_reviewed",), "high")
    copied = _row(1, value="A", kind=FactKind.POINT_WINNER)
    copied = replace(
        copied, source=replace(copied.source, kind=SourceKind.PROJECTS_JSON)
    )
    inferred = _row(2, prediction="A", kind=FactKind.POINT_WINNER)
    inputs = References(truth, truth, {}, "c" * 64, policy)
    assert inputs.for_record(copied).status == ReferenceStatus.SAME_SOURCE
    assert inputs.for_record(inferred).status == ReferenceStatus.INDEPENDENT
    assert inputs.for_record(inferred).witnesses[0].value == "B"
    truth["point_outcome_gt_labels"][0]["evidence_json"]["human_review_conflict"] = (
        "winner_disputed"
    )
    result = inputs.for_record(inferred)
    assert result.status == ReferenceStatus.UNRESOLVED
    assert result.reason == "human_review_conflict"


def test_video_reference_preserves_data_root_path_across_a_storage_link(
    tmp_path: Path,
) -> None:
    storage = tmp_path / "storage"
    storage.mkdir()
    (storage / "clip.mp4").write_bytes(b"metadata-only fixture")
    data = tmp_path / "data"
    data.mkdir()
    benchmark = data / "release"
    benchmark.symlink_to(storage, target_is_directory=True)
    refs = _video(
        benchmark,
        data,
        {**_clip(), "metadata_json": {}},
        [
            {
                "camera_id": "cam0",
                "path": "clip.mp4",
                "sha256": "c" * 64,
                "num_frames": 40,
                "fps": 10.0,
            }
        ],
    )
    assert refs == [
        {
            "camera_id": "cam0",
            "path": "release/clip.mp4",
            "fps": 10.0,
            "frame_offset": 0,
        }
    ]
