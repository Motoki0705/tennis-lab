from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.tennis_scene.analytics.__main__ import _parser
from src.tennis_scene.analytics.comparison.components import (
    training_identity_assignment,
)
from src.tennis_scene.analytics.export import Record, json_export_sha256
from src.tennis_scene.analytics.facts.audit import (
    ReferenceStatus,
    Witness,
    choose_reference,
    judge,
    summarize,
)
from src.tennis_scene.analytics.facts.context import Projection
from src.tennis_scene.analytics.facts.contracts import (
    Candidate,
    Chain,
    Decision,
    FactKind,
    FactLedger,
    FactRecord,
    FactSource,
    FactSubject,
    HoldOrigin,
    MissingPrediction,
    PredictionSelection,
    Scope,
    SourceKind,
)
from src.tennis_scene.analytics.facts.outcomes import project_gt_labels
from src.tennis_scene.analytics.facts.reference_points import point_references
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
from src.tennis_scene.analytics.identity.pairs import pair_key
from src.tennis_scene.analytics.sequence_outcomes import SEQUENCE_BINDING
from src.tennis_scene.analytics.statistics_outcome_gt import OutcomeGtPolicy

_GT_SHA = "a" * 64
_SCORE_SHA = "b" * 64
_POLICY = OutcomeGtPolicy.from_args(_GT_SHA, ("human_reviewed",), "high")


def _row(
    key: int,
    *,
    value: Any = None,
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
        hold_origin_missing_reason="source_evidence_unavailable",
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
        "duplicate_clip_records": 0,
        "duplicate_score_records": 0,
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
        "duplicate_clip_records": 0,
    }
    assert rows[8].id not in results
    reverse, _ = summarize(
        FactLedger(ledger.scope, rows[::-1]), refs, {"test": 1, "train": 1}
    )
    assert json_export_sha256(audit) == json_export_sha256(reverse)


def test_origin_groups_count_each_cause_and_grade_only_independent_train_val() -> None:
    def with_origin(row: FactRecord, *causes: str) -> FactRecord:
        return replace(
            row, hold_origin=HoldOrigin(
                "match_sequence", "multiple_candidates", {"max_distinct_values": 1},
                {"local_winner_resolved": False}, causes,
                PredictionSelection("most_likely_path", False),
            ),
            hold_origin_missing_reason=None,
        )

    gap, line = "serve_restart_tracking_gap", "near_line"
    train = with_origin(_row(1, kind=FactKind.POINT_WINNER, prediction="A"), gap, line)
    duplicate = with_origin(
        replace(_row(2, kind=FactKind.POINT_WINNER, prediction="B", split="val"),
                subject=replace(train.subject, split="val", clip_db_id=2)),
        gap,
    )
    test = with_origin(_row(3, kind=FactKind.POINT_WINNER, prediction="A", split="test"), gap)
    missing = _row(4, kind=FactKind.POINT_WINNER)
    reference = choose_reference(FactKind.POINT_WINNER, (Witness("A", "score", {}),), same_source=False)
    audit, judgments = summarize(
        FactLedger(Scope(1, 1, 1), (train, duplicate, test, missing)),
        {row.id: reference for row in (train, duplicate, test)},
        {"train": 1, "val": 1, "test": 1},
    )
    groups = {(row["split"], row["upstream_reason_code"]): row for row in audit["held_origin_groups"]}
    assert [groups["train", cause]["held_prediction_accuracy"] for cause in (gap, line)] == [1.0, 1.0]
    assert groups["val", gap]["duplicate_score_records"] == 1
    assert groups["val", gap]["held_prediction_accuracy"] is None
    assert groups["test", gap]["count"] == 1 and "held_prediction_accuracy" not in groups["test", gap]
    assert test.id not in judgments
    assert next(row for row in audit["hold_origin_coverage"] if row["split"] == "train") == {
        "split": "train", "held": 2, "available": 1, "missing_by_reason": {"source_evidence_unavailable": 1}
    }
    scene = _scene_row(train, None, _clip(), 0, 20)
    assert scene["hold_origin"] == train.to_record()["hold_origin"]


def test_overlapping_clips_count_the_same_physical_prediction_once() -> None:
    first = _row(1, kind=FactKind.CONTACT_KIND, prediction="shot")
    second = _row(2, kind=first.kind, prediction="bounce")
    second = replace(
        second,
        hold_reason="other_observation",
        subject=replace(
            second.subject,
            clip_id="video/overlap",
            clip_db_id=2,
            identity_key=first.subject.identity_key,
        ),
    )
    truth = choose_reference(
        first.kind, (Witness("shot", "annotated_contact", {}),), same_source=False
    )
    refs = {row.id: truth for row in (first, second)}
    scope = Scope(1, 1, 1)
    report, judgments = summarize(
        FactLedger(scope, (second, first)), refs, {"train": 2}
    )
    first_count, second_count = (
        next(group for group in report["groups"] if group["reason"] == row.hold_reason)
        for row in (first, second)
    )
    assert first_count["count"] == second_count["count"] == 1
    assert (
        second_count["duplicate_clip_records"]
        == second_count["duplicate_score_records"]
        == 1
    )
    assert (
        first_count["reference_available"]
        == first_count["held_prediction_correct"]
        == 1
    )
    assert (
        second_count["held_prediction_evaluated"]
        == second_count["held_prediction_wrong"]
        == 0
    )
    assert judgments[second.id].correct is False
    reverse, _ = summarize(FactLedger(scope, (first, second)), refs, {"train": 2})
    assert json_export_sha256(report) == json_export_sha256(reverse)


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
            "adopted": True if annotation else None,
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


@pytest.mark.parametrize(
    ("kind", "value"),
    [
        (FactKind.PLAYER_IDENTITY, "player_01"),
        (FactKind.COURT_PAIR, pair_key(("player_01", "player_03"))),
    ],
)
def test_unassigned_anonymous_identity_is_unresolved_even_when_names_match(
    kind: FactKind,
    value: str,
) -> None:
    # Train cannot break the tie for player_01. The matching label on val is coincidental.
    mapping = training_identity_assignment(
        Counter(
            {
                ("player_01", "player_01"): 5,
                ("player_01", "player_02"): 5,
                ("player_03", "player_03"): 5,
            }
        )
    )
    assert mapping == {"player_03": "player_03"}
    row = _row(1, value=value, kind=kind, split="val")
    ref = choose_reference(
        kind, (Witness(value, "annotation_identity", {}),), same_source=False
    )
    report, judgments = summarize(
        FactLedger(Scope(1, 1, 1), (row,)),
        {row.id: ref},
        {"val": 1},
        normalize=lambda fact, label: comparison_identity_value(fact, label, mapping),
    )
    [counts] = report["groups"]
    assert counts["reference_unresolved"] == 1 and counts["confirmed_evaluated"] == 0
    assert judgments[row.id].reference.reason == "anonymous_identity_mapping_unresolved"


def test_assigned_doubles_members_use_the_stored_pair_key() -> None:
    value = pair_key(("player_01", "player_03"))
    row = _row(1, value=value, kind=FactKind.COURT_PAIR)
    mapping = {"player_01": "player_04", "player_03": "player_02"}
    assert comparison_identity_value(row, value, mapping) == pair_key(
        ("player_02", "player_04")
    )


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
        "--match-directory",
        "match_001",
        "--manifest-sha256",
        sha,
        "--terminal-gt-sha256",
        sha,
    ]
    assert _parser().parse_args(args).score_test is None
    with pytest.raises(SystemExit):
        _parser().parse_args([*args, "--score-test"])
    assert _parser().parse_args([*args, "--score-test", sha]).score_test == sha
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


@pytest.fixture
def point_oracle(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[Record]]:
    from src.tennis_scene.analytics.facts import references

    monkeypatch.setattr(references, "_line_witnesses", lambda *_: {})
    return {
        "clips": [
            {"id": 1, "clip_id": "video/clip", "match_context_id": 1, "split": "train"}
        ],
        "ingest_runs": [
            {"id": 1, "summary_json": {}, "projects_json_sha256": _SCORE_SHA}
        ],
        "match_contexts": [{"id": 1, "first_server": "B"}],
        "ball_events": [],
        "team_pair_assignments": [],
        "player_identity_maps": [],
        "points": [
            {
                "id": 30,
                "clip_id": 1,
                "match_point_key": "p1",
                "score_status": "confirmed",
                "score_source": "projects_json",
                "winner_team": "B",
                "server_team": "B",
                "score_before_json": {
                    "games": [1, 3],
                    "sets": [0, 1],
                    "points": [2, 0],
                },
                "score_after_json": {"games": [1, 3], "sets": [0, 1], "points": [2, 1]},
            }
        ],
        "point_outcome_gt_releases": [
            {"id": 1, "gt_sha256": _GT_SHA, "projects_json_sha256": _SCORE_SHA}
        ],
        "point_outcome_gt_labels": [
            {
                "id": 3,
                "clip_id": 1,
                "point_id": 30,
                "match_point_key": "p1",
                "release_id": 1,
                "evidence_json": {},
                "terminal_frame": 39,
                "terminal_event_id": None,
                "terminal_cause": "net_error",
                "label_source_kind": "human_reviewed",
                "confidence": "high",
                "winner_team": "B",
                "winner_consistency": "consistent",
                "undetermined_reason": None,
            }
        ],
        "point_outcome_gt_serve_attempts": [],
    }


@pytest.mark.parametrize("first_server", ["A", "B"])
def test_sequence_scoring_team_uses_split_local_project_anchors_as_shared_evidence(
    point_oracle: dict[str, list[Record]], first_server: str
) -> None:
    clips, points, events, attempts = [], [], [], []
    pairs: list[Record] = []
    for clip_id, split in enumerate(("train", "val", "test"), start=1):
        point_id = 29 + clip_id
        clips.append(
            {
                **_clip(),
                "id": clip_id,
                "clip_id": "video/clip" if clip_id == 1 else f"video/clip_{clip_id}",
                "match_context_id": 1,
                "split": split,
            }
        )
        points.append(
            {
                **point_oracle["points"][0],
                "id": point_id,
                "clip_id": clip_id,
                "match_point_key": f"p{clip_id}",
                "server_team": first_server
                if split == "train"
                else ("A" if first_server == "B" else "B"),
            }
        )
        events.append(
            {
                "id": 100 + clip_id,
                "clip_id": clip_id,
                "point_id": point_id,
                "frame": 7,
                "frame_uncertainty": 1,
                "court_side": -1,
                "event_source": "annotation",
                "adopted": True,
                "in_point": True,
                "status": "certain",
                "source_event_id": "e1",
                "subtype": "serve_overhead",
            }
        )
        attempts.append(
            {
                "id": clip_id,
                "clip_id": clip_id,
                "point_id": point_id,
                "ball_event_id": 100 + clip_id,
                "evidence_json": {"point_context_reason": None},
            }
        )
        pairs.extend(
            {
                "id": clip_id * 2 + (side > 0),
                "clip_id": clip_id,
                "court_side": side,
                "pair_key": pair,
                "start_frame": 0,
                "end_frame": 30,
                "scoring_team": None,
                "evidence_json": {
                    "source": "annotation",
                    "scoring_team_missing_reason": "conflicting_scoring_anchors",
                },
            }
            for side, pair in ((-1, "first-pair"), (1, "other-pair"))
        )
    truth = {
        **point_oracle,
        "clips": clips,
        "points": points,
        "ball_events": events,
        "serve_attempts": attempts,
        "team_pair_assignments": pairs,
        "match_contexts": [{"id": 1, "first_server": first_server}],
    }
    measured = _row(8, prediction="A", kind=FactKind.SCORING_TEAM, end_frame=20)
    candidate = Candidate(
        "A",
        FactSource(
            "match_sequence_points",
            1,
            SourceKind.MATCH_SEQUENCE,
            "facts/server_team/confirmed",
        ),
    )
    record = replace(
        measured,
        prediction=candidate,
        candidates=(candidate,),
        metadata={"court_side": -1},
    )
    prior = None
    for scored in (frozenset(("train",)), frozenset(("train", "val", "test"))):
        scoped = for_scored_splits(truth, scored)
        target = {
            **scoped,
            "match_sequence_runs": [
                {"match_context_id": 1, "settings": {"opening": "first_server_a"}}
            ],
        }
        ref = References(target, scoped, {}, "", _POLICY).for_record(record)
        assert ref.status == ReferenceStatus.SAME_SOURCE
        [witness] = ref.witnesses
        assert witness.value == "A"
        assert witness.evidence["ledger_first_server"] == first_server
        assert [
            anchor["reference_event_id"]
            for anchor in witness.evidence["scoring_anchors"]
        ] == [101]
        if prior is not None:
            assert ref == prior
        prior = ref
        report, _ = summarize(
            FactLedger(Scope(1, 1, 1), (record,)), {record.id: ref}, {"train": 1}
        )
        [group] = report["held_prediction_groups"]
        assert group["held_prediction_evaluated"] == 0
        assert group["reference_same_source"] == 1


def test_score_provenance_and_pending_review_are_not_scored(
    point_oracle: dict[str, list[Record]],
) -> None:
    projection = Projection(point_oracle)
    project_gt_labels(projection, {})
    copied = next(
        row for row in projection.records.values() if row.kind == FactKind.POINT_WINNER
    )
    assert copied.source.kind == SourceKind.OUTCOME_GT
    direct = replace(
        copied, source=FactSource("points", 30, SourceKind.PROJECTS_JSON, "winner_team")
    )
    inferred = replace(
        _row(2, prediction="A", kind=FactKind.POINT_WINNER), subject=copied.subject
    )
    inputs = References(point_oracle, point_oracle, {}, "c" * 64, _POLICY)
    assert inputs.for_record(copied).status == ReferenceStatus.SAME_SOURCE
    assert inputs.for_record(direct).status == ReferenceStatus.SAME_SOURCE
    assert inputs.for_record(inferred).status == ReferenceStatus.INDEPENDENT
    assert inputs.for_record(inferred).witnesses[0].value == "B"
    assert judge(inferred, inputs.for_record(inferred)).correct is False

    unpinned = replace(copied, source=replace(copied.source, row_id=99))
    ref = inputs.for_record(unpinned)
    assert ref.status == ReferenceStatus.UNRESOLVED
    assert ref.reason == "reference_provenance_unverified"

    point_oracle["point_outcome_gt_labels"][0]["evidence_json"][
        "human_review_conflict"
    ] = "winner_disputed"
    result = inputs.for_record(inferred)
    assert result.status == ReferenceStatus.UNRESOLVED
    assert result.reason == "human_review_conflict"


@pytest.mark.parametrize("binding_hold", [None, "sequence_point_unresolved"])
def test_nullable_outcome_gt_winner_has_no_candidate(
    point_oracle: dict[str, list[Record]], binding_hold: str | None
) -> None:
    [label] = point_oracle["point_outcome_gt_labels"]
    label["winner_team"] = None
    label["winner_consistency"] = "conflict" if binding_hold is None else "consistent"
    if binding_hold is not None:
        label["evidence_json"][SEQUENCE_BINDING] = {"hold_reason": binding_hold}

    projection = Projection(point_oracle)
    project_gt_labels(projection, {})
    [winner] = [
        record for record in projection.records.values()
        if record.kind == FactKind.POINT_WINNER and record.source.kind == SourceKind.OUTCOME_GT
    ]
    assert winner.decision == Decision.HELD
    assert winner.hold_reason == (binding_hold or "confirmed_winner_unavailable")
    assert winner.prediction_missing_reason == MissingPrediction.NO_CANDIDATE
    assert winner.candidates == ()


def _annotated_event(row_id: int, source_id: str, frame: int, kind: str) -> Record:
    return {
        "id": row_id,
        "clip_id": 1,
        "point_id": 30,
        "source_event_id": source_id,
        "frame": frame,
        "kind": kind,
        "status": "certain",
        "event_source": "annotation",
        "adopted": True,
        "in_point": True,
    }


@pytest.mark.parametrize(
    ("annotated_side", "correct"), [(0, None), (None, None), (-1, False), (1, True)]
)
def test_court_side_reference_requires_a_known_side(
    point_oracle: dict[str, list[Record]],
    annotated_side: int | None,
    correct: bool | None,
) -> None:
    annotation = _annotated_event(20, "e1", 8, "shot")
    point_oracle["ball_events"] = [{**annotation, "court_side": annotated_side}]
    target = {
        **point_oracle,
        "ball_events": [
            {
                **annotation,
                "id": 10,
                "event_source": "rule",
                "adopted": None,
                "court_side": 1,
            }
        ],
    }
    fact = _row(1, kind=FactKind.CONTACT_COURT_SIDE, value=1)
    fact = replace(
        fact,
        subject=replace(fact.subject, event_id=10),
        source=FactSource("ball_events", 10, SourceKind.RULE, "court_side"),
    )
    refs = References(target, point_oracle, {}, "c" * 64, _POLICY)
    reference = refs.for_record(fact)
    expected = (
        ReferenceStatus.MISSING if correct is None else ReferenceStatus.INDEPENDENT
    )
    assert reference.status == expected
    assert judge(fact, reference).correct is correct


def _gt_serve(**updates: Any) -> Record:
    return {
        "id": 4,
        "label_id": 3,
        "ball_event_id": 20,
        "attempt_index": 1,
        "serve_number": 1,
        "replay_index": 0,
        "result": "in",
        "result_basis": "returned_after_bounce",
        "result_evidence_json": {"ball_event_ids": [21, 22]},
        **updates,
    }


def test_annotated_return_witness_tracks_shared_events_across_ingests(
    point_oracle: dict[str, list[Record]],
) -> None:
    events = [
        _annotated_event(20, "e1", 8, "shot"),
        _annotated_event(21, "e2", 13, "bounce"),
        _annotated_event(22, "e3", 18, "shot"),
    ]
    point_oracle["ball_events"] = events
    point_oracle["point_outcome_gt_serve_attempts"] = [_gt_serve()]
    support = {
        "result_reason": "certain_in_point_return",
        "evidence_ball_event_ids": [10, 11, 12],
    }
    attempt = {"id": 5, "ball_event_id": 10, "evidence_json": support}
    target = {
        **point_oracle,
        "ball_events": [{**event, "id": event["id"] - 10} for event in events],
        "serve_attempts": [attempt],
    }
    fact = _row(1, value="in", kind=FactKind.SERVE_RESULT)
    fact = replace(
        fact,
        subject=replace(fact.subject, event_id=10),
        source=FactSource("serve_attempts", 5, SourceKind.DERIVED_ANNOTATION_SCORE, "result"),
    )
    refs = References(target, point_oracle, {}, "c" * 64, _POLICY)
    assert refs.for_record(fact).status == ReferenceStatus.SAME_SOURCE
    assert judge(fact, refs.for_record(fact)).correct is None

    # A distinct visual observation can provide an independent result.
    point_oracle["point_outcome_gt_serve_attempts"][0]["result_basis"] = (
        "selected_visual_observation"
    )
    assert refs.for_record(fact).status == ReferenceStatus.INDEPENDENT

    point_oracle["point_outcome_gt_serve_attempts"][0]["result_basis"] = (
        "returned_after_bounce"
    )
    support["evidence_ball_event_ids"] = [10, 11]
    ref = refs.for_record(fact)
    assert ref.status == ReferenceStatus.UNRESOLVED
    assert ref.reason == "reference_provenance_unverified"


@pytest.mark.parametrize(
    ("cause", "undetermined"), [("unknown", None), ("net_error", "not_visible")]
)
def test_unknown_gt_terminal_row_is_unresolved_instead_of_missing(
    point_oracle: dict[str, list[Record]],
    cause: str,
    undetermined: str | None,
) -> None:
    point_oracle["point_outcome_gt_labels"][0].update(
        terminal_cause=cause,
        undetermined_reason=undetermined,
    )
    row = _row(1, value="net_error", kind=FactKind.TERMINAL_CAUSE)
    row = replace(row, subject=replace(row.subject, point_id=30))
    refs = References(point_oracle, point_oracle, {}, "c" * 64, _POLICY)
    ref = refs.for_record(row)
    assert ref.status == ReferenceStatus.UNRESOLVED
    assert ref.reason == "gt_terminal_cause_unresolved"
    assert ref.witnesses[0].value == cause


@pytest.mark.parametrize("result", ["unknown", "in"])
def test_unknown_gt_serve_row_is_unresolved_instead_of_missing(
    point_oracle: dict[str, list[Record]],
    result: str,
) -> None:
    point_oracle["ball_events"] = [
        _annotated_event(20, "e1", 8, "shot"),
        _annotated_event(21, "e2", 18, "shot"),
    ]
    point_oracle["point_outcome_gt_serve_attempts"] = [
        _gt_serve(
            result=result,
            result_basis="unknown",
            serve_number=None,
            result_evidence_json={"reason": "terminal_gt_visual_serve_result_unknown"},
        )
    ]
    refs = References(point_oracle, point_oracle, {}, "c" * 64, _POLICY)
    for kind in (FactKind.SERVE_RESULT, FactKind.SERVE_NUMBER):
        row = _row(1, kind=kind)
        matched = replace(row, subject=replace(row.subject, event_id=20))
        missing = replace(row, subject=replace(row.subject, event_id=21))
        with_row = refs.for_record(matched)
        assert with_row.status == ReferenceStatus.UNRESOLVED
        assert with_row.witnesses[0].evidence["row_id"] == 4
        assert refs.for_record(missing).status == ReferenceStatus.MISSING


@pytest.fixture
def sequence_target(point_oracle: dict[str, list[Record]]) -> dict[str, list[Record]]:
    point_oracle["ball_events"] = [_annotated_event(20, "e1", 8, "shot")]
    point_oracle["point_outcome_gt_serve_attempts"] = [_gt_serve()]
    return {
        **point_oracle,
        "ingest_runs": [
            {"id": 1, "summary_json": {"input_mode": "annotated_sequence"}}
        ],
        "match_sequence_runs": [
            {
                "match_context_id": 1,
                "settings": {
                    "opening": "first_server_a",
                    "opening_evidence": {"end": 1, "source_event_id": "e1"},
                },
            }
        ],
        "match_sequence_points": [
            {"id": 1, "point_id": 30, "clip_id": 1, "anchor_event_id": 20}
        ],
    }


def test_terminal_gt_cannot_cross_points_in_one_clip(
    point_oracle: dict[str, list[Record]],
    sequence_target: dict[str, list[Record]],
) -> None:
    first = _row(1, value="net_error", kind=FactKind.TERMINAL_CAUSE)
    first = replace(first, subject=replace(first.subject, point_id=30))
    other = _row(2, value="out_long", kind=FactKind.TERMINAL_CAUSE)
    other = replace(other, subject=replace(other.subject, point_id=31))
    valid = References(sequence_target, point_oracle, {}, "c" * 64, _POLICY)
    assert judge(first, valid.for_record(first)).correct is True
    assert valid.for_record(other).reason == "reference_point_mismatch"
    sequence_target["ball_events"] = [
        *sequence_target["ball_events"],
        _annotated_event(21, "e2", 18, "shot"),
    ]
    sequence_target["match_sequence_points"].append(
        {"id": 2, "point_id": 31, "clip_id": 1, "anchor_event_id": 21}
    )
    ambiguous = References(sequence_target, point_oracle, {}, "c" * 64, _POLICY)
    for row in (first, other):
        ref = ambiguous.for_record(row)
        assert ref.status == ReferenceStatus.UNRESOLVED
        assert ref.reason == "sequence_point_ambiguous"
        assert judge(row, ref).correct is None


def test_separate_gt_score_uses_the_sequence_team_order(
    point_oracle: dict[str, list[Record]],
    sequence_target: dict[str, list[Record]],
) -> None:
    rows = [
        _row(1, value="A", kind=FactKind.POINT_WINNER),
        _row(2, prediction="A", kind=FactKind.POINT_SERVER_TEAM),
        _row(
            3,
            value={"games": [3, 1], "points": [0, 2], "sets": [1, 0]},
            kind=FactKind.SCORE_BEFORE,
        ),
        _row(
            4,
            value={"games": [3, 1], "points": [1, 2], "sets": [1, 0]},
            kind=FactKind.SCORE_AFTER,
        ),
    ]
    rows = [replace(row, subject=replace(row.subject, point_id=30)) for row in rows]
    inputs = References(sequence_target, point_oracle, {}, "c" * 64, _POLICY)
    for row in rows:
        ref = inputs.for_record(row)
        assert ref.witnesses[0].evidence["ledger_first_server"] == "B"
        assert judge(row, ref).correct is True

    [label] = point_oracle["point_outcome_gt_labels"]
    label["evidence_json"][SEQUENCE_BINDING] = {
        "score": {
            "winner_team": "A",
            "server_team": "A",
            "score_before": rows[2].value,
            "score_after": rows[3].value,
        }
    }
    bound = point_references(sequence_target, point_oracle, {1: label})[1]
    assert bound.first_server is None  # The stored binding already uses sequence order.
    inputs = References(sequence_target, point_oracle, {}, "c" * 64, _POLICY)
    assert all(judge(row, inputs.for_record(row)).correct is True for row in rows)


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
