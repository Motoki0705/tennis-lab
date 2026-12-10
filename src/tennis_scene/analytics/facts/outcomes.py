"""Project stored point, sequence and reference outcomes."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import replace
from math import isclose
from typing import Any

from src.tennis_scene.analytics.export import Record
from src.tennis_scene.analytics.facts.auto_path import (
    SelectedAutoPoint,
    auto_transition_value,
)
from src.tennis_scene.analytics.facts.context import Projection
from src.tennis_scene.analytics.facts.contracts import (
    Candidate,
    FactKind,
    FactRecord,
    FactSource,
    FactSubject,
    SourceKind,
)
from src.tennis_scene.analytics.facts.score_points import SEQUENCE_POINTS
from src.tennis_scene.analytics.facts.sequence_path import (
    SelectedPoint,
    select_candidate,
)
from src.tennis_scene.analytics.metrics import counted_terminal_cause
from src.tennis_scene.analytics.point_outcome.auto_score import SCORE_EVIDENCE
from src.tennis_scene.analytics.point_outcome.score_candidates import (
    SCORE_TIE_ABS_TOLERANCE,
)
from src.tennis_scene.analytics.sequence_outcomes import SEQUENCE_BINDING

GT_LABELS = "point_outcome_gt_labels"
POINT_FIELDS = (
    (FactKind.POINT_SERVER_TEAM, "server_team", "server_team"),
    (FactKind.POINT_WINNER, "winner_team", "winner_team"),
    (FactKind.TERMINAL_CAUSE, "terminal_cause", "terminal_cause"),
    (FactKind.SCORE_BEFORE, "score_before_json", "score_before"),
    (FactKind.SCORE_AFTER, "score_after_json", "score_after"),
)
PATH_FIELDS = frozenset(
    (
        "server_team",
        "winner_team",
        "score_before",
        "score_after",
        "server_pair",
        "server_player",
    )
)


def candidate_values(
    values: Iterable[Any], source: FactSource
) -> tuple[Candidate, ...]:
    result: list[Candidate] = []
    for value in values:
        if value is not None and all(item.value != value for item in result):
            result.append(Candidate(value, source))
    return tuple(result)


def _auto_values(evidence: Record, field: str) -> Iterable[Any]:
    return (auto_transition_value(edge, field) for edge in evidence.get("transitions", ()))


def _terminal_hypotheses(
    point: Record, decision: Record
) -> tuple[Candidate | None, tuple[Candidate, ...]]:
    by_cause: dict[str, Candidate] = {}
    hypotheses = decision["hypotheses"]
    if not hypotheses:
        return None, ()
    top = max(row["weight"] for row in hypotheses)
    preferred = {
        row["terminal_cause"] for row in hypotheses
        if isclose(row["weight"], top, rel_tol=0, abs_tol=SCORE_TIE_ABS_TOLERANCE)
    }
    for index, row in enumerate(hypotheses):
        cause, weight = row["terminal_cause"], row["weight"]
        if cause in ("unknown", "other"):
            continue
        previous = by_cause.get(cause)
        if previous is None or (previous.score is not None and weight > previous.score):
            by_cause[cause] = Candidate(
                cause,
                FactSource(
                    "points", point["id"], SourceKind.POINT_RULE,
                    f"evidence_json/point_decision/hypotheses/{index}/terminal_cause",
                ),
                score=weight,
            )
    prediction = by_cause.get(next(iter(preferred))) if len(preferred) == 1 else None
    return prediction, tuple(by_cause.values())


def _terminal_subject(
    projection: Projection,
    subject: FactSubject,
    point: Record | None,
    sequence_facts: Record,
) -> FactSubject:
    evidence = point["evidence_json"] if point is not None else {}
    event_id = evidence.get("terminal_ball_event_id")
    if event_id is None:
        source_id = evidence.get("terminal_source_event_id") or sequence_facts.get(
            "terminal_event_id",
            {},
        ).get("confirmed")
        if source_id is not None:
            event_id = projection.event_ids.get((subject.clip_db_id, source_id))
    event = projection.events[event_id] if event_id is not None else None
    if event is not None:
        frame = event["frame"]
    elif point is not None:
        frame = point["end_frame"]
    else:
        frame = sequence_facts.get("point_end", {}).get("confirmed")
    return replace(
        subject,
        frame=frame,
        end_frame=None,
        event_id=event_id,
        source_event_id=event["source_event_id"] if event is not None else None,
    )


def _raw_point(
    projection: Projection,
    subject: FactSubject,
    point: Record | None,
    sequence: Record | None,
    pairs: dict[int, tuple[FactRecord, FactRecord]],
    correspondence: Sequence[FactRecord],
    path: SelectedPoint | SelectedAutoPoint | None,
) -> None:
    evidence = point["evidence_json"] if point is not None else {}
    auto_score = evidence.get(SCORE_EVIDENCE, {})
    sequence_facts = sequence["facts"] if sequence is not None else {}
    for kind, column, field in POINT_FIELDS:
        support = sequence_facts.get(field, {})
        # A sequence projection stores unmapped points that have no common point row.
        if point is None:
            if field not in sequence_facts:
                continue
            assert sequence is not None
            source = FactSource(
                SEQUENCE_POINTS,
                sequence["id"],
                SourceKind.MATCH_SEQUENCE,
                f"facts/{field}",
            )
            value = support["confirmed"]
        else:
            producer = (
                point["terminal_cause_source"]
                if kind == FactKind.TERMINAL_CAUSE
                else "point_rule"
                if point["outcome_prediction_id"] is not None
                and field in ("server_team", "winner_team")
                else point["score_source"]
            )
            if producer is None and field.startswith("score_") and auto_score:
                producer = "auto_score"
            source = FactSource(
                "points", point["id"], SourceKind(producer or "unknown"), column
            )
            value = point[column]
        dependencies = list(correspondence)
        blockers = list(correspondence)
        role = field.removesuffix("_team")
        role_reason = None
        if field in ("server_team", "winner_team"):
            role_reason = evidence.get(f"{role}_team_missing_reason")
            pair_id = evidence.get(f"{role}_pair_assignment_id")
            pair = pairs.get(pair_id) if pair_id is not None else None
            if pair is not None:
                dependencies.append(pair[1])
                if role_reason == "scoring_team_unresolved":
                    blockers.append(pair[1])
            elif (
                role_reason == "court_pair_unresolved"
                and (frame := evidence.get(f"{role}_frame")) is not None
            ):
                blockers.extend(
                    court
                    for court, _ in pairs.values()
                    if court.subject.clip_db_id == subject.clip_db_id
                    and court.subject.frame is not None
                    and court.subject.end_frame is not None
                    and court.subject.frame <= frame < court.subject.end_frame
                )
        cause_reason = None
        if kind == FactKind.TERMINAL_CAUSE:
            cause_reason = evidence.get("point_outcome_hold_reason")
            if (
                value == "unknown"
                and point is not None
                and point["outcome_prediction_id"] is not None
            ):
                cause_reason = (
                    cause_reason
                    or evidence.get("cause_hold_reason")
                    or evidence.get("hold_reason")
                )
        no_point = point is not None and point["score_status"] == "not_point"
        reason = role_reason or cause_reason or support.get("hold_reason")
        if point is not None and point["score_status"] == "multiple_points":
            reason = reason or "point_correspondence_unresolved"
        candidates: tuple[Candidate, ...] = ()
        automatic_cause: tuple[Candidate | None, tuple[Candidate, ...]] | None = None
        if sequence is not None:
            candidate_source = FactSource(
                SEQUENCE_POINTS,
                sequence["id"],
                SourceKind.MATCH_SEQUENCE,
                f"facts/{field}/candidates",
            )
            candidates = candidate_values(
                support.get("candidates", ()), candidate_source
            )
        elif (
            not projection.frozen_policy
            and kind == FactKind.TERMINAL_CAUSE
            and point is not None
            and (decision := evidence.get("point_decision")) is not None
        ):
            automatic_cause = _terminal_hypotheses(point, decision)
            candidates = automatic_cause[1]
        elif auto_score and field != "terminal_cause":
            candidates = candidate_values(
                _auto_values(auto_score, field),
                FactSource(
                    "points",
                    source.row_id,
                    SourceKind.AUTO_SCORE,
                    f"evidence_json/{SCORE_EVIDENCE}/transitions",
                ),
            )
            if value is None and field.startswith("score_"):
                reason = reason or auto_score.get("hold_reason")
        counted_other = (
            not projection.frozen_policy
            and kind == FactKind.TERMINAL_CAUSE and value == "other" and point is not None
            and counted_terminal_cause(point["terminal_cause"], point["terminal_cause_source"]) is not None
            and (
                point["score_status"] == "confirmed"
                or point["outcome_prediction_id"] is not None
                or sequence is not None
            )
        )
        if value == "unknown" or (value == "other" and not counted_other):
            reason = reason or f"{field}_{value}"
            if value == "other" and not candidates:
                candidates = (Candidate(value, source),)
            value = None
        if reason and value is not None:
            if all(candidate.value != value for candidate in candidates):
                candidates = (Candidate(value, source), *candidates)
            value = None
        target = (
            _terminal_subject(projection, subject, point, sequence_facts)
            if kind == FactKind.TERMINAL_CAUSE
            else subject
        )
        prediction, candidates, path_evidence = select_candidate(
            path if value is None and field in PATH_FIELDS else None, candidates, field,
        )
        if automatic_cause is not None:
            prediction = automatic_cause[0] if value is None else None
        projection.add(
            kind,
            target,
            source,
            value=value,
            prediction=prediction,
            candidates=candidates,
            reason=reason or f"{field}_unresolved",
            excluded="not_a_point" if no_point else None,
            dependencies=dependencies,
            blocked_by=blockers,
            metadata={
                **path_evidence,
                "sequence_point_id": sequence["id"] if sequence is not None else None,
                "outcome_prediction_id": point["outcome_prediction_id"]
                if point is not None
                else None,
                "score_status": point["score_status"] if point is not None else None,
            },
        )


def _sequence_point(
    projection: Projection,
    row: Record,
    path: SelectedPoint | None,
) -> tuple[FactSubject, FactRecord]:
    anchor = row["anchor_event_id"]
    subject = projection.subject(
        row["clip_id"],
        frame=row["anchor_frame"],
        point_id=row["point_id"],
        identity_key=(
            f"sequence-point/{row['id']}" if row["point_id"] is None else None
        ),
    )
    if anchor is not None:
        # Point keys group copies of the point, including facts localized to an anchor.
        subject = replace(
            subject,
            event_id=anchor,
            source_event_id=projection.events[anchor]["source_event_id"],
        )
    source = FactSource(
        SEQUENCE_POINTS, row["id"], SourceKind.MATCH_SEQUENCE, "evidence/same_point"
    )
    same_point = row["evidence"]["same_point"]
    correspondence = projection.add(
        FactKind.POINT_CORRESPONDENCE,
        subject,
        source,
        value=True if same_point else None,
        reason=row["evidence"].get("hold_reason") or "point_correspondence_unresolved",
    )
    server_pair: FactRecord | None = None
    for kind, field in (
        (FactKind.POINT_SERVER_PAIR, "server_pair"),
        (FactKind.POINT_SERVER_PLAYER, "server_player"),
        (FactKind.POINT_WINNER_PAIR, "winner_pair"),
    ):
        if (fact := row["facts"].get(field)) is None:
            continue
        source = replace(source, field=f"facts/{field}")
        candidates = candidate_values(
            fact["candidates"], replace(source, field=f"facts/{field}/candidates")
        )
        dependencies = (
            (correspondence, server_pair)
            if field == "server_player" and server_pair is not None
            else (correspondence,)
        )
        prediction, candidates, path_evidence = select_candidate(
            path if fact["confirmed"] is None else None, candidates, field,
        )
        record = projection.add(
            kind,
            subject,
            source,
            value=fact["confirmed"],
            prediction=prediction,
            candidates=candidates,
            reason=fact["hold_reason"] or f"{field}_unresolved",
            dependencies=dependencies,
            blocked_by=dependencies,
            metadata={"player_holds": row["evidence"].get("player_holds", []), **path_evidence},
        )
        if kind == FactKind.POINT_SERVER_PAIR:
            server_pair = record
    return subject, correspondence


def project_points(
    projection: Projection,
    pairs: dict[int, tuple[FactRecord, FactRecord]],
    paths: dict[int, SelectedPoint],
    auto_paths: dict[int, SelectedAutoPoint],
) -> dict[int, tuple[FactRecord, SelectedPoint | None]]:
    tables = projection.tables
    bound_ids = set()
    sequence_records = {}
    for row in tables.get(SEQUENCE_POINTS, ()):
        path = paths.get(row["id"])
        subject, correspondence = _sequence_point(projection, row, path)
        sequence_records[row["id"]] = (correspondence, path)
        point_id = row["point_id"]
        point = projection.points.get(point_id)
        if point_id is not None:
            bound_ids.add(point_id)
        _raw_point(
            projection, subject, point, row, pairs, (correspondence,), path
        )
    for point_id, point in projection.points.items():
        if point_id not in bound_ids:
            subject = projection.subject(
                point["clip_id"],
                frame=point["start_frame"],
                end_frame=point["end_frame"],
                point_id=point_id,
            )
            _raw_point(projection, subject, point, None, pairs, (), auto_paths.get(point_id))
    return sequence_records


def project_gt_labels(
    projection: Projection,
    seq: dict[int, tuple[FactRecord, SelectedPoint | None]],
    *,
    statistics_labels: frozenset[int] = frozenset(),
) -> dict[int, FactSubject]:
    releases = {
        row["id"]: row["gt_sha256"]
        for row in projection.tables.get("point_outcome_gt_releases", ())
    }
    subjects = {}
    for row in projection.tables.get(GT_LABELS, ()):
        binding = row["evidence_json"].get(SEQUENCE_BINDING, {})
        reason = binding.get("hold_reason")
        dependency = seq.get(binding.get("projection_id"))
        deps = (dependency[0],) if dependency is not None else ()
        subject = projection.subject(
            row["clip_id"],
            frame=row["terminal_frame"],
            point_id=row["point_id"],
            match_point_key=row["match_point_key"],
        )
        subjects[row["id"]] = subject
        metadata = {
            "confidence": row["confidence"],
            "label_source_kind": row["label_source_kind"],
            "release_id": row["release_id"],
            "release_sha256": releases.get(row["release_id"]),
            "label_match_point_key": row["match_point_key"],
        }
        table, row_id = GT_LABELS, row["id"]
        score = binding.get("score")
        if binding:
            for kind, _, key in POINT_FIELDS:
                if kind == FactKind.TERMINAL_CAUSE:
                    continue
                source = FactSource(
                    table,
                    row_id,
                    SourceKind.PROJECTS_JSON,
                    f"evidence_json/{SEQUENCE_BINDING}/score/{key}",
                )
                value = score.get(key) if score is not None else None
                projection.add(
                    kind,
                    replace(subject, frame=deps[0].subject.frame if deps else None),
                    source,
                    value=value if reason is None else None,
                    reason=reason or "confirmed_score_unavailable",
                    dependencies=deps,
                    blocked_by=deps,
                    metadata=metadata,
                )
        if not binding or score is None:
            source = FactSource(table, row_id, SourceKind.OUTCOME_GT, "winner_team")
            held = row["winner_consistency"] == "conflict" or reason is not None
            winner = row["winner_team"]
            candidate = Candidate(winner, source) if held and winner is not None else None
            projection.add(
                FactKind.POINT_WINNER,
                subject,
                source,
                value=None if held else winner,
                prediction=candidate,
                candidates=(candidate,) if candidate is not None else (),
                reason=reason or (
                    "confirmed_winner_unavailable"
                    if winner is None
                    else "outcome_gt_winner_conflict"
                ),
                dependencies=deps,
                blocked_by=deps,
                metadata=metadata,
            )
        source = FactSource(table, row_id, SourceKind.OUTCOME_GT, "terminal_cause")
        cause = row["terminal_cause"]
        hold = (
            reason
            or binding.get("terminal_hold_reason")
            or (
                "outcome_gt_winner_conflict"
                if row["winner_consistency"] == "conflict"
                else None
            )
            or (
                "gt_terminal_cause_undetermined" if row["undetermined_reason"] else None
            )
            or (
                "terminal_cause_other"
                if cause == "other" and row_id not in statistics_labels
                else "terminal_cause_unknown"
                if cause == "unknown"
                else None
            )
        )
        candidate = (
            Candidate(cause, source)
            if hold is not None and cause != "unknown"
            else None
        )
        terminator = projection.events.get(row["terminal_event_id"])
        target = (
            replace(
                subject,
                event_id=terminator["id"],
                source_event_id=terminator["source_event_id"],
            )
            if terminator is not None
            else subject
        )
        projection.add(
            FactKind.TERMINAL_CAUSE,
            target,
            source,
            value=cause if hold is None else None,
            prediction=candidate,
            candidates=(candidate,) if candidate is not None else (),
            reason=hold,
            dependencies=deps,
            blocked_by=deps,
            metadata={**metadata, "undetermined_reason": row["undetermined_reason"]}
            if row["undetermined_reason"]
            else metadata,
        )
    return subjects
