"""Join stored serve attempts with sequence alternatives and landing evidence."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace

from src.tennis_scene.analytics.export import Record
from src.tennis_scene.analytics.facts.context import Projection
from src.tennis_scene.analytics.facts.contracts import (
    Candidate,
    Decision,
    FactKind,
    FactRecord,
    FactSource,
    FactSubject,
    SourceKind,
)
from src.tennis_scene.analytics.facts.observations import LINE_RESULTS
from src.tennis_scene.analytics.facts.outcomes import SEQUENCE_POINTS, candidate_values
from src.tennis_scene.analytics.facts.sequence_path import (
    SelectedPoint,
    select_candidate,
)
from src.tennis_scene.analytics.metrics import MatchPointId
from src.tennis_scene.analytics.statistics_serves import serve_number_evidence

SERVE_ATTEMPTS = "serve_attempts"
GT_ATTEMPTS = "point_outcome_gt_serve_attempts"
SERVE_RESULTS = frozenset(("in", "fault", "let"))
PRIOR_CONFLICT = "conflicting_prior_serve_evidence"
CONTINUATION_REASONS = frozenset(
    (
        "multiple_candidates",
        "point_or_value_unobserved",
        "initial_or_transition_unconfirmed",
        "serve_number_unknown",
        "serve_attempt_number_unknown",
        "service_lead_in_unobserved",
    )
)
PreviousAttempt = tuple[FactRecord, FactRecord] | None


def serve_result_for_landing(value: str) -> str | None:
    if value in LINE_RESULTS:
        return "in" if value == "in" else "fault"
    return None


@dataclass(frozen=True, slots=True)
class _Attempt:
    subject: FactSubject
    source: FactSource
    index: int
    row: Record | None
    sequence: Record | None = None
    sequence_source: FactSource | None = None

    @property
    def evidence(self) -> Record:
        return self.row["evidence_json"] if self.row is not None else {}

    @property
    def canonical_index(self) -> int | None:
        index = self.evidence.get("canonical_attempt_index")
        return index if type(index) is int else None

    def support(self, field: str) -> Record:
        return self.sequence.get("facts", {}).get(field, {}) if self.sequence else {}


def _overlap_candidates(
    evidence: Record,
    source: FactSource,
    column: str,
) -> tuple[Candidate, ...]:
    candidates = []
    seen = set()
    for index, observation in enumerate(evidence.get("overlapping_observations", ())):
        value = observation[column]
        if value is None or value == "unknown" or value in seen:
            continue
        seen.add(value)
        candidates.append(
            Candidate(
                value,
                replace(
                    source,
                    kind=SourceKind(observation["source_kind"]),
                    field=f"evidence_json/overlapping_observations/{index}/{column}",
                ),
            )
        )
    return tuple(candidates)


def _unanimous_candidate(candidates: tuple[Candidate, ...]) -> Candidate | None:
    if candidates and all(
        candidate.value == candidates[0].value for candidate in candidates
    ):
        return candidates[0]
    return None


def _landing_candidates(landings: list[FactRecord]) -> tuple[Candidate, ...]:
    candidates = []
    for landing in landings:
        if (landing.metadata or {}).get("landing_region") != "service_box":
            continue
        candidate = landing.prediction
        if landing.decision == Decision.CONFIRMED:
            candidate = Candidate(
                landing.value,
                landing.source,
                margin=(landing.metadata or {}).get("line_margin_m"),
            )
        if candidate is not None and (result := serve_result_for_landing(candidate.value)):
            candidates.append(replace(candidate, value=result))
    return tuple(candidates)


def _project_attempt(
    projection: Projection,
    attempt: _Attempt,
    contacts: dict[int, FactRecord],
    landings: dict[int, list[FactRecord]],
    correspondence: FactRecord | None,
    path: SelectedPoint | None,
    prior: PreviousAttempt,
    prior_conflicts: tuple[FactRecord, ...] = (),
    second_attempt_ids: tuple[int, ...] = (),
) -> tuple[FactRecord, FactRecord]:
    row, sequence = attempt.row, attempt.sequence
    subject = attempt.subject
    evidence = attempt.evidence
    holds = tuple(sequence.get("hold_reasons", ())) if sequence is not None else ()
    contact = contacts.get(subject.event_id) if subject.event_id is not None else None
    dependencies = tuple(
        record for record in (contact, correspondence) if record is not None
    )
    blockers = (correspondence,) if correspondence is not None else ()
    excluded = (
        contact.exclusion_reason if contact is not None and row is not None else None
    )
    metadata = {
        "attempt_index": attempt.index,
        "replay_index": row["replay_index"] if row is not None else None,
        "sequence_hold_reasons": holds,
        "evidence_ball_event_ids": evidence.get("evidence_ball_event_ids"),
    }
    records = []
    for kind, field, column in (
        (FactKind.SERVE_NUMBER, "number", "serve_number"),
        (FactKind.SERVE_RESULT, "result", "result"),
    ):
        support = attempt.support(field)
        source = replace(
            attempt.source,
            field=column if row is not None else f"{attempt.source.field}{field}",
        )
        seq_source = attempt.sequence_source
        candidates = candidate_values(
            support.get("candidates", ()),
            replace(seq_source, field=f"{seq_source.field}{field}/candidates")
            if seq_source
            else source,
        )
        candidates += tuple(
            candidate
            for candidate in _overlap_candidates(evidence, source, column)
            if all(existing.value != candidate.value for existing in candidates)
        )
        value = row[column] if row is not None else support.get("confirmed")
        if value == "unknown":
            value = None
        reason = (
            evidence.get("point_context_reason")
            or evidence.get(f"{field}_reason")
            or support.get("hold_reason")
            or f"{column}_unresolved"
        )
        if value is not None and evidence.get("point_context_reason"):
            if all(candidate.value != value for candidate in candidates):
                candidates = (Candidate(value, source), *candidates)
            value = None
        deps, blocked = dependencies, blockers
        if kind == FactKind.SERVE_NUMBER:
            if reason == PRIOR_CONFLICT:
                blocked = (*blocked, *prior_conflicts)
            elif prior:
                deps = (*deps, *prior)
                if reason in CONTINUATION_REASONS:
                    blocked = (*blocked, *prior)
                    if prior[1].decision == Decision.HELD:
                        reason = "prior_serve_result_unresolved"
                    elif prior[0].decision == Decision.HELD:
                        reason = "prior_serve_number_unresolved"
        if kind == FactKind.SERVE_RESULT and value is None and not candidates:
            if holds and len(holds) == 1 and not evidence.get("result_reason"):
                reason = holds[0]
            if (
                contact is not None
                and (contact.metadata or {}).get("status") == "certain"
            ):
                assert subject.event_id is not None
                land = landings.get(subject.event_id, [])
                candidates = _landing_candidates(land)
                if row is not None and row["serve_number"] == 1 and second_attempt_ids:
                    surviving = tuple(candidate for candidate in candidates if candidate.value != "in")
                    if candidates and not surviving:
                        reason = "geometry_first_serve_conflicts_with_confirmed_second"
                    candidates = surviving
                if candidates:
                    deps = (*deps, *land)
        first = _unanimous_candidate(candidates)
        path_evidence: Record = {}
        if first is None and value is None and seq_source and subject.source_event_id:
            first, candidates, path_evidence = select_candidate(path, candidates, column, event=subject.source_event_id)
        records.append(
            projection.add(
                kind,
                subject,
                source,
                value=value,
                prediction=first,
                candidates=candidates,
                reason=reason,
                excluded=excluded,
                dependencies=deps,
                blocked_by=blocked,
                metadata={**metadata, **path_evidence},
            )
        )
    return records[0], records[1]


def _conflicting_attempt_facts(
    projection: Projection,
    attempt: _Attempt,
    number: FactRecord,
    result: FactRecord,
    contacts: dict[int, FactRecord],
) -> tuple[FactRecord, ...]:
    conflicts = attempt.evidence.get("overlapping_conflicts", ())
    if not conflicts or attempt.source.kind == SourceKind.MANUAL_CONFIRMED:
        return ()
    blockers = tuple(
        fact
        for field, fact in (("serve_number", number), ("result", result))
        if (field in conflicts or "source_time" in conflicts)
        and fact.decision == Decision.HELD
    )
    if "replay_index" not in conflicts or number.decision == Decision.NOT_APPLICABLE:
        return blockers
    # The stored replay dispute can invalidate numbering even when the
    # attempt's own number and result agree across views.
    source = replace(attempt.source, field="replay_index")
    candidates = _overlap_candidates(attempt.evidence, source, "replay_index")
    event_id = attempt.subject.event_id
    replay = projection.add(
        FactKind.SERVE_REPLAY_INDEX,
        attempt.subject,
        source,
        prediction=_unanimous_candidate(candidates),
        candidates=candidates,
        reason="overlapping_serve_evidence_conflict",
        dependencies=(contacts[event_id],) if event_id is not None else (),
    )
    return (*blockers, replay)


def _attempt_group(
    projection: Projection, attempt: _Attempt, point_id: int
) -> MatchPointId | int:
    # S3 assigns canonical indexes before distributing rows to the clip that
    # supplied each observation. Sequence and unlinked rows retain local order.
    key = projection.points[point_id]["match_point_key"]
    if attempt.canonical_index is not None and key is not None:
        return MatchPointId(attempt.subject.match_context_id, key)
    return point_id


def project_serves(
    projection: Projection,
    sequence: dict[int, tuple[FactRecord, SelectedPoint | None]],
    contacts: dict[int, FactRecord],
    landings: dict[int, list[FactRecord]],
) -> None:
    raw = projection.tables.get(SERVE_ATTEMPTS, ())
    bound = {
        (row["point_id"], row["ball_event_id"]): row
        for row in raw
        if row["source_kind"] == SourceKind.MATCH_SEQUENCE
    }
    consumed = set()
    by_point: dict[MatchPointId | int, list[_Attempt]] = defaultdict(list)
    seq_for_point = {}
    for row in projection.tables.get(SEQUENCE_POINTS, ()):
        correspondence, path = sequence[row["id"]]
        point_id = row["point_id"]
        if point_id is not None:
            seq_for_point[point_id] = (correspondence, path)
        prior: PreviousAttempt = None
        ordered = sorted(
            row["attempts"].items(), key=lambda item: (item[1]["frame"], item[0])
        )
        for index, (event_key, detail) in enumerate(ordered):
            event_id = projection.event_ids.get((row["clip_id"], event_key))
            merged = bound.get((point_id, event_id))
            source = FactSource(
                SEQUENCE_POINTS,
                row["id"],
                SourceKind.MATCH_SEQUENCE,
                f"attempts/{event_key}/facts/",
            )
            if merged is None:
                subject = projection.subject(
                    row["clip_id"],
                    frame=detail["frame"],
                    point_id=point_id,
                    event_id=event_id,
                    identity_key=None
                    if event_id is not None
                    else f"sequence-serve/{row['id']}/{event_key}",
                )
                attempt = _Attempt(subject, source, index, None, detail, source)
                if point_id is None:
                    prior = _project_attempt(
                        projection,
                        attempt,
                        contacts,
                        landings,
                        correspondence,
                        path,
                        prior,
                    )
                else:
                    by_point[point_id].append(attempt)
            else:
                consumed.add(merged["id"])
                by_point[point_id].append(_from_row(projection, merged, detail, source))
    for row in raw:
        if row["id"] not in consumed:
            attempt = _from_row(projection, row)
            by_point[_attempt_group(projection, attempt, row["point_id"])].append(
                attempt
            )
    for key, attempts in by_point.items():
        if isinstance(key, MatchPointId):
            attempts.sort(
                key=lambda item: (item.canonical_index or 0, item.source.row_id)
            )
        else:
            attempts.sort(
                key=lambda item: (
                    item.subject.frame is None,
                    item.subject.frame or 0,
                    item.index,
                    item.source.row_id,
                )
            )
        previous: dict[int, tuple[FactRecord, FactRecord]] = {}
        conflicts: tuple[FactRecord, ...] = ()
        second_attempt_ids = tuple(
            item.row["id"] for item in attempts if item.row is not None
            and not projection.frozen_policy
            and item.row["serve_number"] == 2 and item.row["result"] != "let"
            and serve_number_evidence(item.row)[1] is None
        )
        for attempt in attempts:
            point_id = attempt.subject.point_id
            assert point_id is not None
            point_correspondence, chosen_path = seq_for_point.get(point_id, (None, None))
            number, result = _project_attempt(
                projection,
                attempt,
                contacts,
                landings,
                point_correspondence,
                chosen_path,
                previous.get(point_id),
                conflicts,
                second_attempt_ids,
            )
            previous[point_id] = (number, result)
            conflicts += _conflicting_attempt_facts(
                projection,
                attempt,
                number,
                result,
                contacts,
            )


def _from_row(
    projection: Projection,
    row: Record,
    sequence: Record | None = None,
    sequence_source: FactSource | None = None,
) -> _Attempt:
    event_id = row["ball_event_id"]
    frame = projection.events[event_id]["frame"] if event_id is not None else None
    subject = projection.subject(
        row["clip_id"],
        frame=frame,
        point_id=row["point_id"],
        event_id=event_id,
        attempt_id=row["id"],
        identity_key=f"serve/{row['id']}" if event_id is None else None,
    )
    source = FactSource(
        SERVE_ATTEMPTS, row["id"], SourceKind(row["source_kind"]), "serve_number"
    )
    return _Attempt(
        subject, source, row["attempt_index"], row, sequence, sequence_source
    )


def project_gt_serves(
    projection: Projection,
    labels: dict[int, FactSubject],
    contacts: dict[int, FactRecord],
) -> None:
    for row in projection.tables.get(GT_ATTEMPTS, ()):
        label = labels[row["label_id"]]
        event_id = row["ball_event_id"]
        contact = contacts.get(event_id) if event_id is not None else None
        subject = (
            replace(
                contact.subject,
                point_id=label.point_id,
                match_point_key=label.match_point_key,
            )
            if contact is not None
            else replace(
                label,
                frame=None,
                event_id=None,
                source_event_id=None,
                identity_key=f"gt-serve/{row['id']}",
            )
        )
        metadata = {
            name: row[name]
            for name in ("label_id", "attempt_index", "result_basis", "replay_index")
        }
        for kind, field in (
            (FactKind.SERVE_NUMBER, "serve_number"),
            (FactKind.SERVE_RESULT, "result"),
        ):
            source = FactSource(GT_ATTEMPTS, row["id"], SourceKind.OUTCOME_GT, field)
            reason = None
            value = row[field]
            if kind == FactKind.SERVE_RESULT and (
                value not in SERVE_RESULTS or row["result_basis"] == "unknown"
            ):
                reason = (
                    row["result_evidence_json"].get("reason")
                    or "gt_serve_result_unobserved"
                )
                if value not in SERVE_RESULTS:
                    value = None
            candidate = (
                Candidate(value, source)
                if reason is not None and value is not None
                else None
            )
            projection.add(
                kind,
                subject,
                source,
                value=value if reason is None else None,
                prediction=candidate,
                candidates=(candidate,) if candidate else (),
                reason=reason or "gt_serve_number_unresolved",
                excluded=contact.exclusion_reason if contact is not None else None,
                dependencies=(contact,) if contact is not None else (),
                metadata=metadata,
            )
