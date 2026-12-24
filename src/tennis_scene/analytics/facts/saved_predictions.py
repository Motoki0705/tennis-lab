"""Supplement held records from independently stored sequence and landing evidence."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, replace
from math import isfinite

from src.tennis_scene.analytics.export import Record
from src.tennis_scene.analytics.facts.context import Projection
from src.tennis_scene.analytics.facts.contracts import (
    Candidate,
    Decision,
    FactKind,
    FactRecord,
    FactSource,
    MissingPrediction,
    SourceKind,
)
from src.tennis_scene.analytics.facts.outcomes import SEQUENCE_POINTS
from src.tennis_scene.analytics.facts.serves import (
    GT_ATTEMPTS,
    SERVE_RESULTS,
    serve_result_for_landing,
)
from src.tennis_scene.analytics.geometry import (
    FITTED_DEFINITION_VERSIONS,
    analysis_xyz,
    diagonal_service_box,
    landing_line_call,
)
from src.tennis_scene.analytics.profiles import CourtNetProfile
from src.tennis_scene.analytics.sequence_outcomes import (
    FIRST_SERVER_A,
    SEQUENCE_BINDING,
)
from src.utils.tennis_scoring import other_side


def _resolve(
    record: FactRecord,
    candidates: Iterable[Candidate],
    evidence: Record | None = None,
) -> FactRecord:
    distinct: list[Candidate] = []
    for candidate in (*candidates, *record.candidates):
        if all(candidate.value != existing.value for existing in distinct):
            distinct.append(candidate)
    if len(distinct) != 1:
        return replace(
            record,
            candidates=tuple(distinct),
            prediction_missing_reason=(
                MissingPrediction.AMBIGUOUS_SAVED_CANDIDATES
                if distinct
                else MissingPrediction.NO_CANDIDATE
            ),
        )
    return replace(
        record,
        prediction=distinct[0],
        candidates=tuple(distinct),
        prediction_missing_reason=None,
        metadata={**(record.metadata or {}), **(evidence or {})},
    )


def _team_votes(
    projection: Projection,
) -> dict[tuple[int, str], list[Candidate]]:
    rosters: dict[int, set[str]] = defaultdict(set)
    for record in projection.records.values():
        if record.kind == FactKind.COURT_PAIR and record.decision == Decision.CONFIRMED:
            rosters[record.subject.match_context_id].add(record.value)
    runs = {
        row["id"]: row["match_context_id"]
        for row in projection.tables.get("match_sequence_runs", ())
        if row["settings"].get("opening") == FIRST_SERVER_A
    }
    pairs: dict[int, list[tuple[str, Candidate]]] = defaultdict(list)
    transition_table = "match_sequence_transitions"
    # Persisted transitions are the connected minimum-rejection support.
    # Check them as well as the point marginals so a path cannot break a tie.
    for table in (SEQUENCE_POINTS, transition_table):
        for row in sorted(
            projection.tables.get(table, ()), key=lambda item: item["id"]
        ):
            run = row["sequence_run_id"]
            if run not in runs:
                continue
            facts = row["facts"]
            if table == SEQUENCE_POINTS:
                pair = facts.get("server_pair", {}).get("confirmed")
                team = facts.get("server_team", {}).get("confirmed")
                field = "facts/server_team/confirmed"
            else:
                pair, team = facts.get("server_pair"), facts.get("server_team")
                field = "facts/server_team"
            if pair and team in ("A", "B"):
                source = FactSource(table, row["id"], SourceKind.MATCH_SEQUENCE, field)
                pairs[run].append((pair, Candidate(team, source)))

    result: dict[tuple[int, str], list[Candidate]] = defaultdict(list)
    for run, anchors in pairs.items():
        match = runs[run]
        roster = rosters[match]
        if len(roster) != 2 or any(pair not in roster for pair, _ in anchors):
            continue
        for serving_pair, candidate in anchors:
            [receiving_pair] = roster - {serving_pair}
            result[match, serving_pair].append(candidate)
            result[match, receiving_pair].append(
                replace(candidate, value=other_side(candidate.value))
            )
    return result


def _fact_candidates(record: FactRecord) -> tuple[Candidate, ...]:
    if record.decision == Decision.CONFIRMED:
        return (
            Candidate(
                record.value,
                record.source,
                margin=(record.metadata or {}).get("line_margin_m"),
            ),
            *record.candidates,
        )
    return tuple(record.candidates)


def _serve_prediction(
    record: FactRecord,
    attempts: Sequence[FactRecord],
    landings: Sequence[FactRecord],
) -> FactRecord:
    if len(attempts) > 1 or any(
        attempt.subject.point_id != record.subject.point_id for attempt in attempts
    ):
        return replace(
            record, prediction_missing_reason=MissingPrediction.AMBIGUOUS_SEQUENCE_LINK
        )
    candidates = _fact_candidates(attempts[0]) if attempts else ()
    if record.kind == FactKind.SERVE_NUMBER:
        return _resolve(
            record, (candidate for candidate in candidates if candidate.value in (1, 2))
        )
    candidates = tuple(
        candidate for candidate in candidates if candidate.value in SERVE_RESULTS
    )
    if any(candidate.value == "let" for candidate in candidates):
        # Bounce position alone cannot distinguish a let from a valid delivery.
        return _resolve(record, candidates)
    boxes = [
        landing
        for landing in landings
        if (landing.metadata or {}).get("landing_region") == "service_box"
    ]
    if len(boxes) > 1:
        return replace(
            record, prediction_missing_reason=MissingPrediction.AMBIGUOUS_SEQUENCE_LINK
        )
    calls = (
        replace(candidate, value=result)
        for box in boxes
        for candidate in _fact_candidates(box)
        if (result := serve_result_for_landing(candidate.value)) is not None
    )
    return _resolve(record, (*candidates, *calls))


def _landing_prediction(
    record: FactRecord,
    point: Record,
    geometry: Record,
    profiles: Mapping[int, Record],
) -> FactRecord:
    court = point["facts"].get("service_court", {})
    choices = set(court.get("candidates", ()))
    if court.get("confirmed") is not None:
        choices.add(court["confirmed"])
    if len(choices) != 1:
        return replace(
            record,
            prediction_missing_reason=(
                MissingPrediction.AMBIGUOUS_SAVED_CANDIDATES
                if choices
                else MissingPrediction.NO_CANDIDATE
            ),
        )
    [side] = choices
    quality = geometry["quality_json"]
    current_geometry = geometry.get("definition_version") in FITTED_DEFINITION_VERSIONS
    fully_observed = (
        geometry.get("landing_source_kind") == "observed"
        if current_geometry
        else quality.get("landing_window_fully_observed") is True
    )
    if not fully_observed:
        return replace(
            record, prediction_missing_reason=MissingPrediction.LANDING_INPUTS_MISSING
        )
    calls = quality.get("service_box_line_call_candidates")
    if calls is None:
        # A legacy row has only the nominal position. It covers the complete
        # window only when that window is a single measured frame.
        bounce = quality.get("first_bounce_evidence", {})
        frame = bounce.get("original_frame")
        if (
            current_geometry
            or frame is None
            or bounce.get("frame_uncertainty") != 0
            or bounce.get("fractional_frame") != frame
            or bounce.get("used_frames") != [frame]
            or bounce.get("position_source_kind") != "observed"
        ):
            return replace(
                record,
                prediction_missing_reason=MissingPrediction.LANDING_INPUTS_MISSING,
            )
    profile_row = profiles.get(geometry.get("profile_id", 0))
    position = quality.get("landing_analysis_xyz_m")
    if position is None:
        x, y, z = (geometry.get(f"first_bounce_{axis}_m") for axis in "xyz")
        if x is not None and y is not None and z is not None:
            position = analysis_xyz((x, y, z), quality.get("hitter_court_side", 0))
    if (
        profile_row is None
        or position is None
        or not all(isfinite(value) for value in position)
        or position[1] <= 0
        or side not in ("left", "right")
    ):
        return replace(
            record, prediction_missing_reason=MissingPrediction.LANDING_INPUTS_MISSING
        )
    profile = CourtNetProfile.from_record(profile_row)
    left, right = diagonal_service_box(profile, 1 if side == "right" else -1)
    margin, value = landing_line_call(
        position[0],
        position[1],
        left,
        right,
        profile.service_line_m,
        profile.ball_radius_m,
    )
    if calls is not None and set(calls.get(side, ())) != {value}:
        return replace(
            record,
            prediction_missing_reason=MissingPrediction.AMBIGUOUS_SAVED_CANDIDATES,
        )
    field = "confirmed" if court.get("confirmed") is not None else "candidates"
    source = FactSource(
        SEQUENCE_POINTS,
        point["id"],
        SourceKind.MATCH_SEQUENCE,
        f"facts/service_court/{field}",
    )
    return _resolve(
        record,
        (Candidate(value, source, margin=margin),),
        {
            "service_box_prediction": {
                "service_court": side,
                "landing": asdict(record.source),
                "landing_analysis_xyz_m": list(position),
                "window_field": (
                    f"quality_json/service_box_line_call_candidates/{side}"
                    if calls is not None
                    else "quality_json/first_bounce_evidence"
                ),
                "profile_id": geometry["profile_id"],
            }
        },
    )


def add_saved_predictions(
    projection: Projection,
    landings: Mapping[int, Sequence[FactRecord]],
) -> None:
    """Add predictions after the ledger's original decisions and edges are set."""
    votes = _team_votes(projection)
    pair_keys = {
        row["id"]: row["pair_key"]
        for row in projection.tables.get("team_pair_assignments", ())
    }
    links: dict[int, list[Record]] = defaultdict(list)
    for row in projection.tables.get(SEQUENCE_POINTS, ()):
        for key in row["attempts"]:
            event_id = projection.event_ids.get((row["clip_id"], key))
            if event_id is not None:
                links[event_id].append(row)
    attempts: dict[tuple[int, FactKind], list[FactRecord]] = defaultdict(list)
    records = tuple(projection.records.values())
    for record in records:
        if (
            record.subject.event_id is not None
            and record.source.kind == SourceKind.MATCH_SEQUENCE
            and record.kind in (FactKind.SERVE_NUMBER, FactKind.SERVE_RESULT)
        ):
            attempts[record.subject.event_id, record.kind].append(record)
    geometry = {
        row["id"]: row for row in projection.tables.get("shot_geometry_features", ())
    }
    profiles = {
        row["id"]: row for row in projection.tables.get("court_net_profiles", ())
    }
    bindings = {
        row["id"]: row["evidence_json"].get(SEQUENCE_BINDING)
        for row in projection.tables.get("point_outcome_gt_labels", ())
    }
    for record in records:
        if record.decision != Decision.HELD or record.prediction is not None:
            continue
        if (
            record.kind == FactKind.SCORING_TEAM
            and record.hold_reason == "no_confirmed_scoring_anchor"
        ):
            pair = pair_keys[record.source.row_id]
            candidates = votes.get((record.subject.match_context_id, pair), ())
            projection.records[record.id] = _resolve(record, candidates)
            continue
        gt_serve = record.source.table == GT_ATTEMPTS and record.hold_reason in (
            "gt_serve_number_unresolved",
            "terminal_gt_visual_serve_result_unknown",
        )
        box = (
            record.kind == FactKind.LANDING_RESULT
            and record.hold_reason == "service_box_side_unknown"
        )
        if not (gt_serve or box):
            continue
        event_id = record.subject.event_id
        points = links.get(event_id, ()) if event_id is not None else ()
        if not points:
            updated = replace(
                record,
                prediction_missing_reason=MissingPrediction.SEQUENCE_LINK_MISSING,
            )
        elif (
            len(points) != 1
            or not points[0]["attempts"][record.subject.source_event_id]["same_point"]
            or points[0]["point_id"] != record.subject.point_id
        ):
            updated = replace(
                record,
                prediction_missing_reason=MissingPrediction.AMBIGUOUS_SEQUENCE_LINK,
            )
        elif box:
            updated = _landing_prediction(
                record, points[0], geometry[record.source.row_id], profiles
            )
        else:
            assert event_id is not None
            binding = bindings.get((record.metadata or {}).get("label_id"))
            if (
                not binding
                or binding.get("hold_reason") is not None
                or binding.get("projection_id") != points[0]["id"]
                or binding.get("point_id") != record.subject.point_id
            ):
                updated = replace(
                    record,
                    prediction_missing_reason=MissingPrediction.AMBIGUOUS_SEQUENCE_LINK,
                )
            else:
                updated = _serve_prediction(
                    record,
                    attempts.get((event_id, record.kind), ()),
                    landings.get(event_id, ()),
                )
        projection.records[record.id] = updated
