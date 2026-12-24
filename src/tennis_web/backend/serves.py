"""Map analytics serve observations onto the match API contract."""

from __future__ import annotations

from collections.abc import Mapping

from src.tennis_scene.analytics.serve_analysis import ANNOTATED_SERVICE_LET, Serve
from src.tennis_scene.analytics.statistics import FirstServe
from src.tennis_web.backend.player_names import display_name
from src.tennis_web.backend.schemas import (
    CountedFirstServe,
    PointScore,
    PracticalServePopulation,
    ServeAnalysisOutcome,
    ServeAnalysisRow,
    ServeEvidence,
    SideCounts,
)
from src.tennis_web.backend.shots import ShotProjection


def serve_row(
    serve: Serve, point_id: str | None, index: int, projection: ShotProjection,
    *, first_serves: Mapping[int, FirstServe], practical: Serve | None = None, strict_candidate: bool = True,
) -> ServeAnalysisRow:
    point, shot, attempt, score = serve.point, serve.shot, serve.attempt, serve.score
    geometry = shot.geometry if shot is not None else None
    positions = projection.analysis_shot(shot, index, point_id) if shot is not None else None
    id_suffix = str(attempt["id"]) if attempt else f"shot-{shot.id}" if shot else None
    if id_suffix is None:
        raise ValueError("A serve row requires a persisted attempt or a contact")
    attempt_evidence = attempt["evidence_json"] if attempt is not None else {}
    gt = attempt_evidence.get("outcome_gt", {})
    gt_reference = gt or attempt_evidence.get("outcome_gt_conflict", {})
    before = score.before
    outcome = serve.outcome
    player = serve.player
    first_serve = next((
        first_serves[row["id"]] for row in practical.attempts if row["id"] in first_serves
    ), None) if practical is not None else None
    return ServeAnalysisRow(
        id=f"sv-{id_suffix}",
        point_id=point_id,
        shot_id=positions.id if positions else None,
        server_team=score.server,
        player_id=player.value,
        display_name=display_name(projection.display_names, player.value),
        player_missing_reason=player.missing_reason,
        point_winner_team=score.winner,
        point_outcome=serve.point_outcome.value,
        point_outcome_missing_reason=serve.point_outcome.missing_reason,
        serve_side=serve.side.value,
        serve_side_missing_reason=serve.side.missing_reason,
        serve_number=serve.number.value,
        serve_number_missing_reason=serve.number.missing_reason,
        serve_type=serve.serve_type.value,
        serve_type_missing_reason=serve.serve_type.missing_reason,
        result=serve.result.value,
        result_missing_reason=serve.result.missing_reason,
        outcome=ServeAnalysisOutcome(
            result=outcome.result, kind=outcome.kind, source=outcome.source,
            hold_reason=outcome.hold_reason,
        ),
        fault_cause=(
            attempt["fault_cause"]
            if attempt and serve.result.value == "fault" and "fault_cause" not in serve.attempt_conflicts
            else None
        ),
        course=serve.course.value,
        course_missing_reason=serve.course.missing_reason,
        practical_course=practical.practical_course.value if practical is not None else None,
        practical_course_sources=list(practical.practical_course_sources) if practical is not None else [],
        speed_kmh=serve.speed_kmh.value,
        speed_missing_reason=serve.speed_kmh.missing_reason,
        landing=positions.landing if positions else None,
        landing_missing_reason=positions.landing_missing_reason if positions else "serve_contact_missing",
        trajectory=positions.trajectory if positions else None,
        trajectory_missing_reason=positions.trajectory_missing_reason if positions else "serve_contact_missing",
        strict_candidate=None if strict_candidate else False,
        practical_population=PracticalServePopulation(
            server_team=practical.score.server, player_id=practical.player_id,
            serve_side=practical.side.value, point_outcome=practical.point_outcome.value,
            serve_type=practical.serve_type.value, result=practical.result.value,
            speed_kmh=practical.speed_kmh.value,
            speed_sources=list(practical.practical_speed_sources),
            result_sources=list(practical.practical_result_sources),
            first_serve=CountedFirstServe(player_id=first_serve.player, result=first_serve.result)
            if first_serve is not None else None,
        ) if practical is not None else None,
        evidence=ServeEvidence(
            serve_attempt_ids=[row["id"] for row in serve.attempts],
            ball_event_ids=list(serve.event_ids),
            result_event_ids=sorted(set(
                serve.annotated_let_event_ids or attempt_evidence.get("evidence_ball_event_ids", ())
            )),
            point_ids=[view.id for view in point.local] if point is not None else [],
            sequence_point_ids=list(point.sequence_point_ids) if point is not None else [],
            geometry_id=geometry["id"] if geometry else None,
            geometry_version=geometry["definition_version"] if geometry else None,
            court_profile_id=geometry["profile_id"] if geometry else None,
            score_source="match_sequence" if score.estimates else "projects_json" if score.hold is None else None,
            score_before=PointScore(
                games=SideCounts(A=before.games[0], B=before.games[1]),
                points=SideCounts(A=before.points[0], B=before.points[1]),
            ) if before is not None else None,
            projects_sha256=score.source_sha256,
            score_label_ids=list(score.label_ids),
            attempt_source=attempt["source_kind"] if attempt else None,
            number_basis=serve.number_basis,
            number_restriction=serve.number_restriction,
            result_basis=(ANNOTATED_SERVICE_LET if serve.annotated_let_event_ids else None)
            or gt.get("result_basis") or attempt_evidence.get("result_reason") or (
                attempt["source_kind"] if attempt is not None and serve.result.value is not None else None
            ),
            outcome_gt_label_id=gt_reference.get("label_id"),
            outcome_gt_serve_attempt_id=gt_reference.get("serve_attempt_id"),
            conflicting_attempt_fields=list(serve.attempt_conflicts),
            attempt_hold_reasons=attempt_evidence.get("sequence_hold_reasons", []),
            score_side=serve.score_side,
            contact_side=serve.contact_side,
            contact_x_m=geometry["contact_x_m"] if geometry else None,
            server_end=serve.server_end,
        ),
    )
