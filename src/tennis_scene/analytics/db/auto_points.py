"""Persist state-machine points inferred from an automatic contact stream."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from sqlalchemy import Connection, insert, select, update

from src.tennis_scene.analytics.db.models import Base
from src.tennis_scene.analytics.metrics import POINT_RULE_SOURCE
from src.tennis_scene.analytics.point_outcome.auto_point import AutoPointInference
from src.tennis_scene.analytics.point_outcome.rules import ServeAttempt

_TABLES = Base.metadata.tables


@dataclass(frozen=True)
class StoredPoint:
    id: int
    prediction_id: int
    start_frame: int
    end_frame: int
    inference: AutoPointInference

    def contains(self, frame: int) -> bool:
        return self.start_frame <= frame <= self.end_frame


def point_frames(inference: AutoPointInference) -> tuple[int, int]:
    """Return inclusive point bounds: a decided point ends at its terminal frame."""
    segment, terminal = inference.segment, inference.outcome.terminal_frame
    return segment.start, segment.end - 1 if terminal is None else terminal


def _number_reasons(attempts: Sequence[ServeAttempt], opening: str) -> list[str]:
    reasons = []
    previous: ServeAttempt | None = None
    for attempt in attempts:
        if attempt.serve_number is None:
            reasons.append(
                "rule_serve_within_clip_lead_in"
                if previous is None
                else "serve_number_unknown"
            )
        elif previous is None:
            reasons.append(f"rule_first_serve_after_{opening}")
        elif previous.result == "fault":
            reasons.append("rule_fault_transition")
        else:
            reasons.append("rule_let_replay")
        previous = attempt
    return reasons


def store_rule_points(
    connection: Connection,
    clip: Mapping[str, Any],
    stream_id: int,
    inferences: Sequence[AutoPointInference],
    match_point_keys: Sequence[str | None],
) -> list[StoredPoint]:
    """Insert each prediction and the point row that cites it."""
    common = {
        "owner_team_id": clip["owner_team_id"],
        "visibility": clip["visibility"],
        "clip_id": clip["id"],
    }
    stored = []
    for inference, match_point_key in zip(inferences, match_point_keys, strict=True):
        outcome = asdict(inference.outcome)
        columns = {
            name: outcome.pop(name)
            for name in (
                "terminal_cause",
                "winner_side",
                "terminal_frame",
                "terminal_time_s",
            )
        }
        prediction_id = connection.execute(
            insert(_TABLES["point_outcome_predictions"])
            .values(
                **common,
                event_stream_id=stream_id,
                point_key=inference.point_key,
                match_point_key=match_point_key,
                estimator_version=inference.provenance["estimator_version"],
                input_mode="auto_events",
                input_sha256=inference.input_sha256,
                provenance_json=inference.provenance,
                **columns,
                evidence_json={
                    **outcome,
                    "input_events": [asdict(event) for event in inference.events],
                    "retry_candidates": sorted(inference.retry_candidates),
                },
            )
            .returning(_TABLES["point_outcome_predictions"].c.id)
        ).scalar_one()
        start, end = point_frames(inference)
        decided = columns["terminal_cause"] != "unknown"
        point_id = connection.execute(
            insert(_TABLES["points"])
            .values(
                **common,
                match_context_id=clip["match_context_id"],
                outcome_prediction_id=prediction_id,
                point_key=inference.point_key,
                match_point_key=match_point_key,
                start_frame=start,
                end_frame=end,
                score_status="unknown",
                terminal_cause=columns["terminal_cause"],
                terminal_cause_source=POINT_RULE_SOURCE if decided else "unknown",
                evidence_json={
                    "source": POINT_RULE_SOURCE,
                    "segment": inference.segment.to_record(),
                    "server_side": inference.outcome.server_side,
                    "winner_side": inference.outcome.winner_side,
                    "cause_detail": inference.outcome.cause_detail,
                    "confidence": inference.outcome.confidence,
                    "hold_reason": inference.outcome.hold_reason,
                    "cause_hold_reason": inference.outcome.cause_hold_reason,
                    "match_point_key_missing_reason": None
                    if match_point_key is not None
                    else "overlapping_clip_point_identity_unresolved",
                },
            )
            .returning(_TABLES["points"].c.id)
        ).scalar_one()
        stored.append(StoredPoint(point_id, prediction_id, start, end, inference))
    return stored


def store_rule_attempts(
    connection: Connection,
    clip: Mapping[str, Any],
    points: Sequence[StoredPoint],
    event_ids: Mapping[str, int],
) -> None:
    """Persist the attempts and resolve the contacts cited by each point."""
    for point in points:
        inference = point.inference
        outcome = inference.outcome
        attempts = outcome.serve_attempts
        reasons = _number_reasons(attempts, inference.segment.opening)
        rows = []
        for index, (attempt, reason) in enumerate(zip(attempts, reasons, strict=True)):
            outcome_id = (
                event_ids[attempt.outcome_event_id]
                if attempt.outcome_event_id is not None
                else None
            )
            serve_id = event_ids[attempt.source_event_id]
            rows.append(
                {
                    "owner_team_id": clip["owner_team_id"],
                    "visibility": clip["visibility"],
                    "clip_id": clip["id"],
                    "point_id": point.id,
                    "ball_event_id": serve_id,
                    "attempt_index": index,
                    "serve_number": attempt.serve_number,
                    "replay_index": attempt.replay_index,
                    "result": attempt.result,
                    "fault_cause": attempt.fault_cause,
                    "source_kind": POINT_RULE_SOURCE,
                    "evidence_json": {
                        "source": POINT_RULE_SOURCE,
                        "prediction_id": point.prediction_id,
                        "number_reason": reason,
                        "result_reason": attempt.hold_reason
                        if attempt.result == "unknown"
                        else None,
                        "rule_hold_reason": attempt.hold_reason,
                        "source_event_id": attempt.source_event_id,
                        "outcome_source_event_id": attempt.outcome_event_id,
                        "corroborating_bounce_frame": attempt.corroborating_bounce_frame,
                        "evidence_ball_event_ids": [
                            event_id
                            for event_id in (serve_id, outcome_id)
                            if event_id is not None
                        ],
                    },
                }
            )
        if rows:
            connection.execute(insert(_TABLES["serve_attempts"]), rows)
        cited = {
            "deciding_contact": outcome.deciding_contact_event_id,
            "terminal": outcome.terminal_event_id,
        }
        evidence: dict[str, Any] = {
            "evidence_ball_event_ids": [
                event_ids[source] for source in outcome.evidence_event_ids
            ]
        }
        for name, source in cited.items():
            evidence[f"{name}_source_event_id"] = source
            evidence[f"{name}_ball_event_id"] = event_ids[source] if source else None
        _merge_evidence(connection, point.id, evidence)


def _merge_evidence(
    connection: Connection, point_id: int, values: Mapping[str, Any]
) -> None:
    points = _TABLES["points"]
    current = connection.execute(
        select(points.c.evidence_json).where(points.c.id == point_id)
    ).scalar_one()
    connection.execute(
        update(points)
        .where(points.c.id == point_id)
        .values(evidence_json={**current, **values})
    )


def _team_at(
    pairs: Sequence[Mapping[str, Any]], side: int | None, frame: int | None
) -> tuple[str | None, int | None, str | None]:
    if side is None or frame is None:
        return None, None, "court_side_undecided"
    rows = [
        row
        for row in pairs
        if row["court_side"] == side and row["start_frame"] <= frame < row["end_frame"]
    ]
    if len(rows) != 1:
        return None, None, "court_pair_unresolved"
    row = rows[0]
    if row["scoring_team"] is None:
        return None, row["id"], "scoring_team_unresolved"
    return row["scoring_team"], row["id"], None


def assign_rule_teams(connection: Connection, clip_ids: Sequence[int]) -> None:
    """Map the court sides decided by the state machine to scoring teams.

    The server side is read at the first serve and the winner side at the
    terminal frame, using the S3 pair assignments saved for the same clip.
    """
    points, pairs = _TABLES["points"], _TABLES["team_pair_assignments"]
    events, attempts = _TABLES["ball_events"], _TABLES["serve_attempts"]
    predictions = _TABLES["point_outcome_predictions"]
    for clip_id in clip_ids:
        clip_pairs = list(
            connection.execute(select(pairs).where(pairs.c.clip_id == clip_id))
            .mappings()
            .all()
        )
        rows = (
            connection.execute(
                select(points).where(
                    points.c.clip_id == clip_id,
                    points.c.outcome_prediction_id.is_not(None),
                )
            )
            .mappings()
            .all()
        )
        for row in rows:
            evidence = row["evidence_json"]
            first_serve = connection.execute(
                select(events.c.frame)
                .join(attempts, attempts.c.ball_event_id == events.c.id)
                .where(attempts.c.point_id == row["id"])
                .order_by(attempts.c.attempt_index)
                .limit(1)
            ).scalar_one_or_none()
            terminal = connection.execute(
                select(predictions.c.terminal_frame).where(
                    predictions.c.id == row["outcome_prediction_id"]
                )
            ).scalar_one()
            server, server_pair, server_reason = _team_at(
                clip_pairs, evidence["server_side"], first_serve
            )
            winner, winner_pair, winner_reason = _team_at(
                clip_pairs, evidence["winner_side"], terminal
            )
            if (
                server is not None
                and winner is not None
                and (server == winner)
                != (evidence["server_side"] == evidence["winner_side"])
            ):
                server = winner = None
                server_reason = winner_reason = "court_side_team_conflict"
            connection.execute(
                update(points)
                .where(points.c.id == row["id"])
                .values(
                    server_team=server,
                    winner_team=winner,
                    evidence_json={
                        **evidence,
                        "server_frame": first_serve,
                        "server_pair_assignment_id": server_pair,
                        "server_team_missing_reason": server_reason,
                        "winner_frame": terminal,
                        "winner_pair_assignment_id": winner_pair,
                        "winner_team_missing_reason": winner_reason,
                    },
                )
            )
