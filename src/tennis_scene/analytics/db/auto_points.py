"""Persist state-machine points inferred from an automatic contact stream."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from sqlalchemy import Connection, insert, select, update

from src.tennis_scene.analytics.db.models import Base
from src.tennis_scene.analytics.metrics import POINT_RULE_SOURCE
from src.tennis_scene.analytics.point_outcome.auto_point import (
    OUTCOME_COLUMNS,
    AutoPointInference,
)
from src.tennis_scene.analytics.point_outcome.rule_evidence import (
    resolve_rule_teams,
    serve_attempt_evidence,
    serve_number_reasons,
)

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
        outcome = inference.outcome.to_record()
        columns = {name: outcome.pop(name) for name in OUTCOME_COLUMNS}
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
                    **({"point_decision": outcome["decision"]} if "decision" in outcome else {}),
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
        reasons = serve_number_reasons(attempts, inference.segment.opening)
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
                    "evidence_json": serve_attempt_evidence(
                        attempt, point.prediction_id, reason, serve_id, outcome_id
                    ),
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
        if (source := outcome.winner_attribution_event_id) is not None:
            evidence["winner_attribution_frame"] = next(
                event.frame for event in inference.events if event.source_event_id == source
            )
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
            teams, team_evidence = resolve_rule_teams(
                clip_pairs, evidence["server_side"], first_serve, evidence["winner_side"],
                evidence.get("winner_attribution_frame") if terminal is None else terminal,
            )
            connection.execute(
                update(points)
                .where(points.c.id == row["id"])
                .values(**teams, evidence_json={**evidence, **team_evidence})
            )
