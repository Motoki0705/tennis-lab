"""Match bounded sequence points to confirmed scores and versioned GT labels."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from src.tennis_scene.analytics.ingest.score_adapter import ScoredClip
from src.tennis_scene.analytics.point_outcome.ground_truth import GroundTruthPoint
from src.tennis_scene.analytics.statistics_attribution import Row
from src.tennis_scene.clip_studio.project import count_to_dict
from src.utils.tennis_scoring import ScoreCount, Side, other_side

SEQUENCE_BINDING = "sequence_binding"
REVIEW_CONFLICT = "human_review_conflict"


@dataclass(frozen=True)
class SequenceOutcomeBinding:
    projection_id: int | None
    point_id: int | None
    score: Row | None = None
    hold_reason: str | None = None
    terminal_hold_reason: str | None = None
    conflicting_fields: tuple[str, ...] = ()

    def record(self) -> Row:
        record = asdict(self)
        record["conflicting_fields"] = list(self.conflicting_fields)
        return record


def opening_event(label: GroundTruthPoint) -> str | None:
    return label.serve_attempts[0].source_event_id if label.serve_attempts else None


def _count(count: ScoreCount, flip: bool) -> dict[str, list[int]]:
    values = count_to_dict(count)
    return {field: counts[::-1] for field, counts in values.items()} if flip else values


def bind_sequence_outcome(
    clip: ScoredClip,
    label: GroundTruthPoint,
    projections: list[Row],
    event_sources: dict[int, str],
    *,
    first_server: Side,
    opening_verified: bool,
    review_conflict: bool,
) -> SequenceOutcomeBinding:
    """Support one scoring point per clip, with A named by the opening serve."""
    if len(projections) != 1:
        reason = (
            "sequence_point_missing" if not projections else "sequence_point_ambiguous"
        )
        return SequenceOutcomeBinding(None, None, hold_reason=reason)
    projection = projections[0]
    point_id, projection_id = projection["point_id"], projection["id"]
    score = clip.confirmed
    if point_id is None:
        return SequenceOutcomeBinding(
            projection_id, None, hold_reason="sequence_point_unresolved"
        )
    if not opening_verified:
        return SequenceOutcomeBinding(
            projection_id, point_id, hold_reason="sequence_opening_end_unresolved"
        )
    anchor = opening_event(label)
    if anchor is None or event_sources.get(projection["anchor_event_id"]) != anchor:
        return SequenceOutcomeBinding(
            projection_id, point_id, hold_reason="sequence_opening_contact_mismatch"
        )
    if (
        score is None
        or score.winner is None
        or score.server is None
        or score.before is None
        or clip.score_after is None
        or clip.match_point_key is None
    ):
        return SequenceOutcomeBinding(
            projection_id, point_id, hold_reason="confirmed_score_unavailable"
        )
    if (label.match_point_key, label.winner_team) != (
        clip.match_point_key,
        score.winner,
    ):
        return SequenceOutcomeBinding(
            projection_id, point_id, hold_reason="outcome_gt_score_mismatch"
        )

    flip = first_server == "B"
    reference = {
        "winner_team": other_side(score.winner) if flip else score.winner,
        "server_team": other_side(score.server) if flip else score.server,
        "score_before": _count(score.before, flip),
        "score_after": _count(clip.score_after, flip),
    }
    facts = projection["facts"]
    conflicts = tuple(
        field
        for field, value in reference.items()
        if (inferred := facts[field]["confirmed"]) is not None and inferred != value
    )
    if conflicts:
        return SequenceOutcomeBinding(
            projection_id,
            point_id,
            hold_reason="sequence_score_conflict",
            conflicting_fields=conflicts,
        )
    cause_hold = None
    inference = facts["terminal_cause"]["confirmed"]
    opening_end = next(
        (event.court_side for event in clip.v4.events if event.source_event_id == anchor),
        None,
    )
    ledger_winner_end = (
        opening_end if score.winner == score.server else -opening_end
    ) if opening_end in (-1, 1) else None
    if review_conflict:
        cause_hold = REVIEW_CONFLICT
    elif label.winner_consistency == "conflict":
        cause_hold = "outcome_gt_terminal_winner_conflict"
    elif any(
        end is not None and end != label.winner_side
        for end in (ledger_winner_end, facts["winner_side"]["confirmed"])
    ):
        cause_hold = "outcome_gt_winner_end_conflict"
    elif (
        label.terminal_cause != "unknown"
        and inference is not None
        and inference != label.terminal_cause
    ):
        cause_hold = "sequence_terminal_cause_conflict"
    return SequenceOutcomeBinding(
        projection_id, point_id, reference, terminal_hold_reason=cause_hold
    )


def reviewed_score_row(point: Row, label: Row, release: Row) -> Row:
    """Apply the persisted ledger binding in memory for the selected mode."""
    binding = label["evidence_json"][SEQUENCE_BINDING]
    score = binding["score"] or {}
    return {
        **point,
        "score_status": "confirmed" if score else "unknown",
        "score_source": "projects_json" if score else None,
        "score_before_json": score.get("score_before"),
        "score_after_json": score.get("score_after"),
        "winner_team": score.get("winner_team"),
        "server_team": score.get("server_team"),
        "terminal_cause": "unknown",
        "terminal_cause_source": "unknown",
        "evidence_json": {
            **point["evidence_json"],
            SEQUENCE_BINDING: {
                **binding,
                "label_id": label["id"],
                "projects_sha256": release["projects_json_sha256"],
                "gt_sha256": release["gt_sha256"],
                "gt_version": release["gt_version"],
            },
        },
    }
