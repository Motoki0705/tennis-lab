"""Match bounded sequence points to confirmed scores and versioned GT labels."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace

from src.tennis_scene.analytics.ingest.score_adapter import ScoredClip
from src.tennis_scene.analytics.point_outcome.ground_truth import GroundTruthPoint
from src.tennis_scene.analytics.statistics_attribution import Row
from src.tennis_scene.human_annotation.project import count_to_dict
from src.utils.tennis_scoring import ScoreCount, Side, other_side

SEQUENCE_BINDING = "sequence_binding"
REVIEW_CONFLICT = "human_review_conflict"
FIRST_SERVER_A = "first_server_a"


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


def sequence_reference_count(count: ScoreCount, first_server: Side) -> dict[str, list[int]]:
    values = count_to_dict(count)
    return {field: counts[::-1] for field, counts in values.items()} if first_server == "B" else values


def sequence_reference_side(side: Side, first_server: Side) -> Side:
    """Name the ledger's first server A in the sequence coordinate system."""
    return other_side(side) if first_server == "B" else side


def sequence_reference_score(
    winner: Side, server: Side, before: ScoreCount, after: ScoreCount, *, first_server: Side,
) -> Row:
    return {
        "winner_team": sequence_reference_side(winner, first_server),
        "server_team": sequence_reference_side(server, first_server),
        "score_before": sequence_reference_count(before, first_server),
        "score_after": sequence_reference_count(after, first_server),
    }


def bind_sequence_point(
    projections: list[Row],
    event_sources: dict[int, str],
    anchor: str | None,
    *,
    opening_verified: bool,
) -> SequenceOutcomeBinding:
    """Bind one physical point by its opening contact before comparing values."""
    if len(projections) != 1:
        reason = (
            "sequence_point_missing" if not projections else "sequence_point_ambiguous"
        )
        return SequenceOutcomeBinding(None, None, hold_reason=reason)
    projection = projections[0]
    point_id, projection_id = projection["point_id"], projection["id"]
    if point_id is None:
        return SequenceOutcomeBinding(
            projection_id, None, hold_reason="sequence_point_unresolved"
        )
    if not opening_verified:
        return SequenceOutcomeBinding(
            projection_id, point_id, hold_reason="sequence_opening_end_unresolved"
        )
    if anchor is None or event_sources.get(projection["anchor_event_id"]) != anchor:
        return SequenceOutcomeBinding(
            projection_id, point_id, hold_reason="sequence_opening_contact_mismatch"
        )
    return SequenceOutcomeBinding(projection_id, point_id)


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
    anchor = opening_event(label)
    link = bind_sequence_point(projections, event_sources, anchor, opening_verified=opening_verified)
    if link.hold_reason is not None:
        return link
    score = clip.confirmed
    if (
        score is None
        or score.winner is None
        or score.server is None
        or score.before is None
        or clip.score_after is None
        or clip.match_point_key is None
    ):
        return replace(link, hold_reason="confirmed_score_unavailable")
    if (label.match_point_key, label.winner_team) != (
        clip.match_point_key,
        score.winner,
    ):
        return replace(link, hold_reason="outcome_gt_score_mismatch")

    reference = sequence_reference_score(
        score.winner, score.server, score.before, clip.score_after, first_server=first_server,
    )
    facts = projections[0]["facts"]
    conflicts = tuple(
        field
        for field, value in reference.items()
        if (inferred := facts[field]["confirmed"]) is not None and inferred != value
    )
    if conflicts:
        return replace(link, hold_reason="sequence_score_conflict", conflicting_fields=conflicts)
    cause_hold = None
    inference = facts["terminal_cause"]["confirmed"]
    opening_end = next(
        (event.court_side for event in clip.annotated_clip.events if event.source_event_id == anchor),
        None,
    )
    ledger_winner_end = (
        opening_end if score.winner == score.server else -opening_end
    ) if opening_end in (-1, 1) else None
    if review_conflict:
        cause_hold = REVIEW_CONFLICT
    elif label.winner_consistency == "conflict":
        cause_hold = "outcome_gt_terminal_winner_conflict"
    elif label.winner_side is None:
        cause_hold = "outcome_gt_winner_end_unavailable"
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
    return replace(link, score=reference, terminal_hold_reason=cause_hold)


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


def point_contains_event(event: Row, point: Row, clip_point_count: int) -> bool:
    start, end = point["start_frame"], point["end_frame"]
    if (start is not None and event["frame"] < start) or (
        end is not None and event["frame"] > end
    ):
        return False
    if event["point_id"] == point["id"]:
        return True
    if event["point_id"] is not None:
        return False
    return (clip_point_count == 1 or (start is not None and end is not None)) and (
        not event["adopted"]
        or event["kind"] == "unknown"
        or (
            event["kind"] == "shot"
            and event["provenance_json"].get("annotation_in_point") is True
        )
    )


def events_for_point(ordered: Iterable[Row], point: Row, clip_point_count: int) -> list[Row]:
    relevant = []
    for event in ordered:
        if point_contains_event(event, point, clip_point_count):
            if event["kind"] == "shot" and event["point_id"] is None:
                event = {**event, "in_point": False}
            relevant.append(event)
    return relevant
