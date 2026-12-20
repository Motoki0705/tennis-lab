"""Constraints from the original review, including values outside the admission policy."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.tennis_scene.analytics.statistics_attribution import Row
from src.tennis_scene.analytics.statistics_estimates import EstimatedInput
from src.tennis_scene.analytics.statistics_outcome_gt import (
    BELOW_MIN_CONFIDENCE,
    SOURCE_NOT_SELECTED,
    PointOutcomeGt,
)

if TYPE_CHECKING:
    from src.tennis_scene.analytics.statistics_outcomes import ShotFacts


@dataclass(frozen=True)
class ReviewedPlay:
    """A single bound point. Held labels constrain estimates but cannot supply observations."""

    gt: PointOutcomeGt
    sequence: Row
    frames: dict[int, int]
    has_recorded_end: bool
    inactive_serves: tuple[tuple[int, EstimatedInput], ...]
    doubles: bool

    @property
    def serve_ace(self) -> bool:
        label = self.gt.label
        return bool(label["terminal_cause"] == "unreturned" and label["cause_detail"] == "serve_ace")

    @property
    def deciding_id(self) -> int | None:
        key: int | None = self.gt.label["deciding_contact_event_id"]
        return key

    def cited_frames(self) -> Iterable[int | None]:
        for key in (self.deciding_id, self.gt.label["terminal_event_id"]):
            if key is not None:
                yield self.frames.get(key)
        if self.gt.label["terminal_frame"] is not None:
            yield self.gt.label["terminal_frame"]

    def estimate_cause(self, hold: str | None) -> EstimatedInput | None:
        """Apply only after GT selection, never resolving a binding or review conflict."""
        if hold not in (SOURCE_NOT_SELECTED, BELOW_MIN_CONFIDENCE):
            return None
        fact = self.sequence["facts"]["terminal_cause"]
        cause = fact["confirmed"]
        if fact["hold_reason"] is not None or cause in (None, "unknown"):
            return None
        label = self.gt.label
        if label["label_source_kind"] == "ai_draft" and hold == SOURCE_NOT_SELECTED:
            rule = "unreviewed_point_sequence_cause"
        elif (
            hold == BELOW_MIN_CONFIDENCE and label["confidence"] == "low"
            and label["label_source_kind"] in ("human_reviewed", "human_corrected")
            and label["terminal_cause"] == cause
        ):
            rule = "sequence_cause_agrees_with_review"
        else:
            return None
        return EstimatedInput("match_sequence_points", self.sequence["id"], "terminal_cause", hold, rule, cause)

    def allows_number(self, shot: ShotFacts, number: int, previous: ShotFacts | None) -> bool:
        if number == 1 and shot.event["time_s"] <= 0.5:
            return False
        if number == 2 and (
            previous is None or previous.immediate != "fault" or previous.context_hold is not None
            or previous.event["point_id"] != self.gt.label["point_id"]
            or shot.event["point_id"] != self.gt.label["point_id"]
            or previous.attribution.player is None or previous.attribution.player != shot.attribution.player
            or (previous.attempt is not None and previous.attempt["serve_number"] == 2)
            # An unknown review cannot supply a fault. A fault already
            # established by the sequence survives an unknown review.
            or any(
                row["serve_number"] == 2 or row["result"] not in ("fault", "unknown")
                for row in self.gt.attempts if row["ball_event_id"] == previous.id
            )
        ):
            return False
        return all(
            row["serve_number"] in (None, number)
            for row in self.gt.attempts if row["ball_event_id"] == shot.id
        )

    def numbering_support(self, shot: ShotFacts) -> Iterable[EstimatedInput]:
        """Only an omitted earlier delivery can affect this ordinal."""
        for event_id, interval in self.inactive_serves:
            if (self.frames[event_id], event_id) < (shot.event["frame"], shot.id):
                yield interval

    def allows_serve(self, shot: ShotFacts, result: str, later_serve: bool) -> bool:
        if result == "in" and (later_serve or self.gt.label["terminal_cause"] == "double_fault"):
            return False
        for row in self.gt.attempts:
            if row["ball_event_id"] != shot.id:
                continue
            if row["result"] == "unknown" and self.gt.label["label_source_kind"] == "ai_draft":
                continue
            if row["result"] != result:
                return False
        return True

    def after_decision(self, shot: ShotFacts) -> bool:
        if self.deciding_id is None:
            return False
        frame = self.frames.get(self.deciding_id)
        return frame is None or (shot.event["frame"], shot.id) > (frame, self.deciding_id)

    def allows_result(self, shot: ShotFacts, result: str, *, last: bool, deciding_active: bool) -> bool:
        """Before the deciding shot only continuations are compatible with the ending."""
        label = self.gt.label
        cause = label["terminal_cause"]
        if not deciding_active or cause in ("unknown", "double_fault") or label.get("undetermined_reason"):
            return False
        if last:
            if cause == "other" and label["cause_detail"] not in (None, "failed_to_clear_no_net"):
                return False
            expected = "legal" if cause == "unreturned" else cause
            return self.deciding_id in (None, shot.id) and result == expected
        return self.deciding_id != shot.id and not self.after_decision(shot) and result == "legal"
