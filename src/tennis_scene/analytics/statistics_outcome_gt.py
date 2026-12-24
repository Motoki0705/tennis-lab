"""Select stored point outcome GT for one statistics run under an explicit policy.

The GT is a development and evaluation reference. A run uses it only when the
caller passes an :class:`OutcomeGtPolicy`. No policy means no GT, never a default.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, cast

from src.tennis_scene.analytics.ingest.input_files import sha256_value
from src.tennis_scene.analytics.metrics import MATCH_SEQUENCE_SOURCE, TerminalCause
from src.tennis_scene.analytics.outcome_gt.vocabulary import (
    CONFIDENCE_RANK,
    GT_CONFIDENCES,
    GT_FAULT_CAUSES,
    GT_SOURCE_KINDS,
    GroundTruthConfidence,
    GroundTruthSource,
    ServeEvidenceBasis,
)
from src.tennis_scene.analytics.sequence_outcomes import REVIEW_CONFLICT
from src.tennis_scene.analytics.statistics_attribution import Row, Tables

# A serve attempt whose result comes from the reviewed GT. It is a separate
# source kind from manual_confirmed, so drafts are never relabelled as manual.
OUTCOME_GT_ATTEMPT_SOURCE = "outcome_gt"
OUTCOME_GT_CAUSE_SOURCE = "outcome_gt"
SERVE_GT_CONFLICT = "outcome_gt_serve_conflict"
BELOW_MIN_CONFIDENCE = "terminal_gt_below_min_confidence"
SOURCE_NOT_SELECTED = "terminal_gt_source_not_selected"
GT_CAUSE_UNKNOWN = "terminal_gt_cause_unknown"
GT_LABEL_MISSING = "terminal_gt_label_missing"
CAUSE_SOURCES_CONFLICT = "terminal_cause_sources_conflict"
FAILED_TO_CLEAR = "failed_to_clear_no_net"
GT_POLICY_REASONS = (
    BELOW_MIN_CONFIDENCE,
    SOURCE_NOT_SELECTED,
    GT_CAUSE_UNKNOWN,
    GT_LABEL_MISSING,
    CAUSE_SOURCES_CONFLICT,
)


@dataclass(frozen=True)
class OutcomeGtPolicy:
    """The GT file, source kinds and minimum confidence that one run may use."""

    gt_sha256: str
    sources: tuple[GroundTruthSource, ...]
    min_confidence: GroundTruthConfidence
    reference_below_high: bool = False

    def __post_init__(self) -> None:
        sha256_value(self.gt_sha256, "terminal-gt-sha256")
        if (
            not self.sources
            or len(set(self.sources)) != len(self.sources)
            or any(source not in GT_SOURCE_KINDS for source in self.sources)
        ):
            raise ValueError(
                "Outcome GT sources must be distinct values from "
                + ", ".join(GT_SOURCE_KINDS)
            )
        if self.min_confidence not in GT_CONFIDENCES:
            raise ValueError("Outcome GT minimum confidence must be high, medium or low")
        if type(self.reference_below_high) is not bool:
            raise ValueError("Outcome GT reference_below_high must be a boolean")
        object.__setattr__(
            self,
            "sources",
            tuple(source for source in GT_SOURCE_KINDS if source in self.sources),
        )

    @classmethod
    def from_args(
        cls,
        gt_sha256: str,
        sources: Iterable[str],
        min_confidence: str,
        *,
        reference_below_high: bool = False,
    ) -> OutcomeGtPolicy:
        return cls(
            gt_sha256,
            tuple(cast(GroundTruthSource, source) for source in sources),
            cast(GroundTruthConfidence, min_confidence),
            reference_below_high,
        )

    @classmethod
    def from_json(cls, value: object) -> OutcomeGtPolicy | None:
        if value is None:
            return None
        required = {"gt_sha256", "sources", "min_confidence"}
        if not isinstance(value, dict) or value.keys() - {"reference_below_high"} != required:
            raise ValueError("Invalid stored outcome GT policy")
        return cls.from_args(
            value["gt_sha256"], value["sources"], value["min_confidence"],
            reference_below_high=value.get("reference_below_high", False),
        )

    def to_json(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "gt_sha256": self.gt_sha256,
            "sources": list(self.sources),
            "min_confidence": self.min_confidence,
        }
        if self.reference_below_high:
            record["reference_below_high"] = True
        return record

    def hold(self, label: Row) -> str | None:
        if label.get("evidence_json", {}).get(REVIEW_CONFLICT) is not None:
            return cast(str, REVIEW_CONFLICT)
        if label["label_source_kind"] not in self.sources:
            return SOURCE_NOT_SELECTED
        if CONFIDENCE_RANK[label["confidence"]] < CONFIDENCE_RANK[self.min_confidence]:
            return BELOW_MIN_CONFIDENCE
        return None


@dataclass(frozen=True)
class GtRef:
    label_id: int
    source_kind: str
    confidence: str


@dataclass(frozen=True)
class PointOutcomeGt:
    label: Row
    attempts: tuple[Row, ...]
    hold: str | None

    @property
    def ref(self) -> GtRef:
        return GtRef(
            int(self.label["id"]), str(self.label["label_source_kind"]),
            str(self.label["confidence"]),
        )

    @property
    def cause(self) -> TerminalCause | None:
        cause = self.label["terminal_cause"]
        if self.hold is not None or cause == "unknown":
            return None
        return cast(TerminalCause, cause)

    @property
    def unknown_reason(self) -> str:
        return self.hold or GT_CAUSE_UNKNOWN

    @property
    def names_failed_shot(self) -> bool:
        """The review says that the deciding contact itself lost the point, whatever the policy admits."""
        cause = self.label["terminal_cause"]
        if cause == "other":
            return self.label["cause_detail"] in (None, FAILED_TO_CLEAR)
        return cause not in ("unknown", "unreturned", "double_fault")

    @property
    def ace(self) -> bool | None:
        """The terminal GT classifies the point as an ace or another known ending."""
        cause = self.cause
        if cause is None:
            return None
        return bool(cause == "unreturned" and self.label["cause_detail"] == "serve_ace")


def select_outcome_gt(
    tables: Tables, policy: OutcomeGtPolicy | None
) -> dict[int, PointOutcomeGt]:
    """Return each point's GT and whether the run's policy admits it."""
    if policy is None:
        return {}
    releases = [
        row
        for row in tables["point_outcome_gt_releases"]
        if row["gt_sha256"] == policy.gt_sha256
    ]
    if len(releases) != 1:
        raise ValueError(
            "The match's ingest run has no stored outcome GT with this SHA-256"
        )
    release_id = releases[0]["id"]
    attempts: dict[int, list[Row]] = defaultdict(list)
    for row in tables["point_outcome_gt_serve_attempts"]:
        attempts[row["label_id"]].append(row)
    selected = {}
    for label in tables["point_outcome_gt_labels"]:
        if label["release_id"] != release_id or label["point_id"] is None:
            continue
        selected[label["point_id"]] = PointOutcomeGt(
            label,
            tuple(sorted(attempts[label["id"]], key=lambda row: row["attempt_index"])),
            policy.hold(label),
        )
    return selected


_ATTEMPT_FIELDS = ("serve_number", "replay_index", "result", "fault_cause")


def _known(value: object) -> bool:
    return value is not None and value != "unknown"


def gt_attempt_unknown_reason(attempt: Row) -> str | None:
    if attempt["result_basis"] == ServeEvidenceBasis.UNKNOWN:
        return str(attempt["result_evidence_json"]["reason"])
    return None


def overlay_serve_attempts(
    attempts: Iterable[Row], outcome_gt: dict[int, PointOutcomeGt]
) -> tuple[list[Row], list[dict[str, Any]]]:
    """Use admitted GT attempt results on the S3 attempt of the same serve contact.

    The GT result replaces S3's result. The GT number replaces S3's number only
    when the GT numbers the attempt; otherwise S3's number and basis stay.
    """
    gt_by_event = {}
    diagnostics = []
    for point in outcome_gt.values():
        if point.hold is not None:
            continue
        for attempt in point.attempts:
            if (reason := gt_attempt_unknown_reason(attempt)) is not None:
                diagnostics.append(
                    {
                        "reason": reason,
                        "label_id": point.label["id"],
                        "serve_attempt_id": attempt["id"],
                        "ball_event_id": attempt["ball_event_id"],
                    }
                )
            elif (
                attempt["ball_event_id"] is not None and attempt["result"] != "unknown"
            ):
                gt_by_event[attempt["ball_event_id"]] = (point, attempt)
    matched: set[int] = set()
    rows = []
    for row in attempts:
        found = gt_by_event.get(row["ball_event_id"])
        if found is None or row["ball_event_id"] is None:
            rows.append(row)
            continue
        point, attempt = found
        matched.add(row["ball_event_id"])
        numbered = attempt["serve_number"] is not None
        reference = {
            "label_id": point.label["id"],
            "serve_attempt_id": attempt["id"],
            "label_source_kind": point.label["label_source_kind"],
            "confidence": point.label["confidence"],
            "numbered": numbered,
            "result_basis": attempt["result_basis"],
        }
        # Keep S3's original vocabulary in the audit, including on a real conflict.
        observed = row
        if row["source_kind"] == MATCH_SEQUENCE_SOURCE:
            fault_cause = row["fault_cause"]
            observed = {**row, "fault_cause": GT_FAULT_CAUSES.get(fault_cause, fault_cause)}
        conflicts = [
            field
            for field in _ATTEMPT_FIELDS
            if _known(observed[field])
            and _known(attempt[field])
            and observed[field] != attempt[field]
        ]
        manual = row["source_kind"] == "manual_confirmed"
        if conflicts:
            diagnostics.append(
                {
                    "reason": "outcome_gt_conflicts_with_manual_attempt"
                    if manual
                    else SERVE_GT_CONFLICT,
                    "serve_attempt_id": row["id"],
                    "fields": conflicts,
                    **reference,
                }
            )
        if manual:
            rows.append(row)
            continue
        if conflicts:
            rows.append(
                {
                    **row,
                    "evidence_json": {
                        **row["evidence_json"],
                        "outcome_gt_conflict": {**reference, "fields": conflicts},
                    },
                }
            )
            continue
        fault = attempt["result"] == "fault"
        rows.append(
            {
                **row,
                "serve_number": attempt["serve_number"]
                if numbered
                else row["serve_number"],
                "replay_index": attempt["replay_index"]
                if numbered
                else row["replay_index"],
                "result": attempt["result"],
                "fault_cause": (attempt["fault_cause"] or row["fault_cause"])
                if fault
                else None,
                "source_kind": OUTCOME_GT_ATTEMPT_SOURCE,
                "evidence_json": {
                    **row["evidence_json"],
                    "outcome_gt": reference,
                    "s3_observation": {
                        field: row[field] for field in (*_ATTEMPT_FIELDS, "source_kind")
                    },
                },
            }
        )
    diagnostics.extend(
        {
            "reason": "outcome_gt_serve_attempt_unmatched",
            "label_id": point.label["id"],
            "serve_attempt_id": attempt["id"],
            "ball_event_id": event_id,
        }
        for event_id, (point, attempt) in sorted(gt_by_event.items())
        if event_id not in matched
    )
    return rows, diagnostics


def attempt_gt_ref(attempt: Row) -> GtRef | None:
    reference = attempt["evidence_json"].get("outcome_gt")
    if attempt["source_kind"] != OUTCOME_GT_ATTEMPT_SOURCE or reference is None:
        return None
    return GtRef(
        int(reference["label_id"]), str(reference["label_source_kind"]),
        str(reference["confidence"]),
    )
