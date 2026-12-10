"""Replay the human review decisions against match-local AI point estimates."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from itertools import pairwise
from typing import Annotated, Any, Literal

from pydantic import Field, JsonValue

from src.tasks.base.annotation.contracts import Digest, Document, canonical_bytes
from src.tennis_scene.ball_events.annotation import (
    BallEventAnnotation,
    read_event_annotation,
)
from src.tennis_scene.match_layout import (
    HUMAN_AUTHOR,
    MatchLayout,
    split_match_clip_id,
    validate_clip_name,
    validate_match_id,
)
from src.utils.checksum import dual_sha256

_REVIEW_FIELDS = frozenset({
    "terminal_cause", "cause_detail", "undetermined_reason", "deciding_contact_event_id",
    "deciding_contact_side", "terminal_event_id", "terminal_frame", "terminal_time_s",
    "confidence", "rationale", "evidence", "winner_consistency", "serve_attempts",
    "review_resolution", "review_conflict",
})


class Reviewer(Document):
    kind: Literal["human"]
    role: Literal["owner", "human"]


class PointReview(Document):
    clip_name: str
    input_sha256: Digest
    provenance: Literal["human_reviewed", "human_corrected"]
    changes: dict[str, JsonValue]
    reviewed: dict[str, JsonValue] | None
    note: str | None

    def model_post_init(self, context: Any) -> None:
        validate_clip_name(self.clip_name)
        if not self.changes.keys() <= _REVIEW_FIELDS:
            raise ValueError("Point review can only change point-outcome fields")
        if self.provenance == "human_reviewed" and self.changes.keys() - {"review_conflict"}:
            raise ValueError("A confirmation cannot replace the point label")


class ReviewRound(Document):
    date: date
    reviewer: Reviewer
    points: Annotated[list[PointReview], Field(min_length=1)]

    def model_post_init(self, context: Any) -> None:
        if len({review.clip_name for review in self.points}) != len(self.points):
            raise ValueError("Repeated clip within a point review round")


class PointOutcomeReview(Document):
    schema_version: Literal[1]
    match_id: str
    created_by: Literal["human"]
    rounds: list[ReviewRound]

    def model_post_init(self, context: Any) -> None:
        validate_match_id(self.match_id)
        if any(a.date > b.date for a, b in pairwise(self.rounds)):
            raise ValueError("Point review rounds must follow the review dates")


def point_sha256(row: dict[str, Any]) -> str:
    return sha256(canonical_bytes(row)).hexdigest()


def review_input_sha256(point: dict[str, Any], annotation_sha256: str) -> str:
    return point_sha256({"point": point, "annotation_sha256": annotation_sha256})


def outcome_annotation_sha256(annotation: BallEventAnnotation) -> str:
    return sha256(annotation.canonical_bytes()).hexdigest()


def verify_outcome_media(layout: MatchLayout, annotation: BallEventAnnotation) -> None:
    _, clip_name = annotation.clip_id.split("/")
    for camera, expected in annotation.media_sha256.items():
        path = layout.clip_video(clip_name, camera)
        layout.relative(path)
        if dual_sha256(path) != expected:
            raise ValueError(f"{annotation.clip_id}/{camera}: point review media SHA-256 differs")


def draft_point(annotation: BallEventAnnotation) -> dict[str, Any]:
    estimate = annotation.point_outcome.model_dump(
        mode="json", exclude={"protocol", "serve_observations", "created_by", "reviewer", "provenance"},
    )
    return {
        **estimate, "clip_id": annotation.clip_id, "provenance": "ai_draft",
        "reviewer": f"ai:{annotation.point_outcome.created_by}",
    }


def apply_point_reviews(
    drafts: dict[str, dict[str, Any]], review: PointOutcomeReview,
    annotation_digests: Mapping[str, str],
) -> dict[str, dict[str, Any]]:
    """Apply only explicit human edits in order, checking the reviewed input."""
    points = dict(drafts)
    for review_round in review.rounds:
        for entry in review_round.points:
            clip_id = f"{review.match_id}/{entry.clip_name}"
            if clip_id not in points:
                raise ValueError(f"Review refers to a missing clip: {clip_id}")
            before = points[clip_id]
            if review_input_sha256(before, annotation_digests[clip_id]) != entry.input_sha256:
                raise ValueError(f"Point review refers to different input: {clip_id}")
            points[clip_id] = {
                **before, **entry.changes, "provenance": entry.provenance,
                "reviewer": f"{review_round.reviewer.kind}:{review_round.reviewer.role}",
            }
    return points


@dataclass(frozen=True)
class MatchPointOutcomes:
    review: PointOutcomeReview
    annotations: dict[str, BallEventAnnotation]
    drafts: dict[str, dict[str, Any]]
    points: dict[str, dict[str, Any]]

    def apply_review(self, review: PointOutcomeReview) -> MatchPointOutcomes:
        if review.match_id != self.review.match_id:
            raise ValueError("Review does not belong to the match")
        points = apply_point_reviews(self.drafts, review, self.annotation_digests())
        return MatchPointOutcomes(review, self.annotations, self.drafts, points)

    def unreviewed_clips(self) -> tuple[str, ...]:
        return tuple(
            split_match_clip_id(clip_id)[1]
            for clip_id, point in self.points.items()
            if point["provenance"] == "ai_draft"
        )

    @property
    def protocol(self) -> str:
        protocols: set[str | None] = {
            annotation.point_outcome.protocol for annotation in self.annotations.values()
        }
        if len(protocols) != 1 or None in protocols:
            raise ValueError("Match point estimates must identify one outcome protocol")
        protocol = protocols.pop()
        assert protocol is not None
        return protocol

    @property
    def sha256(self) -> str:
        return self.digest(self.points, self.reviewed_service_changes())

    def digest(self, points: dict[str, dict[str, Any]], reviewed_service: dict) -> str:
        return point_sha256({
            "match_id": self.review.match_id, "protocol": self.protocol, "points": points,
            "annotations": self.annotation_digests(), "reviewed_service": reviewed_service,
        })

    def annotation_digests(self) -> dict[str, str]:
        return {key: outcome_annotation_sha256(value) for key, value in self.annotations.items()}

    def reviewed_service_changes(
        self, through_review: int | None = None,
    ) -> dict[str, dict[str, tuple[str, str | None] | None]]:
        def by_contact(attempts: Any) -> dict[str, tuple[str, str | None]]:
            return {
                row["source_event_id"]: (row["result"], row["fault_cause"])
                for row in attempts if row["source_event_id"] is not None
            }

        previous = {key: by_contact(row["serve_attempts"]) for key, row in self.drafts.items()}
        changes: dict[str, dict[str, tuple[str, str | None] | None]] = {}
        for round_ in self.review.rounds[:through_review]:
            for entry in round_.points:
                if "serve_attempts" not in entry.changes:
                    continue
                clip_id = f"{self.review.match_id}/{entry.clip_name}"
                before, after = previous[clip_id], by_contact(entry.changes["serve_attempts"])
                for contact in before.keys() | after.keys():
                    if before.get(contact) != after.get(contact):
                        changes.setdefault(clip_id, {})[contact] = after.get(contact)
                previous[clip_id] = after
        return changes

    def serve_observations(self) -> dict[str, dict[str, tuple[str, str | None]]]:
        observed: dict[str, dict[str, tuple[str, str | None]]] = {}
        for clip_id, annotation in self.annotations.items():
            rows = annotation.point_outcome.serve_observations
            by_contact: dict[str, tuple[str, str | None]] = {
                row.source_event_id: (row.result, row.fault_cause) for row in rows
            }
            if len(by_contact) != len(rows):
                raise ValueError(f"Repeated serve observation for {clip_id}")
            if by_contact:
                observed[clip_id] = by_contact
        return observed


def read_match_point_outcomes(
    layout: MatchLayout, *, allow_missing_review: bool = False,
) -> MatchPointOutcomes:
    path = layout.point_outcome_review_json
    layout.relative(path)
    if allow_missing_review and not path.exists():
        review = PointOutcomeReview(
            schema_version=1, match_id=layout.match_id, created_by=HUMAN_AUTHOR, rounds=[],
        )
    else:
        review = PointOutcomeReview.model_validate_json(path.read_bytes())
    if (review.match_id, review.created_by) != (layout.match_id, HUMAN_AUTHOR):
        raise ValueError("Review does not belong to the match")
    annotations = {}
    for name in layout.clip_names():
        path = layout.ball_events_json(name)
        layout.relative(path)
        annotation = read_event_annotation(path)
        if annotation.clip_id != layout.clip_id(name):
            raise ValueError(f"Point estimate does not belong to the clip {name}")
        annotations[annotation.clip_id] = annotation
    if not annotations:
        raise ValueError("The match has no point estimates")
    drafts = {clip_id: draft_point(annotation) for clip_id, annotation in annotations.items()}
    digests = {clip_id: outcome_annotation_sha256(annotation) for clip_id, annotation in annotations.items()}
    return MatchPointOutcomes(review, annotations, drafts, apply_point_reviews(drafts, review, digests))
