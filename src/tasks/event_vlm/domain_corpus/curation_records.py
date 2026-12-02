"""Contracts between corpus authors, independent reviewers and the release builder."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any, Literal, TypeVar

from pydantic import Field, TypeAdapter

from .claim_audit import ClaimProof
from .schemas import (
    Citation,
    CorpusRecord,
    Identifier,
    KnowledgeItem,
    Language,
    NonEmpty,
)

LessonFormat = Literal["chapter", "faq", "comparison", "case_study"]
ReviewStatus = Literal["pass", "hold", "exclude"]
ClaimScope = Literal["domain", "rules", "attributed", "study_methods", "study_result"]
Topic = tuple[NonEmpty, NonEmpty, NonEmpty]
Record = TypeVar("Record", bound=CorpusRecord)


def read_worker_output(path: Path, model: type[Record]) -> Record:
    body = path.read_text().strip()
    if body.startswith("```json\n") and body.endswith("\n```"):
        body = body.removeprefix("```json\n").removesuffix("\n```")
    result: Record = TypeAdapter(model).validate_json(body)
    return result


class Sentence(CorpusRecord):
    text: NonEmpty
    cue: NonEmpty | None = None
    citations: tuple[Citation, ...] = ()
    knowledge_ids: tuple[Identifier, ...] = ()
    positive_labels: tuple[Identifier, ...] | None = None
    contrast_labels: tuple[Identifier, ...] = ()
    changed_fact: Identifier | None = None


class Lesson(CorpusRecord):
    id: Identifier
    kind: LessonFormat
    anchor_id: Identifier
    language: Language
    sentences: Annotated[tuple[Sentence, ...], Field(min_length=1)]


class Draft(CorpusRecord):
    items: tuple[KnowledgeItem, ...]
    lessons: tuple[Lesson, ...]


class Finding(CorpusRecord):
    status: ReviewStatus
    reason: NonEmpty


class ClaimCheck(Finding):
    scope_kind: ClaimScope | None = None
    retained: tuple[NonEmpty, ...] = ()
    required_facts: tuple[Identifier, ...] = ()
    proof: ClaimProof | None = None


class ItemCheck(ClaimCheck):
    key: NonEmpty


class SectionCheck(ClaimCheck):
    source_id: Identifier
    locator: NonEmpty
    topic_path: Topic | None = None
    lines: tuple[int, int] | None = None
    knowledge_ids: tuple[Identifier, ...] = ()
    positive_labels: tuple[Identifier, ...] | None = None
    verified_fact_lines: dict[Identifier, tuple[int, int]] = Field(default_factory=dict)
    out_of_scope_facts: dict[Identifier, NonEmpty] = Field(default_factory=dict)


class SentenceCheck(ClaimCheck):
    lesson_id: Identifier
    number: Annotated[int, Field(ge=1)]
    positive_labels: tuple[Identifier, ...] | None = None
    contrast_labels: tuple[Identifier, ...] = ()


class Review(CorpusRecord):
    items: tuple[ItemCheck, ...]
    sections: tuple[SectionCheck, ...]
    sentences: tuple[SentenceCheck, ...]


class _RevisionItemCheck(ItemCheck):
    revision: ItemCheck | None = None


class _RevisionSentenceCheck(SentenceCheck):
    revision: SentenceCheck | None = None


class _RevisionReview(CorpusRecord):
    items: tuple[_RevisionItemCheck, ...]
    sections: tuple[SectionCheck, ...]
    sentences: tuple[_RevisionSentenceCheck, ...]


def _resolve_checks(
    entries: Sequence[_RevisionItemCheck | _RevisionSentenceCheck],
    identity: tuple[str, ...],
) -> list[dict[str, Any]]:
    conflicts: set[tuple[Any, ...]] = set()
    checks: list[dict[str, Any]] = []
    for entry in entries:
        check = entry.model_dump(exclude={"revision"})
        checks.append(check)
        if "revision" not in entry.model_fields_set:
            continue
        other = entry.revision
        if other is None:
            conflicts.add(tuple(check[field] for field in identity))
        elif entry.model_dump(exclude={"reason", "revision"}) != other.model_dump(
            exclude={"reason"}
        ):
            conflicts.add(tuple(check[field] for field in identity))
            conflicts.add(tuple(getattr(other, field) for field in identity))
    return [
        check | {"status": "hold", "reason": "conflicting_revision_review"}
        if tuple(check[field] for field in identity) in conflicts
        else check
        for check in checks
    ]


def read_revision_review(path: Path) -> Review:
    """Keep checks that agree on evidence and quarantine both keys of conflicts."""
    record = read_worker_output(path, _RevisionReview)
    review: Review = Review.model_validate(
        {
            "items": _resolve_checks(record.items, ("key",)),
            "sections": record.sections,
            "sentences": _resolve_checks(record.sentences, ("lesson_id", "number")),
        }
    )
    return review


class RetentionReview(CorpusRecord):
    """Retention of the fixed source facts in previously published sentences."""

    retained_by_sentence: dict[NonEmpty, tuple[Identifier, ...]]
