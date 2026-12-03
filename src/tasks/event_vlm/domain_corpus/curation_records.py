"""Contracts between corpus authors, independent reviewers and the release builder."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field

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
Topic = tuple[NonEmpty, NonEmpty, NonEmpty]


class Sentence(CorpusRecord):
    text: NonEmpty
    cue: NonEmpty | None = None
    citations: tuple[Citation, ...] = ()
    knowledge_ids: tuple[Identifier, ...] = ()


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


class ItemCheck(Finding):
    key: NonEmpty


class SectionCheck(Finding):
    source_id: Identifier
    locator: NonEmpty
    topic_path: Topic | None = None
    lines: tuple[int, int] | None = None
    knowledge_ids: tuple[Identifier, ...] = ()
    retained: tuple[NonEmpty, ...] = ()


class SentenceCheck(Finding):
    lesson_id: Identifier
    number: Annotated[int, Field(ge=1)]
    retained: tuple[NonEmpty, ...] = ()


class Review(CorpusRecord):
    items: tuple[ItemCheck, ...]
    sections: tuple[SectionCheck, ...]
    sentences: tuple[SentenceCheck, ...]
