"""Score saved completions with the existing evaluation and GRPO contracts."""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass
from functools import cached_property
from typing import Literal, Self, get_args

from pydantic import model_validator

from src.tasks.event_vlm.contact_tool import split_thinking_completion
from src.tasks.event_vlm.db_qa.schema import AnswerSpec, DbQaQuestionType, QaRecord
from src.tasks.event_vlm.db_qa.scoring import DB_QA_SCORER_VERSION, score_answer
from src.tasks.event_vlm.evaluation.scoring import (
    A1_SCORER_VERSION,
    FinishReason,
    Prediction,
    parse_contact_answer,
)
from src.tasks.event_vlm.rl.rewards import (
    REWARD_VERSION,
    RewardBreakdown,
    RewardTarget,
    score_completion,
)
from src.tasks.event_vlm.schema import ContactLabel, Nonempty, Record, Source
from src.tasks.event_vlm.sft.chat import Example

from .records import CompletionOutput, QuestionKey, Split, Task

Failure = Literal["truncated", "think_unclosed", "parse_error", "invalid_label"]
FAILURE_NAMES: tuple[Failure, ...] = get_args(Failure)
FAILURES: frozenset[Hashable] = frozenset(
    ("failure", failure) for failure in FAILURE_NAMES
)
VERSIONS = {
    "a1_scorer": A1_SCORER_VERSION,
    "db_qa_scorer": DB_QA_SCORER_VERSION,
    "reward": REWARD_VERSION,
}
FailureCategory = tuple[Literal["failure"], Failure]
AnswerCategory = (
    str | int | float | tuple[str, str | None, str | None] | FailureCategory
)


class Question(Record):
    question_id: Nonempty
    task: Task
    split: Split
    source: Source | Literal["db_qa"]
    cluster_id: Nonempty
    contact_label: ContactLabel | None = None
    db_qa_answer: AnswerSpec | None = None
    question_type: DbQaQuestionType | None = None

    @model_validator(mode="after")  # type: ignore[untyped-decorator]
    def check_target(self) -> Self:
        if self.task == "a1":
            if (
                self.contact_label is None
                or self.db_qa_answer is not None
                or self.question_type is not None
                or self.source == "db_qa"
            ):
                raise ValueError("A1 requires a contact label and an A1 source")
        elif (
            self.db_qa_answer is None
            or self.contact_label is not None
            or self.question_type is None
            or self.source != "db_qa"
        ):
            raise ValueError("DB QA requires a typed answer and question type")
        return self

    @property
    def key(self) -> QuestionKey:
        return self.task, self.question_id

    @classmethod
    def from_a1(cls, row: Example) -> Self:
        candidate = row.candidate
        if candidate.split == "test":
            raise ValueError("RL readiness accepts only train and val")
        return cls(
            question_id=candidate.candidate_id,
            task="a1",
            split=candidate.split,
            source=candidate.source,
            cluster_id=candidate.clip_id,
            contact_label=row.label,
        )

    @classmethod
    def from_db_qa(cls, row: QaRecord, *, question_id: str | None = None) -> Self:
        return cls(
            question_id=row.question_id if question_id is None else question_id,
            task="db_qa",
            split=row.split,
            source="db_qa",
            cluster_id=row.match_point_key,
            db_qa_answer=row.answer,
            question_type=row.question_type,
        )

    @cached_property
    def reward_target(self) -> RewardTarget:
        if self.contact_label is not None:
            return RewardTarget(
                self.question_id,
                "web_a1" if self.source == "web_annotation" else "meiji_a1_multicam",
                "contact_classification",
                contact_label=self.contact_label,
            )
        spec = self.db_qa_answer
        assert spec is not None and self.question_type is not None
        if spec.answer_type == "contact_a1":
            return RewardTarget(
                self.question_id,
                "db_qa",
                self.question_type,
                contact_label=ContactLabel.model_validate(spec.value),
            )
        return RewardTarget(
            self.question_id, "db_qa", self.question_type, db_qa_answer=spec
        )


@dataclass(frozen=True)
class CompletionGrade:
    category: AnswerCategory
    kind_category: str | FailureCategory | None
    failure: Failure | None
    exact_correct: bool
    kind_correct: bool | None
    subtype_correct: bool | None
    think_closed: bool
    syntax_failure: bool
    truncated: bool | None
    finish_reason: FinishReason | None
    token_count: int | None
    reward: RewardBreakdown | None


def _contact_category(label: ContactLabel) -> tuple[str, str | None, str | None]:
    return label.status, label.kind, label.subtype


def _prediction_failure(prediction: Prediction) -> Failure | None:
    if prediction.status == "parse_error":
        return "parse_error"
    if prediction.status == "invalid_label":
        return "invalid_label"
    return None


def _qa_grade(
    answer: str, spec: AnswerSpec
) -> tuple[bool, AnswerCategory | None, Failure | None]:
    if spec.answer_type == "contact_a1":
        prediction = parse_contact_answer(answer)
        if prediction.label is None:
            failure = _prediction_failure(prediction)
            assert failure is not None
            return False, None, failure
        correct, _, _, _ = score_answer(spec, prediction.label.model_dump_json())
        return correct, _contact_category(prediction.label), None

    correct, parse_error, _, parsed = score_answer(
        spec, answer, round_parsed_seconds=False
    )
    if parse_error:
        return False, None, "parse_error"
    if spec.answer_type == "seconds" and abs(parsed) < 2**50:
        # Larger finite floats are already multiples of 1/8.
        parsed = round(parsed * 8) / 8
    assert isinstance(parsed, (str, int, float))
    return correct, parsed, None


def grade_text(
    question: Question,
    text: str,
    *,
    truncated: bool | None,
    finish_reason: FinishReason | None = None,
    token_count: int | None = None,
) -> CompletionGrade:
    """Grade a thinking completion, including old samples with unknown finish state."""
    clean = text.replace("<|im_end|>", "").replace("<|endoftext|>", "")
    think_closed, _, answer = split_thinking_completion(clean, enable_thinking=True)
    failure: Failure | None = "think_unclosed"
    category: AnswerCategory | None = None
    kind_category: str | FailureCategory | None = None
    exact_correct = False
    reference = question.contact_label
    resolved = reference is not None and reference.status == "resolved"
    kind_correct: bool | None = False if resolved else None
    if think_closed and reference is not None:
        prediction = parse_contact_answer(answer)
        label = prediction.label
        failure = _prediction_failure(prediction)
        if label is not None:
            category = _contact_category(label)
            kind_category = label.kind or label.status
            exact_correct = label == reference
            if resolved:
                kind_correct = label.kind == reference.kind
    elif think_closed:
        assert question.db_qa_answer is not None
        exact_correct, category, failure = _qa_grade(answer, question.db_qa_answer)

    syntax_failure = failure in ("think_unclosed", "parse_error")
    if truncated:
        failure = "truncated"
    if failure is not None:
        failed_category: FailureCategory = ("failure", failure)
        category = failed_category
        if reference is not None:
            kind_category = failed_category
    assert category is not None
    reward = (
        score_completion(
            clean, question.reward_target, enable_thinking=True, truncated=truncated
        )
        if truncated is not None
        else None
    )
    return CompletionGrade(
        category=category,
        kind_category=kind_category,
        failure=failure,
        exact_correct=exact_correct,
        kind_correct=kind_correct,
        subtype_correct=exact_correct if resolved else None,
        think_closed=think_closed,
        syntax_failure=syntax_failure,
        truncated=truncated,
        finish_reason=finish_reason,
        token_count=token_count,
        reward=reward,
    )


def grade_completion(
    question: Question, completion: CompletionOutput
) -> CompletionGrade:
    return grade_text(
        question,
        completion.text,
        truncated=completion.truncated,
        finish_reason=completion.finish_reason,
        token_count=len(completion.token_ids),
    )
