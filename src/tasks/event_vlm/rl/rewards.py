"""Unified verifiable hierarchical rewards for A1 contact classification and DB QA."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Literal

from pydantic import ValidationError

from src.tasks.event_vlm.contact_tool import (
    THINK_END,
    ContactToolError,
    parse_contact_tool,
)
from src.tasks.event_vlm.db_qa.schema import AnswerSpec
from src.tasks.event_vlm.db_qa.scoring import score_answer
from src.tasks.event_vlm.schema import ContactLabel

THINK_OPEN = "<think>"
MIN_REASONING_CHARS = 16
EMPTY_THINK_DISCOUNT = 0.05


@dataclass(frozen=True)
class RewardTarget:
    """Ground-truth target attached to a prepared RL prompt."""

    example_id: str
    source_kind: Literal["web_a1", "meiji_a1_multicam", "db_qa"]
    question_type: str
    contact_label: ContactLabel | None = None
    db_qa_answer: AnswerSpec | None = None

    def __post_init__(self) -> None:
        if (self.contact_label is None) == (self.db_qa_answer is None):
            raise ValueError(
                f"RewardTarget {self.example_id!r} must set exactly one of "
                "contact_label or db_qa_answer"
            )
        if (
            self.db_qa_answer is not None
            and self.db_qa_answer.answer_type == "contact_a1"
        ):
            raise ValueError(
                f"RewardTarget {self.example_id!r} must represent contact_a1 via contact_label"
            )


@dataclass(frozen=True)
class RewardBreakdown:
    """Deterministic reward and diagnostic flags for one rollout completion."""

    reward: float
    think_closed: bool
    has_reasoning: bool
    format_valid: bool
    label_valid: bool
    kind_correct: bool | None
    exact_correct: bool
    truncated: bool
    reasoning_chars: int


def split_thinking_completion(
    completion_text: str,
    *,
    enable_thinking: bool,
) -> tuple[bool, str, str]:
    """Split a completion generated after `<think>\\n` into (think_ok, reasoning, answer)."""
    if not enable_thinking:
        return True, "", completion_text.strip()
    if THINK_OPEN in completion_text:
        return False, "", ""
    if completion_text.count(THINK_END) != 1:
        return False, "", ""
    reasoning, answer = completion_text.split(THINK_END, 1)
    return True, reasoning.strip(), answer.strip()


def _apply_thinking_discount(
    reward: float,
    *,
    enable_thinking: bool,
    has_reasoning: bool,
) -> float:
    if enable_thinking and not has_reasoning:
        return max(0.0, reward - EMPTY_THINK_DISCOUNT)
    return reward


def _score_contact_answer(
    answer_text: str,
    expected: ContactLabel,
    *,
    enable_thinking: bool,
    think_closed: bool,
    has_reasoning: bool,
    reasoning_chars: int,
) -> RewardBreakdown:
    # Require clean XML without stray prose outside the tool call.
    if not (
        answer_text.startswith("<tool_call>") and answer_text.endswith("</tool_call>")
    ):
        base = 0.02 if (enable_thinking and think_closed and has_reasoning) else 0.0
        return RewardBreakdown(
            reward=base,
            think_closed=think_closed,
            has_reasoning=has_reasoning,
            format_valid=False,
            label_valid=False,
            kind_correct=False if expected.status == "resolved" else None,
            exact_correct=False,
            truncated=False,
            reasoning_chars=reasoning_chars,
        )
    try:
        payload_json = parse_contact_tool(answer_text)
    except ContactToolError:
        base = 0.02 if (enable_thinking and think_closed and has_reasoning) else 0.0
        return RewardBreakdown(
            reward=base,
            think_closed=think_closed,
            has_reasoning=has_reasoning,
            format_valid=False,
            label_valid=False,
            kind_correct=False if expected.status == "resolved" else None,
            exact_correct=False,
            truncated=False,
            reasoning_chars=reasoning_chars,
        )

    try:
        predicted = ContactLabel.model_validate(json.loads(payload_json))
    except (ValidationError, json.JSONDecodeError, ValueError):
        reward = _apply_thinking_discount(
            0.05, enable_thinking=enable_thinking, has_reasoning=has_reasoning
        )
        return RewardBreakdown(
            reward=reward,
            think_closed=think_closed,
            has_reasoning=has_reasoning,
            format_valid=True,
            label_valid=False,
            kind_correct=False if expected.status == "resolved" else None,
            exact_correct=False,
            truncated=False,
            reasoning_chars=reasoning_chars,
        )

    # Valid XML (0.05) + valid ContactLabel schema (0.10) = 0.15
    reward = 0.15
    kind_correct: bool | None = None
    exact_correct = False
    if expected.status == "resolved":
        kind_correct = False
        if predicted.status == "resolved":
            reward += 0.10
            if predicted.kind == expected.kind:
                reward += 0.25
                kind_correct = True
                if predicted.subtype == expected.subtype:
                    reward += 0.50
                    exact_correct = True
    else:
        if predicted.status == expected.status:
            reward += 0.85
            exact_correct = True
        elif predicted.status in ("unresolved", "no_event"):
            reward += 0.25

    reward = _apply_thinking_discount(
        reward, enable_thinking=enable_thinking, has_reasoning=has_reasoning
    )
    return RewardBreakdown(
        reward=round(reward, 6),
        think_closed=think_closed,
        has_reasoning=has_reasoning,
        format_valid=True,
        label_valid=True,
        kind_correct=kind_correct,
        exact_correct=exact_correct,
        truncated=False,
        reasoning_chars=reasoning_chars,
    )


def _score_db_qa_answer(
    answer_text: str,
    spec: AnswerSpec,
    *,
    enable_thinking: bool,
    think_closed: bool,
    has_reasoning: bool,
    reasoning_chars: int,
) -> RewardBreakdown:
    correct, parse_error, abs_error, _parsed = score_answer(spec, answer_text)
    if parse_error:
        base = 0.02 if (enable_thinking and think_closed and has_reasoning) else 0.0
        return RewardBreakdown(
            reward=base,
            think_closed=think_closed,
            has_reasoning=has_reasoning,
            format_valid=False,
            label_valid=False,
            kind_correct=None,
            exact_correct=False,
            truncated=False,
            reasoning_chars=reasoning_chars,
        )

    # Valid type / allowed enum value = 0.15
    reward = 0.15
    if correct:
        reward += 0.85
    elif spec.answer_type == "integer" and abs_error is not None:
        if abs_error <= 1.0 + 1e-9:
            reward += 0.35
        elif abs_error <= 2.0 + 1e-9:
            reward += 0.15
    elif spec.answer_type == "seconds" and abs_error is not None:
        tol = float(spec.tolerance or 0.125)
        if abs_error <= 2.0:
            excess = max(0.0, abs_error - tol)
            scale = max(tol, 0.25)
            reward += 0.50 * math.exp(-excess / scale)

    reward = _apply_thinking_discount(
        reward, enable_thinking=enable_thinking, has_reasoning=has_reasoning
    )
    return RewardBreakdown(
        reward=round(reward, 6),
        think_closed=think_closed,
        has_reasoning=has_reasoning,
        format_valid=True,
        label_valid=True,
        kind_correct=None,
        exact_correct=correct,
        truncated=False,
        reasoning_chars=reasoning_chars,
    )


def score_completion(
    completion_text: str,
    target: RewardTarget,
    *,
    enable_thinking: bool,
    truncated: bool,
) -> RewardBreakdown:
    """Compute the deterministic verifiable reward in [0.0, 1.0]."""
    if truncated:
        return RewardBreakdown(
            reward=0.0,
            think_closed=False,
            has_reasoning=False,
            format_valid=False,
            label_valid=False,
            kind_correct=False
            if (
                target.contact_label is not None
                and target.contact_label.status == "resolved"
            )
            else None,
            exact_correct=False,
            truncated=True,
            reasoning_chars=0,
        )

    think_ok, reasoning, answer = split_thinking_completion(
        completion_text, enable_thinking=enable_thinking
    )
    reasoning_chars = len(reasoning)
    has_reasoning = (not enable_thinking) or (reasoning_chars >= MIN_REASONING_CHARS)
    if not think_ok:
        return RewardBreakdown(
            reward=0.0,
            think_closed=False,
            has_reasoning=False,
            format_valid=False,
            label_valid=False,
            kind_correct=False
            if (
                target.contact_label is not None
                and target.contact_label.status == "resolved"
            )
            else None,
            exact_correct=False,
            truncated=False,
            reasoning_chars=0,
        )

    if target.contact_label is not None:
        return _score_contact_answer(
            answer,
            target.contact_label,
            enable_thinking=enable_thinking,
            think_closed=think_ok,
            has_reasoning=has_reasoning,
            reasoning_chars=reasoning_chars,
        )

    assert target.db_qa_answer is not None
    return _score_db_qa_answer(
        answer,
        target.db_qa_answer,
        enable_thinking=enable_thinking,
        think_closed=think_ok,
        has_reasoning=has_reasoning,
        reasoning_chars=reasoning_chars,
    )
