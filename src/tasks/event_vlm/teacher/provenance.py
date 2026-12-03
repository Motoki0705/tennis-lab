"""Bind the released teacher to its archived generation and audit responses."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from typing import Any

from src.tasks.event_vlm.inputs import ROWS_PER_SHEET, InputPlan, validate_teacher
from src.tasks.event_vlm.schema import Candidate, Observation, Teacher

from .codex import Attempt
from .planning import digest, target_for
from .prompts import Audit, Draft, Stage, audit_prompt, generate_prompt


def completed_attempt_sha256(attempts: Iterable[Attempt]) -> str:
    """Hash stable session identity and content, independent of timing recovery."""
    fields = (
        "attempt_id",
        "candidate_id",
        "stage",
        "session_id",
        "prompt_sha256",
        "response_sha256",
        "usage",
    )
    rows = [
        attempt.model_dump(mode="json", include=set(fields))
        for attempt in sorted(attempts, key=lambda value: value.attempt_id)
        if attempt.response_sha256 is not None
    ]
    return digest(json.dumps(rows, sort_keys=True, separators=(",", ":")))


def response_ref(attempt: Attempt) -> dict[str, str]:
    if attempt.response_sha256 is None:
        raise ValueError(f"Attempt lacks a completed response: {attempt.attempt_id}")
    return {
        "attempt_id": attempt.attempt_id,
        "response_sha256": attempt.response_sha256,
    }


def teacher_from_draft(
    candidate: Candidate,
    plan: InputPlan,
    draft: Draft,
    attempt: Attempt,
    model: str,
    *,
    conditioned: bool,
    revision: Teacher | None = None,
) -> Teacher:
    if (
        attempt.usage is None
        or attempt.finished_at is None
        or attempt.elapsed_s is None
    ):
        raise ValueError(f"Incomplete generation receipt: {attempt.attempt_id}")
    observations = tuple(
        Observation(
            observation_id=item.observation_id,
            camera_id=item.camera_id,
            relative_frame=item.source_frame - plan.window.target_frame,
            relative_time_s=float(plan.relative_time(item.source_frame)),
            text=item.text,
        )
        for item in draft.observations
    )
    teacher = Teacher(
        status=draft.status,
        kind=draft.kind,
        subtype=draft.subtype,
        rationale=draft.rationale,
        observations=observations,
        temporal_order=draft.temporal_order,
        evidence=draft.evidence,
        candidate_id=candidate.candidate_id,
        split=candidate.split,
        teacher_model=model,
        teacher_model_version="unreported",
        prompt_sha256=attempt.prompt_sha256,
        input_sha256=plan.sha256,
        generated_at=attempt.finished_at,
        input_tokens=attempt.usage.input_tokens,
        output_tokens=attempt.usage.output_tokens,
        elapsed_s=attempt.elapsed_s,
        label_source="score_clip_fp"
        if target_for(candidate).status == "no_event"
        else "v4",
        label_conditioned=conditioned,
        audit_status="pending",
        revision_of_sha256=digest(revision.model_dump_json()) if revision else None,
    )
    validate_teacher(teacher, candidate, plan)
    return teacher


def accept_teacher(teacher: Teacher, audit: Audit) -> Teacher:
    if audit.verdict != "pass":
        raise ValueError("Teacher acceptance requires a passing independent audit")
    accepted: Teacher = Teacher.model_validate(
        {
            **teacher.model_dump(),
            "audit_status": "accepted",
            "audit_reason": audit.reason,
        }
    )
    return accepted


def adoption_stages(row: dict[str, Any]) -> tuple[Stage, Stage, Stage]:
    initial: Stage = "blind" if row["blind_agrees"] else "conditioned"
    return (
        (initial, "repair", "reaudit")
        if row["repair"] is not None
        else (initial, initial, "audit")
    )


def adoption_refs(
    row: dict[str, Any],
    attempts: Mapping[tuple[str, Stage], Attempt],
) -> dict[str, dict[str, str]]:
    key = row["candidate_id"]
    _, generation, audit = adoption_stages(row)
    return {
        "generation": response_ref(attempts[key, generation]),
        "audit": response_ref(attempts[key, audit]),
    }


def verify_adoption(
    teacher: Teacher,
    candidate: Candidate,
    plan: InputPlan,
    row: dict[str, Any],
    attempts: Mapping[tuple[str, Stage], Attempt],
    responses: Mapping[str, str],
    model: str,
) -> None:
    key = candidate.candidate_id
    initial_stage, generation_stage, audit_stage = adoption_stages(row)
    if row["accepted_provenance"] != adoption_refs(row, attempts):
        raise ValueError(
            f"Teacher attempt references disagree with the archived stages: {key}"
        )
    expected = target_for(candidate)
    conditioned = initial_stage == "conditioned"
    pages = (len(plan.source_frames) + ROWS_PER_SHEET - 1) // ROWS_PER_SHEET
    label = expected if conditioned else None

    def draft_from(stage: Stage, prompt: str) -> tuple[Draft, Attempt]:
        attempt = attempts[key, stage]
        if attempt.prompt_sha256 != digest(prompt):
            raise ValueError(
                f"Generation prompt differs from its archived inputs: {key}/{stage}"
            )
        return Draft.model_validate_json(responses[attempt.attempt_id]), attempt

    def audit_from(stage: Stage, draft: Draft) -> Audit:
        attempt = attempts[key, stage]
        if attempt.prompt_sha256 != digest(audit_prompt(plan, pages, draft)):
            raise ValueError(
                f"Audit prompt does not match the generated draft: {key}/{stage}"
            )
        audit = Audit.model_validate_json(responses[attempt.attempt_id])
        if audit.model_dump(mode="json") != row[stage]:
            raise ValueError(
                f"Audit decision differs from its archived response: {key}/{stage}"
            )
        return audit

    draft, attempt = draft_from(
        initial_stage, generate_prompt(plan, pages, expected=label)
    )
    initial = teacher_from_draft(
        candidate, plan, draft, attempt, model, conditioned=conditioned
    )
    if initial.model_dump(mode="json") != row["initial"]:
        raise ValueError(f"Initial teacher differs from its archived generation: {key}")
    pending = initial
    audit = audit_from("audit", draft)
    if generation_stage == "repair":
        if audit.verdict != "fail":
            raise ValueError(f"Revised teacher lacks a failed initial audit: {key}")
        draft, attempt = draft_from(
            "repair",
            generate_prompt(plan, pages, expected=label, previous=draft, audit=audit),
        )
        if draft.model_dump(mode="json") != row["repair"]:
            raise ValueError(f"Revised draft differs from its archived response: {key}")
        pending = teacher_from_draft(
            candidate,
            plan,
            draft,
            attempt,
            model,
            conditioned=conditioned,
            revision=initial,
        )
        audit = audit_from(audit_stage, draft)
    if teacher != accept_teacher(pending, audit):
        raise ValueError(
            f"Released teacher differs from the audited response or provenance: {key}"
        )
