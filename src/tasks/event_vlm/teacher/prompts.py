"""Bound the information given to each independent visual task."""

from __future__ import annotations

import json
from typing import Any, Literal

from src.tasks.event_vlm.inputs import InputPlan
from src.tasks.event_vlm.schema import Candidate, ContactDecision, Nonempty, Record

from .planning import Target

Stage = Literal["blind", "adjudicate", "conditioned", "audit", "repair", "reaudit"]

_RULES = """Interpret a tennis contact candidate at the orange TARGET row. Cameras on the same row are synchronized.
Classify the target time. Use other times to establish the sequence and distinguish nearby contacts.
Use these V4 decisions:
- shot/serve_overhead: point-opening delivery with a toss and an overhead or above-shoulder strike.
- shot/serve_underhand: point-opening delivery with a low, upward strike.
- shot/groundstroke_forehand or groundstroke_backhand: contact after the incoming ball bounces, distinguished by the hitting side and swing.
- shot/volley_forehand or volley_backhand: contact before the incoming ball bounces, with an identifiable forehand or backhand.
- shot/volley_center: central block volley with visible evidence of the centered action.
- shot/smash: overhead strike of an incoming high ball during a rally.
- bounce/bounce: an in-point court bounce or the receiving-side first bounce following a confirmed service let.
- net/net_fault: net contact that ends play. net/net_in: rally net contact followed by the ball crossing to the opposing court. net/service_let: a serve touches the net and crosses, with a subsequent serve replay.
- unknown/unknown: a confirmed in-point contact whose broad type cannot be determined.
- no_event (null labels): positive visual evidence that the target is not a contact. Use unresolved (null labels) for an inconclusive target, subtype, or point boundary.
V4 excludes ball handling before the serve, return or retrieval after a fault or point end, and a bounce on the hitter's side after a net fault.
A ball can be blurred or too small to identify. Identify which contact or motion is directly visible and which is inferred."""

_GENERATE = """Use the shared sheets as the sole source of visual claims. Write concise observations in English. Each observation must give a distinct ID, the printed camera ID and original frame number of a shared image, and a specific visible detail at that frame.
List every observation ID once in temporal_order, sorted by increasing frame. Put the IDs that distinguish the decision in evidence. Explain the inference and visible uncertainty in rationale. Avoid assertions of exact ball contact, side, or bounce from player pose alone. If evidence is insufficient, return unresolved and explain what is missing."""


class VisibleObservation(Record):
    observation_id: Nonempty
    camera_id: Nonempty
    source_frame: int
    text: Nonempty


class Draft(ContactDecision):
    kind: Nonempty | None
    subtype: Nonempty | None
    observations: tuple[VisibleObservation, ...]
    temporal_order: tuple[Nonempty, ...]
    evidence: tuple[Nonempty, ...]


class Adjudication(Record):
    verdict: Literal["confirm", "label_issue", "exclude"]
    reason: Nonempty


class Audit(Record):
    verdict: Literal["pass", "fail"]
    reason: Nonempty
    issues: tuple[
        Literal[
            "observation",
            "unsupported",
            "temporal",
            "illegal",
            "uncertainty",
            "decision",
        ],
        ...,
    ]

    def model_post_init(self, context: Any) -> None:
        if (self.verdict == "pass") != (not self.issues):
            raise ValueError("An audit passes exactly when its issue list is empty")


def _shared(plan: InputPlan, pages: int) -> str:
    return (
        f"The first {pages} attached image(s) are the shared sheets in temporal order. "
        f"TARGET is f{plan.window.target_frame}. "
        f"Shared cameras: {', '.join(plan.settings.camera_ids)}. "
        f"Shared source frames: {', '.join(map(str, plan.source_frames))}."
    )


def generate_prompt(
    plan: InputPlan,
    pages: int,
    *,
    expected: Target | None = None,
    previous: Draft | None = None,
    audit: Audit | None = None,
) -> str:
    parts = [_RULES, _shared(plan, pages), _GENERATE]
    if expected is not None:
        parts.append(
            f"Independently checked expected decision: {json.dumps(expected.label())}. "
            "Use it for the classification only if you can support it on the shared sheets."
        )
    if previous is not None and audit is not None:
        parts.extend(
            [
                "Produce a fresh interpretation and address the independent audit feedback.",
                f"Previous draft: {previous.model_dump_json()}",
                f"Audit feedback: {audit.model_dump_json()}",
            ]
        )
    return "\n\n".join(parts)


def adjudication_prompt(
    candidate: Candidate, expected: Target, shared: InputPlan, pages: int
) -> str:
    detail = {
        "expected": expected.label(),
        "contract_exclusion": expected.exclusion,
        "annotation": (
            candidate.ground_truth.model_dump(mode="json")
            if candidate.ground_truth
            else None
        ),
        "candidate_match": candidate.match,
        "annotation_coverage": candidate.annotation_coverage,
        "nearby_annotations": candidate.nearby_gt_event_ids,
        "nearby_excluded_contacts": [
            contact.model_dump(mode="json")
            for contact in candidate.nearby_excluded_contacts
        ],
    }
    return "\n\n".join(
        [
            _RULES,
            _shared(shared, pages),
            "The remaining attachments cover the longer window from all saved cameras. "
            "Review the annotation and the target independently using both sets.",
            json.dumps(detail),
            "Return confirm only when the expected resolved or no_event decision is "
            "consistent with the longer context and the shared sheets can substantiate it. "
            "Return label_issue when visible evidence suggests a V4 annotation error "
            "or shows an in-point contact missing from a confirmed covered negative. "
            "Return exclude for a contract exclusion or insufficient shared evidence. "
            "Give concrete camera/frame references in the reason and explain any "
            "difference between the two visual contexts.",
        ]
    )


def audit_prompt(plan: InputPlan, pages: int, draft: Draft) -> str:
    return "\n\n".join(
        [
            _RULES,
            _shared(plan, pages),
            "Independently audit the draft below against the shared sheets before "
            "passing it. Check each asserted observation for visual accuracy, claims "
            "about unseen details, chronology, legality of the label pair, and "
            "treatment of ambiguity. Check whether the cited evidence and rationale "
            "actually distinguish the stated decision. Pass only on sufficient visual "
            "evidence with all checks satisfied. On failure, classify the issues and "
            "explain what is wrong or missing using camera/frame references.",
            draft.model_dump_json(),
        ]
    )
