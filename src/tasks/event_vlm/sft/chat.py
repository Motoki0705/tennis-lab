"""Model-independent SFT examples and the prompt derived from their input plan."""

from __future__ import annotations

import json
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal, Self

from pydantic import model_validator

from src.tasks.event_vlm.camera_layout import (
    VideoLayout,
    describe_camera_layout,
    layout_for_camera_count,
    video_item_count,
)
from src.tasks.event_vlm.inputs import (
    InputPlan,
    InputSettings,
    derive_input,
    validate_teacher,
)
from src.tasks.event_vlm.schema import (
    Candidate,
    ContactLabel,
    Record,
    Teacher,
    Window,
    require_training_split,
)
from src.tasks.event_vlm.teacher.planning import PILOT_SHARED, target_for
from src.tennis_scene.ball_event_labels import (
    EVENT_CLASSES_V4,
    EVENT_SUBTYPES_BY_KIND_V4,
    EVENT_SUBTYPES_V4,
)

Variant = Literal["a1", "a2"]
Sport = Literal["soft_tennis", "tennis"]
LabelSource = Literal["v4", "web_annotation", "pilot_audit", "unresolved"]
WEB_SETTINGS = InputSettings(
    before_s=1.0, after_s=1.0, sample_fps=(8, 1), camera_ids=("cam0",), size=(640, 360)
)

_LABELS = ". ".join(
    f"{kind} allows " + ", ".join(EVENT_SUBTYPES_V4[index] for index in indices)
    for kind, indices in zip(EVENT_CLASSES_V4, EVENT_SUBTYPES_BY_KIND_V4, strict=True)
)


def label_record(
    candidate: Candidate, teacher: Teacher | None
) -> tuple[ContactLabel, LabelSource, str | None]:
    reference = target_for(candidate)
    if reference.status == "resolved":
        source: LabelSource = (
            "web_annotation" if candidate.source == "web_annotation" else "v4"
        )
        return ContactLabel.model_validate(reference.label()), source, None
    if teacher is not None and teacher.status == "no_event":
        return ContactLabel(status="no_event"), "pilot_audit", None
    reason = (
        "no_event_not_verified"
        if reference.status == "no_event"
        else reference.exclusion
    )
    return ContactLabel(status="unresolved"), "unresolved", reason


class Example(Record):
    schema_version: Literal["event_vlm.sft_example.v1"] = "event_vlm.sft_example.v1"
    sport: Sport
    candidate: Candidate
    window: Window
    label: ContactLabel
    label_source: LabelSource
    unresolved_reason: str | None = None
    label_disputed: bool = False
    teacher: Teacher | None = None

    @model_validator(mode="after")  # type: ignore[untyped-decorator]
    def consistent(self) -> Self:
        candidate, teacher = self.candidate, self.teacher
        self.window.require_candidate(candidate)
        web = candidate.source == "web_annotation"
        if self.sport != ("tennis" if web else "soft_tennis"):
            raise ValueError("Sport disagrees with the candidate source")
        if teacher is not None:
            require_training_split(candidate.split)
            if web or teacher.status == "unresolved":
                raise ValueError("This release accepts only audited V4 pilot decisions")
            validate_teacher(
                teacher,
                candidate,
                derive_input(self.window, PILOT_SHARED),
                for_training=True,
            )
        if (self.label, self.label_source, self.unresolved_reason) != label_record(
            candidate, teacher
        ):
            raise ValueError("The label disagrees with its published reference")
        return self


def make_example(
    candidate: Candidate,
    window: Window,
    teacher: Teacher | None = None,
    *,
    label_disputed: bool = False,
) -> Example:
    label, source, reason = label_record(candidate, teacher)
    return Example(
        sport="tennis" if candidate.source == "web_annotation" else "soft_tennis",
        candidate=candidate,
        window=window,
        label=label,
        label_source=source,
        unresolved_reason=reason,
        label_disputed=label_disputed,
        teacher=teacher,
    )


@dataclass(frozen=True)
class Chat:
    plan: InputPlan
    question: str
    assistant_text: str | None
    layout: VideoLayout = "separate"

    @property
    def video_count(self) -> int:
        count: int = video_item_count(len(self.plan.views), self.layout)
        return count

    def messages(self) -> list[dict[str, Any]]:
        return [
            {
                "role": "user",
                "content": [
                    *({"type": "video"} for _ in range(self.video_count)),
                    {"type": "text", "text": self.question},
                ],
            }
        ]


def contact_question(
    sport: Sport,
    seconds: Fraction,
    target_index: int,
    frame_count: int,
    camera_ids: tuple[str, ...],
    layout: VideoLayout,
) -> str:
    name = "soft tennis" if sport == "soft_tennis" else "tennis"
    return " ".join(
        [
            f"Classify the contact in this {name} clip at {float(seconds):.6f} s "
            f"from the first displayed frame (sample {target_index + 1} of {frame_count}).",
            describe_camera_layout(camera_ids, layout),
            f"{_LABELS}.",
            "Return JSON with status, kind, and subtype. Use status resolved for a "
            "classified contact, no_event for absence of contact, or unresolved "
            "when the evidence is insufficient. For no_event and unresolved, use "
            "null kind and subtype.",
        ]
    )


def prepare_chat(
    example: Example,
    variant: Variant,
    *,
    for_training: bool,
    show_upstream_kind: bool = False,
    settings: InputSettings | None = None,
    layout: VideoLayout | None = None,
) -> Chat:
    if variant not in ("a1", "a2"):
        raise ValueError(f"Unsupported SFT variant: {variant}")
    candidate = example.candidate
    if for_training:
        require_training_split(candidate.split)
    if settings is None:
        settings = WEB_SETTINGS if example.sport == "tennis" else PILOT_SHARED
    if settings.context != "shared":
        raise ValueError("VLM chats require shared input settings")
    resolved_layout = (
        layout_for_camera_count(len(settings.camera_ids)) if layout is None else layout
    )
    video_item_count(len(settings.camera_ids), resolved_layout)
    plan = derive_input(example.window, settings)
    target_index = plan.source_frames.index(example.window.target_frame)
    seconds = -plan.relative_time(plan.source_frames[0])
    question = [
        contact_question(
            example.sport,
            seconds,
            target_index,
            len(plan.source_frames),
            settings.camera_ids,
            resolved_layout,
        )
    ]
    if show_upstream_kind and candidate.upstream is not None:
        question.append(f"The upstream detector proposed {candidate.upstream.kind}.")
    if variant == "a2":
        question.append(
            "Include observations with view IDs and relative times, temporal_order "
            "and evidence as observation IDs, and a rationale grounded in the frames. "
            "Use the target as time zero in the observations."
        )
    assistant_text = None
    if for_training:
        answer: dict[str, Any] = {}
        if variant == "a2":
            teacher = example.teacher
            if teacher is None:
                raise ValueError("A2 requires an adopted pilot teacher")
            validate_teacher(teacher, candidate, plan, for_training=True)
            answer = teacher.model_dump(
                mode="json",
                include={"observations", "temporal_order", "evidence", "rationale"},
            )
        answer.update(example.label.model_dump(mode="json"))
        assistant_text = json.dumps(answer, ensure_ascii=False, separators=(",", ":"))
    return Chat(plan, " ".join(question), assistant_text, layout=resolved_layout)
