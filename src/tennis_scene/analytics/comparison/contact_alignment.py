"""Align coarse hypotheses to one-to-one V3 observation support."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Literal

from src.tennis_scene.analytics.point_outcome.auto_point import replay_contacts
from src.tennis_scene.analytics.point_outcome.inputs import ObservationClip, digest_json
from src.tennis_scene.ball_events.rules import EVENT_KINDS, EventKind

from .inputs import CONTACT_TOLERANCE_FRAMES

Contact = tuple[int, EventKind]
HoldReason = Literal["no_observed_support", "support_already_assigned"]


@dataclass(frozen=True, slots=True)
class AlignedContact:
    original_frame: int
    kind: EventKind
    selected_frame: int | None
    hold_reason: HoldReason | None
    evidence_sha256: str

    @property
    def original(self) -> Contact:
        return self.original_frame, self.kind

    @property
    def base(self) -> Contact:
        frame = (
            self.original_frame if self.selected_frame is None else self.selected_frame
        )
        return frame, self.kind

    @property
    def offset_frames(self) -> int | None:
        if self.selected_frame is None:
            return None
        return self.selected_frame - self.original_frame


def align_contact_hypotheses(
    observed: ObservationClip,
    hypotheses: Sequence[Contact],
) -> tuple[AlignedContact, ...]:
    """Choose observed support for already adopted and covered coarse hypotheses."""
    if len(set(hypotheses)) != len(hypotheses) or any(
        type(frame) is not int
        or not 0 <= frame < observed.frames
        or kind not in EVENT_KINDS
        for frame, kind in hypotheses
    ):
        raise ValueError(
            "Contact alignment requires unique in-clip frame and kind pairs"
        )
    if not hypotheses:
        return ()

    radius = CONTACT_TOLERANCE_FRAMES
    windows = {
        (frame, kind): tuple(
            (candidate, kind)
            for candidate in range(
                max(0, frame - radius),
                min(observed.frames, frame + radius + 1),
            )
        )
        for frame, kind in sorted(hypotheses)
    }
    requested = sorted({contact for window in windows.values() for contact in window})
    stream = replay_contacts(observed, requested)
    checked = dict(zip(requested, stream.events, strict=True))
    supported = {
        original: tuple(
            candidate for candidate in window if checked[candidate].statistical_eligible
        )
        for original, window in windows.items()
    }
    ranked = sorted(
        (abs(target - frame), frame, kind, target)
        for (frame, kind), candidates in supported.items()
        for target, _ in candidates
    )
    assigned: dict[Contact, int] = {}
    used: set[Contact] = set()
    for _, frame, kind, candidate_frame in ranked:
        original, candidate = (frame, kind), (candidate_frame, kind)
        if original not in assigned and candidate not in used:
            assigned[original] = candidate_frame
            used.add(candidate)

    result = []
    for original, window in windows.items():
        frame, kind = original
        target = assigned.get(original)
        reason: HoldReason | None = None
        if target is None:
            reason = (
                "support_already_assigned"
                if supported[original]
                else "no_observed_support"
            )
            evidence = [asdict(checked[key]) for key in window]
        else:
            evidence = [asdict(checked[target, kind])]
        result.append(
            AlignedContact(
                frame,
                kind,
                target,
                reason,
                digest_json(
                    {
                        "observation_sha256": observed.observation_sha256,
                        "candidates": evidence,
                    }
                ),
            )
        )
    return tuple(result)
