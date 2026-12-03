"""One-factor edits of the aligned coarse contact hypotheses."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence, Set
from dataclasses import dataclass
from math import floor
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.analytics.events import StreamEvent
from src.tennis_scene.analytics.point_outcome.auto_point import replay_contacts
from src.tennis_scene.analytics.point_outcome.inputs import ObservationClip
from src.tennis_scene.ball_events.rules import EVENT_KINDS

from .contact_alignment import AlignedContact, Contact
from .inputs import CONTACT_TOLERANCE_FRAMES

EditAction = Literal["deleted", "added", "shifted", "outside_window", "collision"]
MAX_SHIFT_FRAMES = 5


@dataclass(frozen=True, slots=True)
class ContactEdit:
    action: EditAction
    original: Contact | None
    before: Contact | None
    after: Contact | None
    previously_supported: bool | None


@dataclass(frozen=True, slots=True)
class EditedContacts:
    selection: tuple[Contact, ...]
    edits: tuple[ContactEdit, ...]
    requested: int


def _count(size: int, fraction: float) -> int:
    if not 0 <= fraction <= 1:
        raise ValueError("Contact edit fractions must lie in [0, 1]")
    return floor(size * fraction + 0.5)


def _retained(rows: Sequence[AlignedContact]) -> tuple[Contact, ...]:
    return tuple(sorted(row.base for row in rows if row.selected_frame is not None))


def select_contact_deletions(
    clips: Mapping[int, Sequence[AlignedContact]],
    fraction: float,
    rng_for_clip: Callable[[int], np.random.Generator],
) -> dict[int, set[Contact]]:
    """Rank the stage population using the fixed per-clip E1 random streams."""
    ranked: list[tuple[int, int, Contact, Contact]] = []
    for ordinal, rows in sorted(clips.items()):
        ordered = sorted(rows, key=lambda row: row.base)
        # Independent priorities give one stage-wide permutation while retaining
        # the registered clip-specific SeedSequence and a shared order at all levels.
        priorities = rng_for_clip(ordinal).bit_generator.random_raw(len(ordered))
        ranked.extend(
            (int(priority), ordinal, row.base, row.original)
            for priority, row in zip(priorities, ordered, strict=True)
        )
    selected: dict[int, set[Contact]] = {ordinal: set() for ordinal in clips}
    for _, ordinal, _, original in sorted(ranked)[: _count(len(ranked), fraction)]:
        selected[ordinal].add(original)
    return selected


def delete_contacts(
    rows: Sequence[AlignedContact], removed: Set[Contact]
) -> EditedContacts:
    if removed - {row.original for row in rows}:
        raise ValueError("Contact deletion references a hypothesis outside the clip")
    kept, edits = [], []
    for row in rows:
        if row.original in removed:
            edits.append(
                ContactEdit(
                    "deleted",
                    row.original,
                    row.base,
                    None,
                    row.selected_frame is not None,
                )
            )
        else:
            kept.append(row)
    return EditedContacts(_retained(kept), tuple(edits), len(removed))


def add_contacts(
    rows: Sequence[AlignedContact],
    coverage: NDArray[np.bool_],
    fraction: float,
    rng: np.random.Generator,
) -> EditedContacts:
    available = coverage.copy()
    radius = CONTACT_TOLERANCE_FRAMES
    for row in rows:
        for frame in {row.original_frame, row.base[0]}:
            available[max(0, frame - radius) : frame + radius + 1] = False
    requested = _count(len(rows), fraction)
    frames = rng.permutation(np.flatnonzero(available))[:requested]
    added = tuple(
        (int(frame), EVENT_KINDS[kind])
        for frame, kind in zip(
            frames,
            rng.integers(len(EVENT_KINDS), size=len(frames)),
            strict=True,
        )
    )
    return EditedContacts(
        tuple(sorted((*_retained(rows), *added))),
        tuple(ContactEdit("added", None, None, contact, None) for contact in added),
        requested,
    )


def shift_contacts(
    rows: Sequence[AlignedContact],
    coverage: NDArray[np.bool_],
    magnitude: int,
    rng: np.random.Generator,
) -> EditedContacts:
    if not 1 <= magnitude <= MAX_SHIFT_FRAMES:
        raise ValueError("Contact shifts must fit the fixed five-frame window")
    ordered = sorted(rows, key=lambda row: row.base)
    occupied = {row.base for row in ordered}
    if len(occupied) != len(ordered):
        raise ValueError("Contact alignment produced duplicate editing keys")

    chosen = set(_retained(ordered))
    edits = []
    signs = rng.choice((-1, 1), size=len(ordered))
    for row, sign in zip(ordered, signs, strict=True):
        frame, kind = row.base
        target = (frame + int(sign) * magnitude, kind)
        left, right = frame - MAX_SHIFT_FRAMES, frame + MAX_SHIFT_FRAMES
        action: EditAction
        if left < 0 or right >= len(coverage) or not coverage[left : right + 1].all():
            action = "outside_window"
        elif target in occupied:
            action = "collision"
        else:
            action = "shifted"
            occupied.remove(row.base)
            occupied.add(target)
            chosen.discard(row.base)
            chosen.add(target)
        edits.append(
            ContactEdit(
                action, row.original, row.base, target, row.selected_frame is not None
            )
        )
    return EditedContacts(tuple(sorted(chosen)), tuple(edits), len(ordered))


def check_edited_contacts(
    observed: ObservationClip,
    edited: EditedContacts,
) -> tuple[tuple[Contact, ...], tuple[StreamEvent, ...]]:
    """Check exact edited times and retain rejection evidence for the edit ledger."""
    ordered = sorted(edited.selection)
    checked = replay_contacts(observed, ordered).events
    kept = tuple(
        contact
        for contact, row in zip(ordered, checked, strict=True)
        if row.statistical_eligible
    )
    return kept, checked
