"""Replay the C23 B5 and E4 conditions using the frozen Meiji observations."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.analytics.comparison.contact_alignment import (
    AlignedContact,
    Contact,
    align_contact_hypotheses,
)
from src.tennis_scene.analytics.comparison.contact_edits import (
    check_edited_contacts,
    delete_contacts,
    shift_contacts,
)
from src.tennis_scene.analytics.geometry import BallTrajectory
from src.tennis_scene.analytics.ingest.v4_reader import V4Clip, V4Event
from src.tennis_scene.analytics.player_observations.candidates import (
    build_observations_from_windows,
)
from src.tennis_scene.analytics.player_observations.inputs import FrozenInputs
from src.tennis_scene.analytics.point_outcome.contact_timing import ContactProposal
from src.tennis_scene.analytics.point_outcome.inputs import (
    ObservationClip,
    digest_json,
    read_unlabeled_observations,
)
from src.tennis_scene.analytics.point_outcome.sequence.meiji import (
    V6_MANIFEST,
    MeijiObservations,
)
from src.tennis_scene.analytics.point_outcome.sequence.observations import (
    annotation_events,
)
from src.tennis_scene.ball_events.rules import EVENT_KINDS, EventKind
from src.tennis_scene.evaluation.ball3d.coverage import BallSamples
from src.tennis_scene.evaluation.ball3d.degradation import uniform_missing
from src.utils.inference_benchmark_inputs import read_pinned_json

SEEDS = (42, 43, 44)
LEVELS = {"B5": (0.001, 0.0025), "E4": (1, 2)}
Axis = Literal["B-control", "E-control", "B5", "E4"]


@dataclass(frozen=True, slots=True)
class Condition:
    axis: Axis
    strength: float = 0
    seed: int | None = None

    @property
    def label(self) -> str:
        if self.seed is None:
            return self.axis
        return f"{self.axis}-{self.strength:g}-s{self.seed}"

    @property
    def control(self) -> str:
        return "B-control" if self.axis.startswith("B") else "E-control"

    def rng(self, ordinal: int) -> np.random.Generator:
        # C22 assigned B5 and E4 the fourth and seventh stream IDs.
        if self.seed is None or self.axis not in ("B5", "E4"):
            raise ValueError("Only B5 and E4 draw random edits")
        axis = 4 if self.axis == "B5" else 7
        return np.random.Generator(
            np.random.PCG64(np.random.SeedSequence([self.seed, ordinal, axis, 0]))
        )


CONTROL = Condition("B-control")
E_CONTROL = Condition("E-control")
DEGRADED = tuple(
    Condition(axis, level, seed)
    for axis in ("B5", "E4")
    for level in LEVELS[axis]
    for seed in SEEDS
)
CONDITIONS = (CONTROL, E_CONTROL, *DEGRADED)
Row = dict[str, Any]


@dataclass(frozen=True, slots=True)
class EditedObservations:
    observed: MeijiObservations
    edits: dict[str, Row]


def _array_sha256(array: NDArray[Any]) -> str:
    storage = BytesIO()
    np.save(storage, array, allow_pickle=False)
    return sha256(storage.getvalue()).hexdigest()


def edit_ball(
    track: BallTrajectory, case: Condition, ordinal: int
) -> tuple[BallTrajectory, Row]:
    samples = BallSamples(track.positions, track.valid, track.valid)
    changed = uniform_missing(samples, case.strength, case.rng(ordinal))
    edited = BallTrajectory(
        changed.positions, changed.available, track.fps, track.event_coverage
    )
    edited.positions.flags.writeable = False
    edited.valid.flags.writeable = False
    return edited, {
        "valid_before": int(track.valid.sum()),
        "valid_after": int(edited.valid.sum()),
        "lost_frames": int((track.valid & ~edited.valid).sum()),
        "gained_frames": int((~track.valid & edited.valid).sum()),
        "ball_sha256": _array_sha256(edited.positions),
        "valid_sha256": _array_sha256(edited.valid),
    }


def covered_contacts(clip: V4Clip) -> dict[Contact, V4Event]:
    rows = [
        ((event.frame, cast(EventKind, event.kind)), event)
        for event in clip.events
        if event.adopted_in_v4
        and event.kind in EVENT_KINDS
        and clip.coverage[event.frame]
    ]
    contacts = dict(rows)
    if len(contacts) != len(rows):
        raise ValueError(f"{clip.clip_id}: ambiguous detailed labels for a contact")
    return contacts


def edit_labels(
    clip: V4Clip,
    session: ObservationClip,
    originals: dict[Contact, V4Event],
    aligned: Sequence[AlignedContact],
    case: Condition,
    ordinal: int,
) -> tuple[V4Clip, Row, tuple[ContactProposal, ...]]:
    edited = (
        delete_contacts(aligned, frozenset())
        if case.axis == "E-control"
        else shift_contacts(
            aligned, clip.coverage, int(case.strength), case.rng(ordinal)
        )
    )
    moved = {
        change.original: change.after
        for change in edited.edits
        if change.action == "shifted"
    }
    origins = [
        (moved.get(row.original, row.base), row.original)
        for row in aligned
        if row.selected_frame is not None or row.original in moved
    ]
    by_destination = dict(origins)
    if len(by_destination) != len(origins) or by_destination.keys() != set(
        edited.selection
    ):
        raise ValueError(
            f"{clip.clip_id}: edited contacts do not have unique source labels"
        )

    accepted, checked = check_edited_contacts(session, edited)
    support = dict(zip(edited.selection, checked, strict=True))
    proposals = tuple(
        ContactProposal(event, row.statistical_eligible, tuple(row.evidence["flags"]))
        for event, row in zip(
            annotation_events(
                replace(originals[by_destination[key]], frame=key[0])
                for key in edited.selection
            ),
            checked,
            strict=True,
        )
    )
    retained = []
    for destination in accepted:
        event = originals[by_destination[destination]]
        retained.append(
            replace(
                event,
                frame=destination[0],
                evidence={
                    **event.evidence,
                    "comparison_contact": {
                        "original_frame": event.frame,
                        "observed_frame": destination[0],
                        "support_sha256": digest_json(asdict(support[destination])),
                    },
                },
            )
        )
    retained.sort(key=lambda event: (event.frame, event.source_event_id))
    events = tuple(
        replace(
            event,
            in_point=point_event.in_point,
            outside_point_reason=None
            if point_event.in_point
            else "post_service_let_bounce",
        )
        for event, point_event in zip(
            retained, annotation_events(retained), strict=True
        )
    )
    audit = {
        "alignment": [
            {**asdict(row), "source_event_id": originals[row.original].source_event_id}
            for row in aligned
        ],
        "edits": [asdict(change) for change in edited.edits],
        "requested_edits": edited.requested,
        "destinations": [
            {
                "source_event_id": originals[by_destination[key]].source_event_id,
                "frame": key[0],
                "kind": key[1],
                "offset_frames": key[0] - by_destination[key][0],
                "offset_ms": (key[0] - by_destination[key][0]) * 1000 / session.fps,
                "supported": row.statistical_eligible,
                "evidence_sha256": digest_json(asdict(row)),
                "flags": row.evidence["flags"],
            }
            for key, row in support.items()
        ],
        "detailed_events_sha256": digest_json([asdict(event) for event in events]),
    }
    return replace(clip, events=events), audit, proposals


def prepare_condition(
    meiji: Path, original: MeijiObservations, case: Condition
) -> EditedObservations:
    if case not in CONDITIONS and not (
        case.axis == "E4" and case.strength in (3, 4) and case.seed in SEEDS
    ):
        raise ValueError(f"Unknown C23 evaluation condition: {case}")
    if case == CONTROL:
        return EditedObservations(original, {})

    release = original.release
    labels = {clip.clip_id: clip for clip in release.clips}
    ordinals = {key: i for i, key in enumerate(sorted(labels))}
    root = meiji / "benchmarks/multiview-v6"
    rows = (
        {
            row["clip_id"]: row
            for row in read_pinned_json(root / "manifest.json", V6_MANIFEST)["clips"]
        }
        if case.axis in ("E-control", "E4")
        else {}
    )
    views, edits = [], {}
    for clip in original.match.clips:
        key = clip.clip_id
        track = clip.track
        proposals = None
        if case.axis == "B5":
            track, edits[key] = edit_ball(track, case, ordinals[key])
        else:
            session = read_unlabeled_observations(root, rows[key])
            if not (
                np.array_equal(
                    session.arrays["ball_3d"], track.positions, equal_nan=True
                )
                and np.array_equal(session.arrays["ball_3d_valid"], track.valid)
            ):
                raise ValueError(f"{key}: C23 and C18 ball observations differ")
            contacts = covered_contacts(labels[key])
            aligned = align_contact_hypotheses(session, tuple(contacts))
            labels[key], edits[key], proposals = edit_labels(
                labels[key], session, contacts, aligned, case, ordinals[key]
            )
        views.append(
            replace(
                clip,
                track=track,
                events=annotation_events(labels[key].events),
                contact_proposals=proposals,
            )
        )
    return EditedObservations(
        replace(
            original,
            match=replace(original.match, clips=tuple(views)),
            release=replace(release, clips=tuple(labels.values())),
        ),
        edits,
    )


def rebuild_player_observations(
    meiji: Path, observed: MeijiObservations, fixed: Row
) -> Row:
    """Use the edited tracks and contacts for C16's player evidence as in C23."""
    root = meiji / "benchmarks/multiview-v6"
    manifest = read_pinned_json(root / "manifest.json", V6_MANIFEST)
    inputs = FrozenInputs(root, manifest, observed.release)
    identity = inputs.identity(
        "match_default", auto_binding_sha256=fixed["input_sha256"]["auto_binding"]
    )
    tracks = {clip.clip_id: clip.track for clip in observed.match.clips}
    rebuilt: Row = build_observations_from_windows(
        observed.release,
        identity,
        (
            replace(
                window,
                scene=replace(
                    window.scene,
                    ball=tracks[window.timeline.clip_id].positions,
                    ball_valid=tracks[window.timeline.clip_id].valid,
                ),
            )
            for window in inputs.windows(identity)
        ),
        opening_a_end=fixed["settings"]["opening_a_end"],
    )
    return rebuilt
