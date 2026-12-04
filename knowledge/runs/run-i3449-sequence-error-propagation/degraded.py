"""Replay C22 edits on the detailed annotation and ball inputs shared by C15 and DP."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence, Set
from dataclasses import asdict, dataclass, replace
from math import sqrt
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray
from pilot import SETTINGS, SETTINGS_SHA256, Condition, _refit
from plan import read_plan
from replay import MeasuredFit, array_sha256, distribution, runs
from scipy.stats import chi2

from src.tennis_scene.analytics.comparison.contact_alignment import (
    AlignedContact,
    Contact,
    align_contact_hypotheses,
)
from src.tennis_scene.analytics.comparison.contact_edits import (
    check_edited_contacts,
    delete_contacts,
    select_contact_deletions,
    shift_contacts,
)
from src.tennis_scene.analytics.geometry import BallTrajectory
from src.tennis_scene.analytics.ingest.auto import (
    AutoClip,
    read_auto_identities,
    read_auto_release,
    read_settings,
)
from src.tennis_scene.analytics.ingest.v4_reader import V4Clip, V4Event
from src.tennis_scene.analytics.point_outcome.inputs import ObservationClip, digest_json
from src.tennis_scene.analytics.point_outcome.sequence.meiji import (
    V6_IDENTITY_LINKS,
    V6_MANIFEST,
    MeijiObservations,
    read_meiji_observations,
)
from src.tennis_scene.analytics.point_outcome.sequence.observations import (
    annotation_events,
)
from src.tennis_scene.ball_events.rules import EVENT_KINDS, EventKind
from src.tennis_scene.evaluation.ball3d.coverage import BallSamples
from src.tennis_scene.evaluation.ball3d.degradation import (
    gaussian_error,
    uniform_missing,
)
from src.tennis_scene.evaluation.ball3d.retriangulation import (
    BallFitInput,
    read_ball_fit_input,
)
from src.utils.inference_benchmark_inputs import read_pinned_json

E2_REASON = "An inserted contact has no observed detailed subtype."
C22_CONDITIONS_SHA256 = (
    "d37d84a2c5e4022e7d8dc47ec47359daf7dc816c48f6861b5d4b23e884390237"
)
Row = dict[str, Any]


def development_conditions() -> tuple[Condition, ...]:
    plan = read_plan()
    if plan.sha256 != C22_CONDITIONS_SHA256:
        raise ValueError("The C22 condition file differs from the registered input")
    conditions = tuple(case for case in plan.development if case.axis != "E2")
    if len(conditions) != 78 or len({case.label for case in conditions}) != 78:
        raise ValueError("C23 requires 78 distinct applicable conditions from C22")
    return conditions


@dataclass(frozen=True, slots=True)
class ObservationInputs:
    original: MeijiObservations
    clips: Mapping[str, AutoClip]
    fit_inputs: Mapping[str, BallFitInput]
    ordinals: Mapping[str, int]
    aligned: Mapping[str, tuple[AlignedContact, ...]]


@dataclass(frozen=True, slots=True)
class ConditionInputs:
    observed: MeijiObservations
    ledger: Mapping[str, Row]
    realized: Row
    sha256: str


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
        raise ValueError(
            f"{clip.clip_id}: ambiguous detailed labels for a coarse contact"
        )
    return contacts


def open_observations(meiji: Path) -> ObservationInputs:
    original = read_meiji_observations(meiji, boundaries="observed", opening="unknown")
    root = meiji / "benchmarks/multiview-v6"
    manifest = read_pinned_json(root / "manifest.json", V6_MANIFEST)
    rows = {row["clip_id"]: row for row in manifest["clips"]}
    ordinals = {key: index for index, key in enumerate(sorted(rows))}
    links = root.with_name("multiview-v6-identity") / V6_MANIFEST / "match_default"
    sidecars = read_auto_identities(links, V6_IDENTITY_LINKS, V6_MANIFEST)
    settings = read_settings(SETTINGS)
    if settings.sha256 != SETTINGS_SHA256:
        raise ValueError("C22's observation settings differ from the pinned settings")
    source = read_auto_release(root, V6_MANIFEST, settings, sidecars, development=False)
    clips = {clip.clip.clip_id: clip for clip in source.clips}
    labeled = {clip.clip_id: clip for clip in original.release.clips}
    if clips.keys() != rows.keys() or labeled.keys() != rows.keys():
        raise ValueError("Require the full common Meiji observation inventory")
    for clip in original.match.clips:
        session = clips[clip.clip_id].observed
        for name, array in (
            ("ball_3d", clip.track.positions),
            ("ball_3d_valid", clip.track.valid),
        ):
            if array_sha256(session.arrays[name]) != array_sha256(array):
                raise ValueError(
                    f"{clip.clip_id}: C22 and C18 ball observations differ"
                )
    return ObservationInputs(
        original,
        clips,
        {name: read_ball_fit_input(root, rows[name]) for name in clips},
        ordinals,
        {
            name: align_contact_hypotheses(
                clips[name].observed, tuple(covered_contacts(clip))
            )
            for name, clip in labeled.items()
        },
    )


def edit_ball(
    source: AutoClip,
    track: BallTrajectory,
    native: BallFitInput,
    case: Condition,
    ordinal: int,
    pooled: dict[str, list[NDArray[Any]]],
) -> tuple[BallTrajectory, Row]:
    samples: dict[str, NDArray[Any]] = {}
    if case.axis in ("B1", "B2"):
        fit = MeasuredFit.wrap(native)
        edited, receipt = _refit(fit, case, ordinal, source)
        receipt["pixel_fit"] = fit.evidence
        samples.update(fit.samples)
    elif case.axis in ("B4", "B5"):
        # Same valid pool, chi-square scaling and RNG as C22's B4/B5 replay.
        reference = BallSamples(track.positions, track.valid, track.valid)
        rng = case.rng(ordinal)
        changed = (
            gaussian_error(reference, case.strength / sqrt(chi2.ppf(0.9, 3)), rng)
            if case.axis == "B4"
            else uniform_missing(reference, case.strength, rng)
        )
        edited = BallTrajectory(changed.positions, changed.available, track.fps)
        receipt = {}
    else:
        raise ValueError(f"Unexpected B axis: {case.axis}")

    edited.positions.flags.writeable = False
    edited.valid.flags.writeable = False
    receipt["valid_before"] = int(track.valid.sum())
    receipt["valid_after"] = int(edited.valid.sum())
    receipt["lost_frames"] = int((track.valid & ~edited.valid).sum())
    receipt["gained_frames"] = int((~track.valid & edited.valid).sum())
    receipt["missing_runs_before"] = runs(~track.valid)
    receipt["missing_runs_after"] = runs(~edited.valid)
    common = track.valid & edited.valid
    samples["ball_position_error_m"] = np.linalg.norm(
        (edited.positions[common] - track.positions[common]).astype(np.float64), axis=1
    )
    receipt["error_distributions"] = {
        name: distribution(values) for name, values in samples.items()
    }
    for name, values in samples.items():
        pooled[name].append(values)
    return replace(edited, event_coverage=track.event_coverage), receipt


def edit_labels(
    clip: V4Clip,
    session: ObservationClip,
    aligned: Sequence[AlignedContact],
    case: Condition,
    ordinal: int,
    removals: Set[Contact],
) -> tuple[V4Clip, Row]:
    originals = covered_contacts(clip)
    if originals.keys() != {row.original for row in aligned}:
        raise ValueError(
            f"{clip.clip_id}: coarse contacts differ from the detailed inventory"
        )
    if case.axis in ("E-control", "E1"):
        edited = delete_contacts(aligned, removals)
    elif case.axis == "E4":
        edited = shift_contacts(
            aligned, clip.coverage, int(case.strength), case.rng(ordinal)
        )
    else:
        raise ValueError(f"Unexpected E axis: {case.axis}")

    moved = {
        change.original: change.after
        for change in edited.edits
        if change.action == "shifted"
    }
    by_destination = defaultdict(list)
    for row in aligned:
        if row.original not in removals and (
            row.selected_frame is not None or row.original in moved
        ):
            destination = moved.get(row.original, row.base)
            by_destination[destination].append(row.original)
    if by_destination.keys() != set(edited.selection) or any(
        len(origins) != 1 for origins in by_destination.values()
    ):
        raise ValueError(
            f"{clip.clip_id}: an edited contact has no unique source label"
        )

    accepted, checked = check_edited_contacts(session, edited)
    support = {key: row for key, row in zip(edited.selection, checked, strict=True)}
    retained = []
    for destination in accepted:
        [origin] = by_destination[destination]
        event = originals[origin]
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
    retained.sort(key=lambda row: (row.frame, row.source_event_id))
    ordered = tuple(
        replace(
            row,
            in_point=point_event.in_point,
            outside_point_reason=None
            if point_event.in_point
            else "post_service_let_bounce",
        )
        for row, point_event in zip(retained, annotation_events(retained), strict=True)
    )
    ledger = {
        "alignment": [
            {**asdict(row), "source_event_id": originals[row.original].source_event_id}
            for row in aligned
        ],
        "edits": [asdict(change) for change in edited.edits],
        "requested_edits": edited.requested,
        "destinations": [
            {
                "source_event_id": originals[by_destination[key][0]].source_event_id,
                "frame": key[0],
                "kind": key[1],
                "offset_frames": key[0] - by_destination[key][0][0],
                "offset_ms": (key[0] - by_destination[key][0][0]) * 1000 / session.fps,
                "supported": row.statistical_eligible,
                "evidence_sha256": digest_json(asdict(row)),
                "flags": row.evidence["flags"],
            }
            for key, row in support.items()
        ],
    }
    return replace(clip, events=ordered), ledger


def observation_fingerprint(observed: MeijiObservations) -> dict[str, Row]:
    labels = {clip.clip_id: clip for clip in observed.release.clips}
    return {
        clip.clip_id: {
            "ball_sha256": array_sha256(clip.track.positions),
            "valid_sha256": array_sha256(clip.track.valid),
            "coverage_sha256": array_sha256(labels[clip.clip_id].coverage),
            "trajectory_coverage_sha256": (
                array_sha256(clip.track.event_coverage)
                if clip.track.event_coverage is not None
                else None
            ),
            "detailed_events_sha256": digest_json(
                [asdict(event) for event in labels[clip.clip_id].events]
            ),
            "point_events_sha256": digest_json(
                [asdict(event) for event in clip.events]
            ),
            "rosters_sha256": digest_json([asdict(roster) for roster in clip.rosters]),
            "scene_export_sha256": labels[clip.clip_id].provenance["scene_npz"][
                "sha256"
            ],
        }
        for clip in observed.match.clips
    }


def prepare_condition(inputs: ObservationInputs, case: Condition) -> ConditionInputs:
    if case.axis == "E2":
        raise ValueError(E2_REASON)
    removed = (
        select_contact_deletions(
            {inputs.ordinals[key]: rows for key, rows in inputs.aligned.items()},
            case.strength,
            case.rng,
        )
        if case.axis == "E1"
        else {}
    )
    original = inputs.original
    source_labels = {clip.clip_id: clip for clip in original.release.clips}
    pooled: dict[str, list[NDArray[Any]]] = defaultdict(list)
    labels, views, ledger = {}, [], {}
    for clip in original.match.clips:
        key = clip.clip_id
        ordinal = inputs.ordinals[key]
        track, release_clip = clip.track, source_labels[key]
        evidence: Row = {}
        if case.axis.startswith("E"):
            release_clip, evidence = edit_labels(
                release_clip,
                inputs.clips[key].observed,
                inputs.aligned[key],
                case,
                ordinal,
                removed.get(ordinal, frozenset()),
            )
        elif case.axis != "B-control":
            track, evidence = edit_ball(
                inputs.clips[key], track, inputs.fit_inputs[key], case, ordinal, pooled
            )
        labels[key] = release_clip
        views.append(
            replace(clip, track=track, events=annotation_events(release_clip.events))
        )
        ledger[key] = {
            **evidence,
            "assembly_sha256": inputs.clips[key].observed.assembly_sha256,
        }
    release = replace(
        original.release,
        clips=tuple(labels[row.clip_id] for row in original.release.clips),
    )
    observed = replace(
        original, release=release, match=replace(original.match, clips=tuple(views))
    )
    pins = observation_fingerprint(observed)
    for key, checks in pins.items():
        ledger[key].update(checks)
    realized = {
        key: distribution(np.concatenate(values)) for key, values in pooled.items()
    }
    fingerprint = digest_json(
        {"inputs": observed.pins, "condition": asdict(case), "clips": ledger}
    )
    return ConditionInputs(observed, ledger, realized, fingerprint)
