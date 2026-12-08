"""Infer points from a persisted rule contact stream.

Auto ingest and the point-outcome evaluation call the same functions, so the
evaluation scores exactly what production stores.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields, replace
from typing import Any, Literal, cast

from src.tennis_scene.analytics.contact_refinement import refine_contacts
from src.tennis_scene.analytics.events import (
    REFINED_SOURCE,
    EventStream,
    StreamEvent,
    coverage_intervals,
    statistically_eligible,
    stream_coverage,
)
from src.tennis_scene.analytics.geometry import (
    BallTrajectory,
    FittedRacketContact,
    GeometryEvent,
    MatchFormat,
)
from src.tennis_scene.analytics.hitter import HitterScene
from src.tennis_scene.analytics.point_outcome.evidence import LINE_GUARD_M
from src.tennis_scene.analytics.point_outcome.flight_bounds import (
    ball_out_of_player_reach,
)
from src.tennis_scene.analytics.point_outcome.inputs import (
    AUTO_SOURCE,
    UNSUPPORTED_CONTACT,
    ObservationClip,
    auto_event_provenance,
    auto_geometry_events,
    auto_point_settings,
    detect_events,
    digest_json,
    serve_candidates,
)
from src.tennis_scene.analytics.point_outcome.rules import (
    RULE_VERSION,
    SERVE_LEAD_IN_S,
    SERVE_RESTART_GAP_S,
    PointDecision,
    PointHypothesis,
    PointOutcome,
    RestartEvidence,
    ServeAttempt,
    predict_point,
)
from src.tennis_scene.analytics.point_outcome.sequence_settings import (
    CONTACT_TIME_GUARD_FRAMES,
)
from src.tennis_scene.analytics.profiles import CourtNetProfile
from src.tennis_scene.ball_events.rules import (
    DEFAULT_THRESHOLDS,
    EVENT_KINDS,
    BallEvent,
    EventKind,
    observed_contact_evidence,
)

POINT_INFERENCE_VERSION = "analytics.point_rule.v3"
CONTACT_REPLAY_SOURCE = "analytics.observed_contact_replay.v2"
POINT_RULE_PRODUCERS = (AUTO_SOURCE, CONTACT_REPLAY_SOURCE, REFINED_SOURCE)
# A serve candidate opens a new segment after this long without any shot.
# Rally contacts follow each other within a few seconds; a new service
# requires the ball to be retrieved and the server to set up.
POINT_OPENING_GAP_S = 4.0
# A second serve or a let replay comes from the server's previous position,
# while the next point is served from the other service court or the other
# end. An undecided point therefore continues into a segment whose serve
# repeats the end and service court of its last serve attempt.
CONTINUATION_RULE = "undecided_point_same_end_and_service_court"

BoundaryKind = Literal["oracle_clip", "observed"]
BOUNDARY_KINDS: tuple[BoundaryKind, ...] = ("oracle_clip", "observed")
OUTCOME_COLUMNS = ("terminal_cause", "winner_side", "terminal_frame", "terminal_time_s")
_EVIDENCE_EXTRAS = frozenset({"input_events", "retry_candidates"})
_OUTCOME_FIELDS = frozenset(field.name for field in fields(PointOutcome)) - {"decision"}


@dataclass(frozen=True, slots=True)
class PointSegment:
    """Half-open frame range searched for one point."""

    start: int
    end: int
    opening: Literal["oracle_clip", "clip_start", "serve_after_gap"]
    opening_frame: int | None = None
    opening_side: int | None = None
    merged_segments: int = 1

    def __post_init__(self) -> None:
        if not 0 <= self.start < self.end or self.merged_segments < 1:
            raise ValueError("A point segment requires a non-empty frame range")

    def to_record(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class AutoPointInference:
    point_key: str
    segment: PointSegment
    outcome: PointOutcome
    events: tuple[GeometryEvent, ...]
    retry_candidates: frozenset[str]
    input_sha256: str
    provenance: dict[str, Any]


def stored_outcome(prediction: Mapping[str, Any]) -> PointOutcome:
    """Rebuild the rule outcome from its columns and evidence."""
    evidence = prediction["evidence_json"]
    stored = evidence.keys() - _EVIDENCE_EXTRAS
    if (
        prediction["input_mode"] != "auto_events"
        or stored & set(OUTCOME_COLUMNS)
        or (stored | set(OUTCOME_COLUMNS)) - {"decision"} != _OUTCOME_FIELDS
    ):
        raise ValueError(
            f"Prediction {prediction['id']} does not hold one automatic rule outcome"
        )
    values = {name: evidence[name] for name in stored}
    values.update({name: prediction[name] for name in OUTCOME_COLUMNS})
    values["serve_attempts"] = tuple(
        ServeAttempt(**attempt) for attempt in values["serve_attempts"]
    )
    values["evidence_event_ids"] = tuple(values["evidence_event_ids"])
    decision = values.get("decision")
    if decision is not None:
        values["decision"] = PointDecision(
            **{
                **decision,
                "hypotheses": tuple(
                    PointHypothesis(**{**row, "observations": tuple(row["observations"])})
                    for row in decision["hypotheses"]
                ),
                "restarts": tuple(
                    RestartEvidence(
                        **{
                            **row,
                            "contact_window": tuple(row["contact_window"])
                            if row["contact_window"] is not None else None,
                        }
                    )
                    for row in decision["restarts"]
                ),
            }
        )
    return PointOutcome(**values)


def point_inference_settings(boundaries: BoundaryKind) -> dict[str, Any]:
    return {
        "inference_version": POINT_INFERENCE_VERSION,
        "estimator_version": RULE_VERSION,
        "boundaries": boundaries,
        "one_point_per_clip": boundaries == "oracle_clip",
        "opening_gap_s": POINT_OPENING_GAP_S if boundaries == "observed" else None,
        "continuation": CONTINUATION_RULE if boundaries == "observed" else None,
        "point_event_settings": auto_point_settings(),
        "line_guard_m": LINE_GUARD_M,
        "contact_time_guard_frames": CONTACT_TIME_GUARD_FRAMES,
        "net_plane_guard_m": DEFAULT_THRESHOLDS.net_plane_tolerance_m,
        "serve_lead_in_s": SERVE_LEAD_IN_S,
        "restart_gap_s": SERVE_RESTART_GAP_S,
    }


def rule_stream(observed: ObservationClip) -> EventStream:
    """Run the V3 contact detector and keep its evidence for point inference."""
    automatic = detect_events(observed.hitter_scene())
    provenance = {
        **auto_event_provenance(),
        "adapter_version": "v3_contacts.v1",
        "bounce_uncertainty_frames": CONTACT_TIME_GUARD_FRAMES,
        "excluded_flags": ["spans_ball_gap"],
    }
    events = []
    for event in automatic.events:
        eligible = "spans_ball_gap" not in event.flags
        events.append(
            StreamEvent(
                GeometryEvent(
                    f"rule:{event.frame}:{event.kind}",
                    event.frame,
                    event.kind,
                    status="probable" if eligible else "uncertain",
                    frame_uncertainty=CONTACT_TIME_GUARD_FRAMES
                    if event.kind == "bounce"
                    else 0,
                ),
                eligible,
                confidence=event.score,
                evidence={"features": event.features, "flags": list(event.flags)},
            )
        )
    return EventStream(
        "rule",
        AUTO_SOURCE,
        digest_json(provenance),
        observed.observation_sha256,
        observed.frames,
        coverage_intervals(automatic.coverage),
        tuple(events),
        provenance=provenance,
    )


def refined_rule_stream(
    observed: ObservationClip, profile: CourtNetProfile, *, match_format: MatchFormat = "doubles"
) -> EventStream:
    refined: EventStream = refine_contacts(
        observed, rule_stream(observed), profile,
        expected_players=2 if match_format == "singles" else 4,
    )
    return refined


def replay_contacts(
    observed: ObservationClip,
    contacts: Sequence[tuple[int, EventKind]] | None,
) -> EventStream:
    """Select coarse contacts while rebuilding evidence from this clip alone."""
    detected = rule_stream(observed)
    if contacts is None:
        return detected
    ordered = sorted(contacts)
    if len(set(ordered)) != len(ordered) or any(
        type(frame) is not int or not 0 <= frame < observed.frames or kind not in EVENT_KINDS
        for frame, kind in ordered
    ):
        raise ValueError("Contact replay requires unique in-clip frame and kind pairs")
    detector_rows = {
        (row.contact.frame, row.contact.kind): row for row in detected.events
    }
    missing = [key for key in ordered if key not in detector_rows]
    scene = observed.hitter_scene()
    local = observed_contact_evidence(
        scene.ball, scene.ball_valid, scene.fps, missing, scene.players
    )
    coverage = stream_coverage(detected)
    events = []
    for frame, kind in ordered:
        if (record := detector_rows.get((frame, kind))) is not None:
            events.append(record)
            continue
        features, flags = local[frame, kind]
        if not coverage[frame]:
            features, flags = {}, ("motion_unobserved",)
        eligible = UNSUPPORTED_CONTACT.isdisjoint(flags)
        events.append(
            StreamEvent(
                GeometryEvent(
                    f"rule:{frame}:{kind}",
                    frame,
                    kind,
                    status="probable" if eligible else "uncertain",
                    frame_uncertainty=CONTACT_TIME_GUARD_FRAMES if kind == "bounce" else 0,
                ),
                eligible,
                evidence={"features": features, "flags": list(flags)},
            )
        )
    provenance = {
        **detected.provenance,
        "adapter_version": CONTACT_REPLAY_SOURCE,
        "selection_sha256": digest_json(ordered),
    }
    return EventStream(
        "rule",
        CONTACT_REPLAY_SOURCE,
        digest_json(provenance),
        observed.observation_sha256,
        observed.frames,
        detected.coverage,
        tuple(events),
        provenance=provenance,
    )


def rule_contacts(stream: EventStream, fps: float) -> tuple[BallEvent, ...]:
    """Rebuild rule inputs from detector or contact replay evidence."""
    if stream.source_kind != "rule" or stream.producer not in POINT_RULE_PRODUCERS:
        raise ValueError(
            "Point inference requires the V3 rule stream; other producers have no point model"
        )
    replay = stream.producer == CONTACT_REPLAY_SOURCE
    if replay and (
        stream.provenance.get("adapter_version") != stream.producer
        or stream.provenance.get("selection_sha256")
        != digest_json([(row.contact.frame, row.contact.kind) for row in stream.events])
        or stream.producer_version != digest_json(stream.provenance)
    ):
        raise ValueError("Contact replay selection disagrees with its stream provenance")
    refined = stream.producer == REFINED_SOURCE
    configuration = stream.provenance.get("configuration")
    if refined and (not isinstance(configuration, dict) or stream.producer_version != digest_json(configuration)):
        raise ValueError("Contact refinement configuration disagrees with its stream provenance")
    events = []
    for record in stream.events:
        contact, evidence = record.contact, record.evidence
        if (
            evidence.keys() != {"features", "flags"}
            or (record.confidence is None and not replay)
            or contact.source_event_id != f"rule:{contact.frame}:{contact.kind}"
            or contact.kind not in ("shot", "bounce", "net")
            or record.statistical_eligible != UNSUPPORTED_CONTACT.isdisjoint(evidence["flags"])
            or (refined and contact.status != _detector_status(record.statistical_eligible, evidence))
            or (refined and contact.fractional_frame != evidence["features"].get("refined_contact_time"))
            or (
                isinstance(contact, FittedRacketContact)
                and evidence["features"].get("ball_position_m") != list(contact.fit.position_xyz_m)
            )
        ):
            raise ValueError(
                f"Rule stream event {contact.source_event_id} lacks its detector evidence"
            )
        events.append(
            BallEvent(
                contact.kind,
                contact.frame,
                contact.center / fps,
                record.confidence if record.confidence is not None else 0.0,
                dict(evidence["features"]),
                tuple(evidence["flags"]),
            )
        )
    return tuple(events)


def _detector_status(eligible: bool, evidence: Mapping[str, Any]) -> str:
    if not eligible:
        return "uncertain"
    return "certain" if evidence["features"].get("refinement_certain") == 1 else "probable"


def _contact_sha256(contacts: Sequence[BallEvent]) -> str:
    digest: str = digest_json([asdict(event) for event in contacts])
    return digest


def stored_rule_contact_sha256(
    stream: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    frames: int,
    fps: float,
) -> str:
    """Rebuild the detector input from the rule stream in its saved order."""
    events = []
    for row in sorted(rows, key=lambda row: row["id"]):
        eligible = statistically_eligible(row)
        is_bounce = row["kind"] == "bounce"
        evidence = row["provenance_json"]["event_evidence"]
        fractional = (
            evidence.get("features", {}).get("refined_contact_time")
            if stream["producer"] == REFINED_SOURCE else None
        )
        contact = GeometryEvent(
            row["source_event_id"], row["frame"], row["kind"], status=row["status"],
            fractional_frame=fractional,
        )
        status = (
            _detector_status(eligible, evidence) if stream["producer"] == REFINED_SOURCE
            else "probable" if eligible else "uncertain"
        )
        if (
            row["time_s"] != contact.center / fps
            or row["status"] != status
            or row["subtype"] is not None
            or row["court_side"] != 0
            or row["frame_uncertainty"] != (CONTACT_TIME_GUARD_FRAMES if is_bounce else 0)
            or row["in_point"] != (eligible and row["point_id"] is not None)
            or row["excluded_reason"] != (None if eligible else "event_not_statistically_eligible")
        ):
            raise ValueError(f"Stored rule contact {row['id']} disagrees with its detector evidence")
        events.append(StreamEvent(
            contact,
            eligible, adopted=row["adopted"], confidence=row["confidence"],
            evidence=evidence,
        ))
    rebuilt = EventStream(
        stream["source_kind"], stream["producer"], stream["producer_version"],
        stream["input_sha256"], frames,
        tuple((start, end) for start, end in stream["coverage"]),
        tuple(events),
        provenance=stream["provenance_json"] if stream["producer"] != AUTO_SOURCE else {},
    )
    return _contact_sha256(rule_contacts(rebuilt, fps))


def segment_points(
    frames: int,
    shot_frames: Sequence[int],
    openings: Sequence[tuple[int, int]],
    fps: float,
) -> tuple[PointSegment, ...]:
    """Split a timeline at serve candidates that follow a pause in play.

    The first segment starts at frame 0. A later serve candidate opens a new
    segment when no shot occurred during the preceding opening gap. A segment
    without any shot is not a point candidate and is dropped.
    """
    gap = POINT_OPENING_GAP_S * fps
    shots = sorted(shot_frames)
    if any(frame not in shots for frame, _ in openings) or any(
        not 0 <= shot < frames for shot in shots
    ):
        raise ValueError("Every serve candidate must be one of the clip's shots")
    starts: list[tuple[int, int | None, int | None]] = [(0, None, None)]
    for frame, side in sorted(openings):
        earlier = [shot for shot in shots if shot < frame]
        if not earlier:
            starts[0] = (0, frame, side)
        elif frame - earlier[-1] >= gap:
            starts.append((frame, frame, side))
    ends = [start for start, _, _ in starts[1:]] + [frames]
    return tuple(
        PointSegment(
            start,
            end,
            "clip_start" if index == 0 else "serve_after_gap",
            opening,
            side,
        )
        for index, ((start, opening, side), end) in enumerate(
            zip(starts, ends, strict=True)
        )
        if any(start <= shot < end for shot in shots)
    )


def _service_court(contact: BallEvent) -> int:
    """Sign of the contact's court x: the service court for a serve."""
    x = cast(list[float], contact.features["ball_position_m"])[0]
    return (x > 0) - (x < 0)


def _continues(
    current: AutoPointInference,
    following: PointSegment,
    contacts: dict[str, BallEvent],
) -> bool:
    """Whether the next segment's serve repeats the undecided current point's."""
    outcome = current.outcome
    if outcome.winner_side is not None:
        return False
    if not outcome.serve_attempts:
        # Nothing places a service in this segment, so it cannot be a point
        # by itself: its serve went undetected or it holds dead-ball play.
        return True
    last = contacts[outcome.serve_attempts[-1].source_event_id]
    opening = contacts[f"rule:{following.opening_frame}:shot"]
    court = _service_court(last)
    return (
        following.opening_side == outcome.server_side
        and court != 0
        and _service_court(opening) == court
    )


def _infer_segment(
    scene: HitterScene,
    trajectory: BallTrajectory,
    contacts: Sequence[BallEvent],
    segment: PointSegment,
    point_key: str,
    profile: CourtNetProfile,
    match_format: MatchFormat,
    settings: dict[str, Any],
    stream_input: dict[str, Any],
    fitted: Mapping[int, FittedRacketContact],
) -> AutoPointInference:
    selected = [
        event for event in contacts if segment.start <= event.frame < segment.end
    ]
    automatic = auto_geometry_events(scene, selected, profile, fitted)
    outcome = predict_point(
        trajectory,
        automatic.events,
        mode="auto_events",
        profile=profile,
        match_format=match_format,
        retry_candidates=automatic.retry_candidates,
        one_point_per_clip=settings["one_point_per_clip"],
        ball_out_of_reach=(
            ball_out_of_player_reach(
                trajectory, scene.players.positions[:, :, 0], scene.players.valid[:, :, 0],
                4 if match_format == "doubles" else 2,
            )
            if settings["one_point_per_clip"] else None
        ),
    )
    provenance = {
        **settings,
        **stream_input,
        "profile": profile.to_record(),
        "match_format": match_format,
        "segment": segment.to_record(),
    }
    return AutoPointInference(
        point_key,
        segment,
        outcome,
        automatic.events,
        automatic.retry_candidates,
        digest_json(provenance),
        provenance,
    )


def infer_points(
    scene: HitterScene,
    trajectory: BallTrajectory,
    stream: EventStream,
    *,
    profile: CourtNetProfile,
    match_format: MatchFormat,
    boundaries: BoundaryKind,
) -> tuple[AutoPointInference, ...]:
    """Run the point state machine on each segment of one clip's rule stream."""
    if boundaries not in BOUNDARY_KINDS:
        raise ValueError(f"Unknown point boundary source: {boundaries}")
    contacts = rule_contacts(stream, scene.fps)
    fitted = {
        row.contact.frame: row.contact for row in stream.events
        if isinstance(row.contact, FittedRacketContact)
    }
    settings = point_inference_settings(boundaries)
    stream_input = {
        "stream_producer": stream.producer,
        "stream_producer_version": stream.producer_version,
        "stream_input_sha256": stream.input_sha256,
        "contacts_sha256": _contact_sha256(contacts),
        "coverage": [list(bounds) for bounds in stream.coverage],
    }
    if stream.producer == REFINED_SOURCE:
        gaps = stream.provenance.get("unconfirmed_refinement", ())
        # Missing direct views block deletion. A failed fit or missing 3D also
        # leaves a flight interval that C3 cannot use to exclude other contacts.
        trajectory = replace(trajectory, refinement_gaps=tuple(
            (row["start"], row["stop"], row["reason"])
            for row in gaps
            if isinstance(row, dict) and row["reason"] in {
                "trajectory_missing_3d", "trajectory_coverage_gap",
                "trajectory_residual_too_large", "trajectory_flights_disagree",
            }
        ))
        stream_input["unconfirmed_refinement"] = gaps

    def infer(segment: PointSegment, key: str) -> AutoPointInference:
        return _infer_segment(
            scene,
            trajectory,
            contacts,
            segment,
            key,
            profile,
            match_format,
            settings,
            stream_input,
            fitted,
        )

    if boundaries == "oracle_clip":
        return (infer(PointSegment(0, stream.frames, "oracle_clip"), "point"),)
    segments = segment_points(
        stream.frames,
        [
            row.contact.frame for row in stream.events
            if row.contact.kind == "shot" and row.statistical_eligible
        ],
        serve_candidates(scene, contacts, profile, fitted),
        scene.fps,
    )
    by_id = {f"rule:{event.frame}:{event.kind}": event for event in contacts}
    inferred: list[AutoPointInference] = []
    index = 0
    while index < len(segments):
        segment = segments[index]
        current = infer(segment, f"segment:{len(inferred)}")
        while index + 1 < len(segments) and _continues(
            current, segments[index + 1], by_id
        ):
            index += 1
            segment = PointSegment(
                segment.start,
                segments[index].end,
                segment.opening,
                segment.opening_frame,
                segment.opening_side,
                segment.merged_segments + 1,
            )
            current = infer(segment, current.point_key)
        inferred.append(current)
        index += 1
    return tuple(inferred)
