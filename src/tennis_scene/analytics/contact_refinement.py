"""Verify Auto detector candidates against observed short flights."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from itertools import pairwise
from math import hypot, sqrt
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.analytics.events import (
    REFINED_SOURCE as REFINED_SOURCE,
)
from src.tennis_scene.analytics.events import (
    EventStream,
    StreamEvent,
    stream_coverage,
)
from src.tennis_scene.analytics.geometry import (
    _DRAG_PER_M,
    BallTrajectory,
    FittedRacketContact,
)
from src.tennis_scene.analytics.point_outcome.flight_bounds import (
    ball_out_of_player_reach,
)
from src.tennis_scene.analytics.point_outcome.inputs import ObservationClip, digest_json
from src.tennis_scene.analytics.point_outcome.sequence_settings import (
    CONTACT_TIME_GUARD_FRAMES,
)
from src.tennis_scene.analytics.profiles import CourtNetProfile
from src.tennis_scene.ball_events.observations import PlayerEvidence, landmark_distances
from src.tennis_scene.ball_events.rules import DEFAULT_THRESHOLDS, FeatureValue
from src.utils.physics.ball.drag_flight import fit_drag_flight
from src.utils.physics.ball.kinematics import MAX_RECONSTRUCTED_BALL_SPEED_MPS
from src.utils.physics.ball.localization import (
    EventEstimate,
    EventFit,
    FlightEvidence,
    fit_ball_event,
)

# The candidate evidence uses short windows. The extended fit includes at
# least one measurement outside each candidate's guarded time.
FIT_WINDOW_S = 0.10
FIT_RMS_M = 0.12
FIT_SAMPLE_ERROR_M = 0.30
CERTAIN_RMS_M = 0.035
CERTAIN_IMPULSE_MPS = 4.0
CERTAIN_TIME_ERROR_S = 0.018
CERTAIN_GROUND_DISAGREEMENT_M = 0.15
GroundOrRacket = Literal["bounce", "shot"]


@dataclass(frozen=True, slots=True)
class RefinementRules:
    merge_duplicates: bool = True
    certain_bounce: bool = True


DEFAULT_REFINEMENT = RefinementRules()


@dataclass(frozen=True, slots=True)
class _Boundary:
    kind: GroundOrRacket
    fit: EventEstimate
    racket_tracks: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class _Trajectory:
    xyz: NDArray[np.float64]
    valid: NDArray[np.bool_]
    fps: float
    players: PlayerEvidence
    profile: CourtNetProfile
    direct: NDArray[np.bool_] | None
    expected_players: int | None = None

    def fit(
        self,
        center: float,
        radius: float,
        first: int,
        last: int,
        *,
        ground: bool = False,
    ) -> EventFit:
        return fit_ball_event(
            self.xyz,
            self.valid,
            covered=self.valid,
            fps=self.fps,
            center_frame=center,
            frame_uncertainty=radius,
            first_frame=first,
            last_frame=last,
            drag_per_m=_DRAG_PER_M[self.profile.sport_type],
            bounce_height_m=self.profile.ball_radius_m if ground else None,
        )

    def racket_tracks(self, fit: EventEstimate) -> tuple[int, ...]:
        frame = round(fit.fractional_frame)
        position = np.asarray(fit.position_xyz_m)
        landmarks, valid = (
            self.players.positions[:, frame],
            self.players.valid[:, frame],
        )
        distance = landmark_distances(landmarks, valid, position)
        reach = np.asarray(
            (DEFAULT_THRESHOLDS.root_reach_m,) + (DEFAULT_THRESHOLDS.wrist_reach_m,) * 2
        )
        reachable = valid[:, 0] & (distance <= reach).any(axis=1)
        y = position[1]
        ids = self.players.track_ids
        if ids is None or abs(y) <= max(0.3, fit.error_xyz_m[1]):
            return ()
        side = 1 if y > 0 else -1
        if not (side * landmarks[reachable, 0, 1] > 0).all():
            return ()
        return tuple(map(int, ids[reachable]))

    def explains_both_candidates(
        self, fit: EventEstimate, earlier: int, later: int, first: int, last: int
    ) -> bool:
        cut = fit.after.frames[0]
        guard = CONTACT_TIME_GUARD_FRAMES + 1
        start, end = (
            min(fit.before.frames[0], earlier - guard),
            max(fit.after.frames[-1], later + guard),
        )
        if start < first or end > last or not self.valid[start : end + 1].all():
            return False
        return all(
            self.explains_flight(samples)
            for samples in (self.xyz[start:cut], self.xyz[cut : end + 1])
        )

    def excludes_other_rackets(self, frame: int, hitter: int) -> bool:
        ids = self.players.track_ids
        if ids is None or hitter not in ids:
            return False
        rivals = ids != hitter
        guard = CONTACT_TIME_GUARD_FRAMES + 1
        first, last = frame - guard - 1, frame + guard + 1
        if first < 0 or last >= len(self.valid):
            return False
        window = slice(first, last + 1)
        roots = self.players.positions[:, window, 0][rivals]
        valid = self.players.valid[:, window, 0][rivals]
        opponents = (self.expected_players or len(ids)) - 1
        outside = ball_out_of_player_reach(
            BallTrajectory(self.xyz[window], self.valid[window], self.fps),
            roots, valid, opponents,
        )
        return bool(outside[1:-1].all())

    def explains_flight(self, samples: NDArray[np.float64]) -> bool:
        if len(samples) < 4:
            return False
        fit = fit_drag_flight(
            samples, self.fps, drag_per_m=_DRAG_PER_M[self.profile.sport_type]
        )
        return (
            fit is not None
            and fit.rms_m <= FIT_RMS_M
            and fit.max_error_m <= FIT_SAMPLE_ERROR_M
        )


def _velocity_error(flight: FlightEvidence, fps: float) -> float:
    frames = np.asarray(flight.frames, dtype=float)
    times = (frames - frames.mean()) / fps
    return float(
        max(0.012, flight.residual_rms_m)
        * sqrt(len(frames) / (len(frames) - 2))
        / np.linalg.norm(times)
    )


def _impulse_lower(fit: EventEstimate, fps: float) -> float:
    change = np.linalg.norm(
        np.subtract(fit.before.velocity_xyz_mps, fit.after.velocity_xyz_mps)
    )
    error = 3 * hypot(_velocity_error(fit.before, fps), _velocity_error(fit.after, fps))
    return max(0.0, float(change) - error)


def _ground_turn(fit: EventEstimate) -> bool:
    before, after = fit.before.velocity_xyz_mps, fit.after.velocity_xyz_mps
    return bool(min(-before[2], after[2]) >= DEFAULT_THRESHOLDS.bounce_min_vertical_mps)


def _ground_boundary(fit: EventEstimate) -> bool:
    # A sign change above the surface can occur during a racket stroke or a
    # rolling/occluded observation. Both short flights must reach ball-centre height.
    return (
        _ground_turn(fit)
        and fit.ground_disagreement_m is not None
        and fit.ground_disagreement_m <= FIT_SAMPLE_ERROR_M
    )


def _racket_boundary(track: _Trajectory, fit: EventEstimate) -> tuple[int, ...]:
    before, after = (
        np.asarray(row.velocity_xyz_mps)[:2] for row in (fit.before, fit.after)
    )
    horizontal_jump = np.linalg.norm(after - before)
    speed_before, speed_after = np.linalg.norm(before), np.linalg.norm(after)
    reversal = before @ after <= 0.8 * speed_before * speed_after
    speed_gain = speed_after - speed_before
    if (
        horizontal_jump >= 6.0
        and speed_after >= DEFAULT_THRESHOLDS.shot_min_outgoing_mps
        and (reversal or speed_gain >= 5.0)
        and fit.position_xyz_m[2] - fit.error_xyz_m[2] > track.profile.ball_radius_m
    ):
        return track.racket_tracks(fit)
    return ()


def _boundary(
    track: _Trajectory, center: float, radius: float, first: int, last: int
) -> tuple[_Boundary | None, str | None]:
    result = track.fit(center, radius, first, last)
    free = result.estimate
    if free is None:
        return None, result.missing_reason
    racket = _racket_boundary(track, free)
    ground = None
    ground_failure = None
    if abs(free.position_xyz_m[2] - track.profile.ball_radius_m) <= 0.24:
        result = track.fit(center, radius, first, last, ground=True)
        ground = result.estimate
        ground_failure = result.missing_reason
        if ground is not None and not _ground_boundary(ground):
            ground = None
    if racket and ground is None:
        return _Boundary("shot", free, racket), None
    if ground is not None and not racket:
        return _Boundary("bounce", ground), None
    return None, ground_failure or "contact_type_unconfirmed"


def _compatible_racket_tracks(
    track: _Trajectory, left: StreamEvent, right: StreamEvent
) -> tuple[int, ...]:
    left_track = left.evidence["features"].get("player_track_id")
    right_track = right.evidence["features"].get("player_track_id")
    if type(left_track) is not int or type(right_track) is not int:
        return ()
    if left_track == right_track:
        # V3 retains the nearest track even for a candidate outside its reach.
        # The joint fit must still locate the impact within reach of that track.
        return (left_track,)
    a, b = left.contact.frame, right.contact.frame
    separation_m = float(np.linalg.norm(track.xyz[b] - track.xyz[a]))
    travel_time_s = separation_m / MAX_RECONSTRUCTED_BALL_SPEED_MPS
    if (b - a) / track.fps < travel_time_s:
        return (left_track, right_track)
    return ()


def _merge_boundary(
    track: _Trajectory, left: StreamEvent, right: StreamEvent, first: int, last: int
) -> _Boundary | None:
    a, b = left.contact.frame, right.contact.frame
    if (
        left.contact.kind != "shot"
        or right.contact.kind != "shot"
        or not (left.statistical_eligible and right.statistical_eligible)
        or b - a > 2 * FIT_WINDOW_S * track.fps
        or track.direct is None
    ):
        return None
    track = replace(track, valid=track.valid & track.direct)
    if not track.valid[a : b + 1].all():
        return None
    candidate_tracks = _compatible_racket_tracks(track, left, right)
    if not candidate_tracks:
        return None
    # Give each candidate a flight ending before the other contact. Two
    # independently supported impulses must survive even if close in time.
    independent_a, _ = _boundary(track, a, 1.0, first, b - 1)
    independent_b, _ = _boundary(track, b, 1.0, a + 1, last)
    if (
        independent_a
        and independent_b
        and (
            independent_b.fit.fractional_frame - independent_a.fit.fractional_frame
            > max(
                1,
                (independent_a.fit.time_error_s + independent_b.fit.time_error_s)
                * track.fps,
            )
        )
    ):
        return None
    available = tuple(
        candidate
        for center, radius in ((a, 1.0), (b, 1.0), ((a + b) / 2, (b - a) / 2 + 1.0))
        if (candidate := _boundary(track, center, radius, first, last)[0]) is not None
        and len(candidate.racket_tracks) == 1
        and candidate.racket_tracks[0] in candidate_tracks
        and track.explains_both_candidates(candidate.fit, a, b, first, last)
        and (
            len(candidate_tracks) > 1
            or track.excludes_other_rackets(
                max((a, b), key=lambda frame: abs(frame - candidate.fit.fractional_frame)),
                candidate.racket_tracks[0],
            )
        )
    )
    if not available:
        return None
    strongest = max(
        available, key=lambda candidate: _impulse_lower(candidate.fit, track.fps)
    )
    if any(
        item.racket_tracks != strongest.racket_tracks
        or abs(item.fit.fractional_frame - strongest.fit.fractional_frame)
        > max(1, (item.fit.time_error_s + strongest.fit.time_error_s) * track.fps)
        for item in available
    ):
        return None
    return strongest


def _certain_bounce(track: _Trajectory, fit: EventEstimate) -> bool:
    direct = track.direct
    return (
        direct is not None
        and bool(direct[list(fit.frames)].all())
        and not fit.at_search_limit
        and max(fit.before.residual_rms_m, fit.after.residual_rms_m) <= CERTAIN_RMS_M
        and _impulse_lower(fit, track.fps) >= CERTAIN_IMPULSE_MPS
        and fit.time_error_s <= CERTAIN_TIME_ERROR_S
        and fit.ground_disagreement_m is not None
        and fit.ground_disagreement_m <= CERTAIN_GROUND_DISAGREEMENT_M
    )


def _fit_features(track: _Trajectory, fit: EventEstimate) -> dict[str, FeatureValue]:
    return {
        "refinement_frame": fit.fractional_frame,
        "refinement_position_m": list(fit.position_xyz_m),
        "refinement_position_error_m": list(fit.error_xyz_m),
        "refinement_time_error_s": fit.time_error_s,
        "refinement_support": [float(frame) for frame in fit.frames],
        "refinement_rms_m": [fit.before.residual_rms_m, fit.after.residual_rms_m],
        "refinement_impulse_lower_mps": _impulse_lower(fit, track.fps),
    }


def _record(
    track: _Trajectory,
    row: StreamEvent,
    boundary: _Boundary,
    rules: RefinementRules,
    *,
    joint: Sequence[StreamEvent] = (),
) -> StreamEvent:
    event = row.contact
    fit = boundary.fit
    moved = bool(joint)
    frame = round(fit.fractional_frame) if moved else event.frame
    status = event.status
    features = {**row.evidence["features"], **_fit_features(track, fit)}
    if moved:
        features.update(
            ball_position_m=list(fit.position_xyz_m),
            velocity_before_mps=list(fit.before.velocity_xyz_mps),
            velocity_after_mps=list(fit.after.velocity_xyz_mps),
            refined_contact_time=fit.fractional_frame,
        )
    if (
        boundary.kind == "bounce"
        and rules.certain_bounce
        and _certain_bounce(track, fit)
    ):
        status = "certain"
        features["refinement_certain"] = 1
    if joint:
        features["refinement_merged_candidates"] = ",".join(
            item.contact.source_event_id for item in joint
        )
    contact = (
        FittedRacketContact(
            f"rule:{frame}:shot", frame, "shot", status=status,
            fractional_frame=fit.fractional_frame, fit=fit,
        )
        if joint else replace(event, status=status)
    )
    return replace(
        row,
        contact=contact,
        evidence={"features": features, "flags": row.evidence["flags"]},
    )


def refine_contacts(
    observed: ObservationClip,
    stream: EventStream,
    profile: CourtNetProfile,
    rules: RefinementRules = DEFAULT_REFINEMENT,
    *,
    expected_players: int | None = None,
) -> EventStream:
    """Conserve detector candidates whenever the observations leave competing explanations."""
    scene = observed.hitter_scene()
    coverage = stream_coverage(stream)
    valid = scene.ball_valid & coverage
    if (estimated := observed.arrays.get("ball_3d_estimated")) is not None:
        valid &= ~estimated
    track = _Trajectory(
        scene.ball.astype(np.float64),
        valid,
        scene.fps,
        scene.players,
        profile,
        observed.ball_direct_support
        if observed.projected_ball_sha256 is None
        else None,
        expected_players,
    )
    original = stream.events
    candidates = {row.contact.source_event_id: row for row in original}
    protected: set[str] = set()
    unconfirmed = []

    def bounds(left: int, right: int) -> tuple[int, int]:
        return (
            original[left - 1].contact.frame + 1 if left else 0,
            original[right + 1].contact.frame - 1
            if right + 1 < len(original)
            else len(valid) - 1,
        )

    if rules.merge_duplicates:
        for index, (left, right) in enumerate(pairwise(original)):
            a, b = left.contact.source_event_id, right.contact.source_event_id
            if a in protected or b in protected:
                continue
            boundary = _merge_boundary(track, left, right, *bounds(index, index + 1))
            if boundary is None:
                continue
            moment = boundary.fit.fractional_frame
            (player,) = boundary.racket_tracks
            retained = min(
                (
                    row for row in (left, right)
                    if row.evidence["features"]["player_track_id"] == player
                ),
                key=lambda row: abs(row.contact.frame - moment),
            )
            merged = _record(track, retained, boundary, rules, joint=(left, right))
            if merged.contact.source_event_id in candidates.keys() - {a, b}:
                continue
            del candidates[a], candidates[b]
            candidates[merged.contact.source_event_id] = merged
            protected.update((a, b))
    for index, row in enumerate(original):
        event = row.contact
        identifier = event.source_event_id
        if (
            identifier in protected
            or not row.statistical_eligible
            or event.kind == "net"
        ):
            continue
        first, last = bounds(index, index)
        boundary, reason = _boundary(track, event.frame, 1.0, first, last)
        guard = CONTACT_TIME_GUARD_FRAMES + 1
        low, high = max(0, event.frame - guard), min(len(valid), event.frame + guard + 1)
        if not valid[low:high].all():
            reason = "trajectory_missing_3d"
        elif (
            reason in (None, "contact_type_unconfirmed")
            and track.direct is not None
            and not track.direct[low:high].all()
        ):
            reason = "trajectory_direct_observation_gap"
        if reason is not None or boundary is None or boundary.kind != event.kind:
            unconfirmed.append({
                "source_event_id": identifier, "start": low, "stop": high,
                "reason": reason or "contact_type_unconfirmed",
            })
        if (
            rules.certain_bounce
            and reason is None
            and boundary is not None
            and event.kind == "bounce"
            and boundary.kind == "bounce"
            and _certain_bounce(track, boundary.fit)
        ):
            candidates[identifier] = _record(track, row, boundary, rules)
    configuration = {
        "rules": asdict(rules),
        "profile": profile.to_record(),
        "detector_version": stream.producer_version,
        "expected_players": expected_players,
        "guards": {
            "short_window_s": FIT_WINDOW_S,
            "max_reconstructed_ball_speed_mps": MAX_RECONSTRUCTED_BALL_SPEED_MPS,
            "racket_window_requires_direct_views": True,
            "same_track_requires_excluding_rivals": True,
            "flight_rms_m": FIT_RMS_M,
            "flight_sample_error_m": FIT_SAMPLE_ERROR_M,
            "certain_rms_m": CERTAIN_RMS_M,
            "certain_impulse_mps": CERTAIN_IMPULSE_MPS,
            "certain_time_error_s": CERTAIN_TIME_ERROR_S,
            "certain_ground_disagreement_m": CERTAIN_GROUND_DISAGREEMENT_M,
        },
    }
    rows = tuple(
        sorted(
            candidates.values(), key=lambda row: (row.contact.frame, row.contact.kind)
        )
    )
    return replace(
        stream,
        producer=REFINED_SOURCE,
        producer_version=digest_json(configuration),
        events=rows,
        provenance={
            "configuration": configuration,
            "unconfirmed_refinement": unconfirmed,
        },
    )
