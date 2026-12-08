"""Observation evidence for automatic contact corrections."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

from src.tennis_scene.analytics.contact_refinement import (
    _compatible_racket_tracks,
    _Trajectory,
    refine_contacts,
)
from src.tennis_scene.analytics.events import EventStream, StreamEvent
from src.tennis_scene.analytics.geometry import GeometryEvent
from src.tennis_scene.analytics.point_outcome.evidence import FlightEvidence
from src.tennis_scene.analytics.point_outcome.inputs import AUTO_SOURCE, ObservationClip
from src.tennis_scene.analytics.profiles import SOFT_TENNIS_STANDARD as PROFILE

FPS = 60.0
FRAMES = 38
CONTACT = 19.35


def _positions(
    position: tuple[float, float, float],
    velocity: tuple[float, float, float],
    times: NDArray[np.float64],
) -> NDArray[np.float64]:
    def rhs(_time: float, state: NDArray[np.float64]) -> NDArray[np.float64]:
        speed = state[3:]
        return np.r_[speed, [0.0, 0.0, -9.81] - 0.035 * np.linalg.norm(speed) * speed]

    fitted = solve_ivp(
        rhs,
        (0, float(max(times, key=abs))),
        (*position, *velocity),
        dense_output=True,
        rtol=1e-9,
        atol=1e-11,
    )
    assert fitted.success and fitted.sol is not None
    return np.asarray(fitted.sol(times)[:3].T, dtype=np.float64)


def _one_contact(
    position: tuple[float, float, float],
    velocities: tuple[tuple[float, float, float], tuple[float, float, float]],
) -> NDArray[np.float32]:
    times = (np.arange(FRAMES) - CONTACT) / FPS
    xyz: NDArray[np.float32] = np.zeros((FRAMES, 3), dtype=np.float32)
    for mask, speed in zip((times < 0, times >= 0), velocities, strict=True):
        xyz[mask] = _positions(position, speed, times[mask])
    return xyz


def _observed(
    xyz: NDArray[np.float32], valid: NDArray[np.bool_] | None = None
) -> ObservationClip:
    players = np.broadcast_to(
        np.asarray([[[1.4, 11.1, 0.8]], [[-2.0, -8.0, 0.9]]], dtype=np.float32),
        (2, FRAMES, 3),
    ).copy()
    return ObservationClip(
        "synthetic/contact",
        FRAMES,
        FPS,
        "a" * 64,
        {
            "ball_3d": xyz,
            "ball_3d_valid": np.ones(FRAMES, dtype=bool) if valid is None else valid,
            "player_position": players,
            "player_valid": np.ones((2, FRAMES), dtype=bool),
            "player_kp_3d": np.repeat(players[:, :, None, :], 17, axis=2),
            "player_kp_3d_vis": np.ones((2, FRAMES, 17), dtype=bool),
            "player_track_ids": np.array([10, 20], dtype=np.int32),
        },
        ball_direct_support=np.ones(FRAMES, dtype=bool),
    )


def _detected(
    *candidates: tuple[int, str], player_tracks: tuple[int | None, ...] | None = None
) -> EventStream:
    if player_tracks is None:
        player_tracks = (10,) * len(candidates)
    return EventStream(
        "rule",
        AUTO_SOURCE,
        "fixture-v3",
        "a" * 64,
        FRAMES,
        ((0, FRAMES),),
        tuple(
            StreamEvent(
                GeometryEvent(f"rule:{frame}:{kind}", frame, kind, status="probable"),
                True,
                confidence=1.0,
                evidence={"features": {"player_track_id": player}, "flags": []},
            )
            for (frame, kind), player in zip(candidates, player_tracks, strict=True)
        ),
    )


def test_common_flight_merges_two_automatic_candidates_and_cites_both() -> None:
    xyz = _one_contact((1.4, 11.0, 1.1), ((0.2, 6.0, -0.6), (-2.0, -25.0, 1.4)))
    detected = _detected((17, "shot"), (22, "shot"))
    [row] = refine_contacts(_observed(xyz), detected, PROFILE).events
    assert row.contact.kind == "shot" and row.contact.frame == round(CONTACT)
    evidence = row.evidence["features"]
    assert evidence["refinement_frame"] == pytest.approx(CONTACT, abs=0.2)
    assert evidence["refinement_merged_candidates"] == "rule:17:shot,rule:22:shot"
    assert evidence["refinement_position_m"] == pytest.approx(
        [1.4, 11.0, 1.1], abs=0.03
    )


def test_triangulated_estimated_views_do_not_support_deleting_a_candidate() -> None:
    xyz = _one_contact((1.4, 11.0, 1.1), ((0.2, 6.0, -0.6), (-2.0, -25.0, 1.4)))
    detected = _detected((17, "shot"), (22, "shot"))
    direct: NDArray[np.bool_] = np.ones(FRAMES, dtype=bool)
    direct[19:21] = False  # Valid triangulation from estimated 2D inputs.
    observed = replace(_observed(xyz), ball_direct_support=direct)
    assert observed.arrays["ball_3d_valid"].all()
    assert "ball_3d_estimated" not in observed.arrays
    adjusted = refine_contacts(observed, detected, PROFILE)
    assert adjusted.events == detected.events
    assert any(
        row["reason"] == "trajectory_direct_observation_gap"
        and row["start"] <= 19 < row["stop"]
        for row in adjusted.provenance["unconfirmed_refinement"]
    )


def test_two_rackets_are_preserved_when_a_teammate_can_reach_the_second() -> None:
    origin = (1.4, 11.0, 1.1)
    after = (-2.0, -25.0, 1.4)
    xyz = _one_contact(origin, ((0.2, 6.0, -0.6), after))
    later = 22.5
    seconds = (later - CONTACT) / FPS
    point = tuple(_positions(origin, after, np.array([seconds]))[0])
    frames = np.arange(23, FRAMES)
    # The second racket changes speed only slightly and both detectors cite track 10.
    xyz[frames] = _positions(point, (-2.0, -21.0, 0.9), (frames - later) / FPS)
    observed = _observed(xyz)
    players = observed.arrays["player_position"]
    players[1] = [1.4, 7.8, 1.1]
    observed.arrays["player_kp_3d"][1] = players[1, :, None, :]
    detected = _detected((19, "shot"), (23, "shot"))
    # The second player is farther than the first at the second candidate.
    assert np.linalg.norm(xyz[23] - players[0, 23]) < np.linalg.norm(xyz[23] - players[1, 23])
    assert refine_contacts(observed, detected, PROFILE).events == detected.events


@pytest.mark.parametrize("other_track", [20, None], ids=["different", "unassigned"])
def test_common_flight_keeps_a_pair_without_incompatible_travel_times(
    other_track: int | None,
) -> None:
    xyz = _one_contact((1.4, 11.0, 1.1), ((0.2, 6.0, -0.6), (-2.0, -25.0, 1.4)))
    detected = _detected((17, "shot"), (22, "shot"), player_tracks=(10, other_track))
    adjusted = refine_contacts(_observed(xyz), detected, PROFILE)
    assert adjusted.events == detected.events


@pytest.mark.parametrize(
    ("distance_m", "plausible_tracks"), [(6.4, ()), (6.5, ()), (6.6, (10, 20))]
)
def test_different_players_use_the_existing_reconstruction_speed_limit(
    distance_m: float, plausible_tracks: tuple[int, ...]
) -> None:
    # Six frames at 60 fps allow 6.5 m of travel at the reconstruction limit.
    xyz: NDArray[np.float32] = np.zeros((FRAMES, 3), dtype=np.float32)
    xyz[23, 2] = distance_m
    scene = _observed(xyz).hitter_scene()
    track = _Trajectory(
        xyz.astype(np.float64), scene.ball_valid, scene.fps, scene.players, PROFILE, None
    )
    first, second = _detected((17, "shot"), (23, "shot"), player_tracks=(10, 20)).events
    assert _compatible_racket_tracks(track, first, second) == plausible_tracks


@pytest.mark.parametrize("missing", [True, False], ids=["3d-gap", "unexplained-motion"])
def test_unconfirmed_observations_preserve_the_detector_candidates(
    missing: bool,
) -> None:
    xyz = _one_contact((1.4, 11.0, 1.1), ((0.2, 6.0, -0.6), (-2.0, -25.0, 1.4)))
    detected = _detected((17, "shot"), (22, "shot"))
    valid: NDArray[np.bool_] = np.ones(FRAMES, dtype=bool)
    if missing:
        valid[17:23] = False
        xyz[~valid] = np.nan
    else:
        xyz[17:23, 2] = [3, -3, 3, -3, 3, -3]
    adjusted = refine_contacts(_observed(xyz, valid), detected, PROFILE)
    assert adjusted.events == detected.events
    gaps = adjusted.provenance["unconfirmed_refinement"]
    assert [(r["source_event_id"], r["start"], r["stop"]) for r in gaps] == [
        ("rule:17:shot", 15, 20), ("rule:22:shot", 20, 25),
    ]
    reason = gaps[0]["reason"]
    if missing:
        assert reason == "trajectory_missing_3d"
    else:
        assert reason in {"trajectory_residual_too_large", "trajectory_flights_disagree"}
    track = replace(_observed(xyz, valid).trajectory(valid), refinement_gaps=tuple(
        (row["start"], row["stop"], row["reason"]) for row in gaps
    ))
    context = FlightEvidence(track, (), PROFILE, corroborate=False)
    assert context.tracking_hold(10, 29) == reason


def test_two_supported_contacts_survive_a_short_intervening_flight() -> None:
    times = (np.arange(FRAMES) - CONTACT) / FPS
    half = 0.11
    center = (1.4, 9.6, PROFILE.ball_radius_m)
    approach = (0.0, -17.0, -6.0)
    leave = (0.0, -10.0, 3.4)
    shot_xyz = tuple(_positions(center, approach, np.array([-half]))[0])
    xyz: NDArray[np.float32] = np.zeros((FRAMES, 3), dtype=np.float32)
    early, late = times < -half, times >= 0
    middle = ~(early | late)
    xyz[early] = _positions(shot_xyz, (0.0, 6.0, -0.6), times[early] + half)
    xyz[middle] = _positions(center, approach, times[middle])
    xyz[late] = _positions(center, leave, times[late])
    detected = _detected(
        (round(CONTACT - half * FPS), "shot"), (round(CONTACT), "bounce")
    )
    adjusted = refine_contacts(_observed(xyz), detected, PROFILE)
    assert [row.contact.kind for row in adjusted.events] == ["shot", "bounce"]
    assert all(
        "refinement_merged_candidates" not in row.evidence["features"]
        for row in adjusted.events
    )


def test_nearby_bounce_candidates_keep_their_frames() -> None:
    xyz = _one_contact(
        (1.4, 9.1, PROFILE.ball_radius_m), ((1.2, -11.0, -7.0), (1.0, -8.0, 4.4))
    )
    detected = _detected((17, "bounce"), (22, "bounce"))
    adjusted = refine_contacts(_observed(xyz), detected, PROFILE)
    assert [(row.contact.frame, row.contact.kind) for row in adjusted.events] == [
        (17, "bounce"), (22, "bounce")
    ]
    assert all(
        "refinement_merged_candidates" not in row.evidence["features"]
        for row in adjusted.events
    )


def test_certain_bounce_requires_two_direct_views_at_every_support_frame() -> None:
    xyz = _one_contact(
        (1.4, 9.1, PROFILE.ball_radius_m), ((1.2, -11.0, -7.0), (1.0, -8.0, 4.4))
    )
    detected = _detected((round(CONTACT), "bounce"))
    observed = _observed(xyz)
    [certain] = refine_contacts(observed, detected, PROFILE).events
    [probable] = refine_contacts(
        replace(observed, ball_direct_support=None), detected, PROFILE
    ).events
    assert certain.contact.status == "certain" and probable.contact.status == "probable"
    assert certain.contact.frame == probable.contact.frame == round(CONTACT)
