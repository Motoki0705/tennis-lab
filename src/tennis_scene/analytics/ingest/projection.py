"""Build a condition's Auto input from explicitly selected observations and contacts."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from src.tennis_scene.analytics.ball_observation import (
    assembly_observation_pins,
    ball_observation_pin,
)
from src.tennis_scene.analytics.contact_refinement import (
    RefinementRules,
    refine_contacts,
)
from src.tennis_scene.analytics.events import (
    REFINED_SOURCE,
    coverage_intervals,
    stream_coverage,
)
from src.tennis_scene.analytics.geometry import BallTrajectory
from src.tennis_scene.analytics.ingest.auto import AutoClip
from src.tennis_scene.analytics.point_outcome.auto_point import (
    replay_contacts,
    rule_stream,
)
from src.tennis_scene.analytics.profiles import CourtNetProfile
from src.tennis_scene.ball_events.rules import EventKind


def project_auto_clip(
    clip: AutoClip,
    *,
    trajectory: BallTrajectory | None = None,
    contacts: Sequence[tuple[int, EventKind]] | None = None,
) -> AutoClip:
    """Recompute the detector or replay exactly the selected coarse contacts."""
    observed = clip.observed
    provenance = dict(clip.provenance)
    if trajectory is not None:
        if (
            trajectory.positions.dtype != np.float32
            or trajectory.fps != observed.fps
            or len(trajectory.valid) != observed.frames
            or trajectory.event_coverage is not None
        ):
            raise ValueError("Replacement ball data must use the clip frame axis without event coverage")
        positions = trajectory.positions.copy()
        valid = trajectory.valid.copy()
        positions.setflags(write=False)
        valid.setflags(write=False)
        estimated = None if trajectory.estimated is None else trajectory.estimated.copy()
        if estimated is not None:
            estimated.setflags(write=False)
        ball_pin = ball_observation_pin(observed.assembly_sha256, positions, valid, estimated)
        original = ball_observation_pin(
            observed.assembly_sha256, observed.arrays["ball_3d"], observed.arrays["ball_3d_valid"],
            observed.arrays.get("ball_3d_estimated"),
        )
        if ball_pin != original:
            provenance["ball_observation_projection"] = ball_pin
        observed = replace(
            observed,
            arrays={
                **observed.arrays, "ball_3d": positions, "ball_3d_valid": valid,
                "ball_3d_estimated": estimated,
            },
            projected_ball_sha256=assembly_observation_pins(provenance).get(
                "ball_observation_sha256"
            ),
        )

    if contacts is None and clip.stream.producer == REFINED_SOURCE:
        stream = clip.stream
        if observed.observation_sha256 != stream.input_sha256:
            configuration = stream.provenance["configuration"]
            stream = refine_contacts(
                observed,
                rule_stream(observed),
                CourtNetProfile.from_record(configuration["profile"]),
                RefinementRules(**configuration["rules"]),
                expected_players=configuration.get("expected_players"),
            )
    else:
        stream = replay_contacts(observed, contacts)
    provenance["unlabelable_intervals"] = [
        {"start": start, "end": end - 1}
        for start, end in coverage_intervals(~stream_coverage(stream))
    ]
    return replace(clip, observed=observed, stream=stream, provenance=provenance)
