import numpy as np
from src.tennis_scene.analytics.geometry import BallTrajectory, GeometryEvent, extract_geometry
from src.tennis_scene.analytics.point_outcome.geometry import timing_geometry
from src.tennis_scene.analytics.point_outcome.rules import predict_point
from src.tennis_scene.analytics.profiles import SOFT_TENNIS_STANDARD as profile

fps, shot_frame, bounce_frame = 120.0, 36.25, 120.4
time = (np.arange(140) - shot_frame) / fps
flight = (bounce_frame - shot_frame) / fps
contact = np.array([0.040, -5.0, 1.30])
ground = np.array([-1.0, 4.50, profile.ball_radius_m])
incoming = np.array([-1.2, -12.0, 2.1])
outgoing = (ground - contact) / flight
outgoing[2] += 9.81 * flight / 2
xyz = np.where(time[:, None] < 0, incoming, outgoing) * time[:, None] + contact
xyz[:, 2] -= 9.81 * time**2 / 2
post = time > flight
elapsed = time[post] - flight
xyz[post] = ground + elapsed[:, None] * [outgoing[0] * 0.5, outgoing[1] * 0.5, 3.5]
xyz[post, 2] -= 9.81 * elapsed**2 / 2
xyz[29:44, 0] += 0.011 * np.sin(np.arange(15)*1.4)
xyz[35:38, 0] = np.maximum(xyz[35:38, 0], profile.ball_radius_m + 0.001)
mask = np.ones(len(xyz), dtype=bool)
track = BallTrajectory(xyz, mask, fps, mask)
events = (
    GeometryEvent("serve", 36, "shot", "serve_overhead", frame_uncertainty=1, court_side=-1, status="certain"),
    GeometryEvent("bounce", 120, "bounce", "bounce", frame_uncertainty=1, status="certain"),
)
context = dict(profile=profile, match_format="doubles")
(raw,) = timing_geometry(track, events, **context).shots
(fitted,) = extract_geometry(track, events, **context).shots
print("raw X:", xyz[35:38, 0].tolist(), "radius:", profile.ball_radius_m)
print("raw box:", raw.quality)
print("fit:", fitted.quality["contact"]["fit"]["position_xyz_m"][0], fitted.quality["contact"]["fit"]["error_xyz_m"][0])
print("fit reason:", fitted.quality.get("landing_context_reason"))
assert "line_call_bounds_m" in raw.quality
assert fitted.quality["landing_context_reason"] == "service_box_side_unknown"
outcome = predict_point(track, events, mode="oracle_v4", one_point_per_clip=True, **context)
assert (outcome.winner_side, outcome.hold_reason) == (None, "service_box_side_unknown")
assert outcome.serve_attempts[0].result == "unknown"
print("winner and serve result held")
