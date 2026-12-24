"""Present the saved clip body motion for replay under the match API."""

from __future__ import annotations

from base64 import b64encode
from collections.abc import Mapping, Sequence
from math import ceil, floor
from zlib import decompress

from src.tennis_scene.analytics.body_motion import BodyMotion, compress_blocks
from src.tennis_scene.analytics.contact_form import accepted_contact
from src.tennis_scene.analytics.shot_analysis import StrokeType
from src.tennis_scene.analytics.statistics_attribution import Row
from src.tennis_scene.analytics.statistics_inputs import CanonicalPoint
from src.tennis_web.backend.player_names import display_name
from src.tennis_web.backend.schemas import (
    BodyShape,
    EstimationSource,
    MotionPerson,
    PointBodyTrack,
    PointMotion,
    PointMotionSequence,
    ShotMotion,
    ShotMotionSet,
    ShotPoseUnavailableReason,
)
from src.tennis_web.backend.shot_pose import CourtEnd, CourtEnds, shot_id
from src.tennis_web.backend.shots import ShotProjection
from src.utils.tennis_scoring import Side

MOTION_NOT_EXTRACTED = "body_motion_requires_extraction"
# The toss of a serve starts about a second before the contact.
SHOT_WINDOW_S = (-1.2, 0.6)


def point_end(shots: ShotProjection, point: CanonicalPoint) -> CourtEnd:
    """The court end of pair A that every resolved contact of the point agrees on."""
    ends = [shots.contact_end(shot) for shot in point.shots]
    resolved = {end for end, _, _ in ends if end is not None}
    if len(resolved) > 1 or any(reason == "conflicting_team_ends" for _, _, reason in ends):
        return None, None, "conflicting_team_ends"
    if not resolved:
        return None, None, ends[0][2] if ends else "team_end_unresolved"
    agreed: CourtEnd = next(end for end in ends if end[0] is not None)
    return agreed


def player_sides(shots: ShotProjection) -> dict[str, Side | None]:
    """The scoring side of each player whose pairs all name the same one."""
    sides: dict[str, set[Side | None]] = {}
    for pair in shots.pairs.values():
        for player in pair.player_ids:
            sides.setdefault(player, set()).add(pair.side)
    return {player: next(iter(known)) if len(known) == 1 else None for player, known in sides.items()}


def _body(track: Row) -> BodyShape | None:
    if track["scale"] is None:
        return None
    return BodyShape(scale=track["scale"], joint_offsets=track["joint_offsets_m"])


def _people(
    identities: Sequence[Row], track_id: int, names: Mapping[str, str], sides: Mapping[str, Side | None],
) -> list[MotionPerson]:
    people = []
    for row in sorted(identities, key=lambda row: int(row["start_frame"])):
        if row["local_player_id"] != track_id:
            continue
        player = row["global_player_id"] if row["resolution_status"] == "resolved" else None
        people.append(MotionPerson(
            start_frame=row["start_frame"], end_frame=row["end_frame"], player_id=player,
            display_name=display_name(names, player), side=sides.get(player) if player is not None else None,
        ))
    return people


def point_motion(
    point_id: str, clip: Row, bounds: tuple[int | None, int | None], stored: Row | None, identities: Sequence[Row],
    end: CourtEnd, *, generation: str, source: EstimationSource, names: Mapping[str, str],
    sides: Mapping[str, Side | None],
) -> PointMotion:
    a_end, end_source, end_reason = end
    sequence = None
    reason = MOTION_NOT_EXTRACTED if stored is None else end_reason if a_end is None else None
    if stored is not None and a_end is not None and end_source is not None:
        sequence = PointMotionSequence(
            fps=clip["fps"], frames=stored["frames"], half_turn=a_end == 1, court_end_source=end_source,
            tracks=[
                PointBodyTrack(
                    slot=row["slot"], body=_body(row), people=_people(identities, row["track_id"], names, sides),
                )
                for row in stored["tracks_json"]
            ],
            payload=b64encode(stored["payload"]).decode("ascii"),
        )
    return PointMotion(
        source=source, generation=generation, point_id=point_id, clip_id=clip["clip_id"],
        start_frame=bounds[0], end_frame=bounds[1], missing_reason=reason, sequence=sequence,
    )


def _identity_range(identities: Sequence[Row], track_id: int, frame: int) -> tuple[int, int] | None:
    ranges = [
        (int(row["start_frame"]), int(row["end_frame"])) for row in identities
        if row["local_player_id"] == track_id and row["start_frame"] <= frame < row["end_frame"]
    ]
    return ranges[0] if len(ranges) == 1 else None


def shot_motions(
    rows: Sequence[Row], clips: Mapping[int, Row], stored: Mapping[int, Row],
    identities: Mapping[int, Sequence[Row]], geometries: Mapping[int, Row], ends: CourtEnds, *,
    player_id: str, stroke: StrokeType, unavailable: ShotPoseUnavailableReason | None,
    generation: str, source: EstimationSource,
) -> ShotMotionSet:
    """The hitter's motion around each contact that names a hitter, aligned by its contact time."""
    shots: list[ShotMotion] = []
    blocks: list[BodyMotion] = []
    missing: dict[str, str] = {}
    motions: dict[int, BodyMotion] = {}

    def cut(row: Row) -> tuple[ShotMotion, BodyMotion] | str:
        if row["pose_missing_reason"] is not None:
            return str(row["pose_missing_reason"])
        saved = stored.get(row["clip_id"])
        if saved is None:
            return MOTION_NOT_EXTRACTED
        a_end, _, end_reason = ends(row)
        if a_end is None:
            return end_reason or "team_end_unresolved"
        slot, frame = row["hitter_slot"], row["frame"]
        track = next(item for item in saved["tracks_json"] if item["slot"] == slot)
        if track["track_id"] != row["local_track_id"]:
            raise ValueError(f"Shot pose and body motion name different tracks for event {row['ball_event_id']}")
        shown = _identity_range(identities.get(row["clip_id"], ()), track["track_id"], frame)
        if shown is None:
            return "identity_map_unresolved"
        geometry = geometries.get(row["ball_event_id"])
        contact = accepted_contact(geometry) if geometry is not None else "shot_geometry_missing"
        fps = clips[row["clip_id"]]["fps"]
        fitted = not isinstance(contact, str)
        center = contact[0] * fps if not isinstance(contact, str) else float(frame)
        start = max(shown[0], ceil(center + SHOT_WINDOW_S[0] * fps))
        stop = min(shown[1], floor(center + SHOT_WINDOW_S[1] * fps) + 1)
        if not start <= center <= stop - 1:
            # The slot shows somebody else at the fitted time, a few frames from the annotated one.
            return "identity_map_unresolved"
        motion = motions.get(row["clip_id"])
        if motion is None:
            motion = motions[row["clip_id"]] = BodyMotion.from_block(
                decompress(saved["payload"]), saved["players"], saved["frames"],
            )
        window, body = motion.window(slot, start, stop), _body(track)
        if body is None or not window.valid.any():
            return "body_not_placed"
        return ShotMotion(
            shot_id=shot_id(row["ball_event_id"]), fps=fps, frames=window.frames, start_frame=start,
            contact_index=center - start, contact_time_source="fit" if fitted else "annotation",
            half_turn=a_end == 1, slot=slot, body=body,
        ), window

    for row in rows:
        result = cut(row)
        if isinstance(result, str):
            missing[shot_id(row["ball_event_id"])] = result
        else:
            shots.append(result[0])
            blocks.append(result[1])
    return ShotMotionSet(
        source=source, generation=generation, unavailable_reason=unavailable,
        player_id=player_id, stroke=stroke, window_sec=SHOT_WINDOW_S,
        shots=shots, missing_reason_by_shot=missing, payload=b64encode(compress_blocks(blocks)).decode("ascii"),
    )
