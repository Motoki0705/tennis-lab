"""Measure the camera clock of a published match and its effect on ball and players.

Reads the saved cameras, annotations and detections without changing the match.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.ball_positions import load_ball_positions
from src.tennis_scene.camera_clock import (
    CameraClock,
    clock_clip,
    estimate_camera_clock,
)
from src.tennis_scene.generate_dataset.manifest import ClipManifest
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.multiview_pose.inputs import PoseInputs, SavedPoseInputs
from src.tennis_scene.multiview_pose.reconstruct import reconstruct
from src.tennis_scene.multiview_scene.inputs import read_payload
from src.tennis_scene.multiview_tracking.schema import TrackingConfig
from src.tennis_scene.multiview_tracking.tracking import track
from src.tennis_scene.pipeline.components.ball.annotation_triangulation import (
    triangulate_annotation_positions,
)
from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionOutput,
)
from src.tennis_scene.pipeline.components.people.person_features import (
    PersonPoseFeaturesOutput,
)
from src.tennis_scene.pipeline.imports.external_ball_geometry import (
    SHARED_ALIGNMENT_NODE,
)
from src.tennis_scene.pipeline.storage.scene_source import read_scene_source
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.geometry.triangulation import PinholeCamera, TriangulatedPoints
from src.utils.physics.ball.drag_flight import fit_drag_flight
from src.utils.schema.player import COCO17_BONE_LENGTH_EDGES

_DRAG_PER_M = 0.035  # The analytics value for soft tennis.
_CONTACT_MARGIN = 2
_FLIGHT_FRAMES = (15, 60)
_LARGE_ERROR_PX = 40.0
_TURN_WINDOW = 9
_TURN_SEARCH = 5.0
_BONES = np.asarray(COCO17_BONE_LENGTH_EDGES)


@dataclass(frozen=True)
class _SavedClip:
    manifest: dict[str, Any]
    cameras: tuple[PinholeCamera, ...]
    uv: NDArray[np.float32]
    usable: NDArray[np.bool_]
    contacts: tuple[tuple[int, str], ...]


def saved_cameras(store: StoreReader) -> tuple[PinholeCamera, ...]:
    """Aligned cameras of a saved scene, from either node that has held them."""
    node = (
        SHARED_ALIGNMENT_NODE
        if SHARED_ALIGNMENT_NODE in store.references
        else "camera_alignment"
    )
    geometry = store.payload(node)[0]["geometry"]
    return tuple(
        PinholeCamera(
            row["camera_id"],
            *(
                np.array(row[key], np.float64)
                for key in ("intrinsic", "rotation", "translation")
            ),
        )
        for row in geometry["cameras"]
    )


def _quantiles(
    values: NDArray[np.floating], points: tuple[int, ...]
) -> dict[str, float]:
    return {
        f"p{point}": round(float(value), 4)
        for point, value in zip(
            points, np.asarray(np.percentile(values, points)).tolist(), strict=True
        )
    }


def _flight_residuals(
    clip: _SavedClip, trajectory: TriangulatedPoints
) -> list[float | None]:
    """Residual of a drag flight between contacts, or None where it has no fit."""
    fps, valid = clip.manifest["fps"], trajectory.valid
    residuals: list[float | None] = []
    frames = [frame for frame, _ in clip.contacts]
    for first, last in zip(frames[:-1], frames[1:], strict=True):
        start = first + _CONTACT_MARGIN + 1
        stop = min(last - _CONTACT_MARGIN, start + _FLIGHT_FRAMES[1])
        if stop - start < _FLIGHT_FRAMES[0]:
            continue
        fit = (
            fit_drag_flight(
                trajectory.positions[start:stop], fps, drag_per_m=_DRAG_PER_M
            )
            if valid[start:stop].all()
            else None
        )
        residuals.append(None if fit is None else fit.rms_m)
    return residuals


def _speeds(clip: _SavedClip, trajectory: TriangulatedPoints) -> dict[int, float]:
    """Mean speed over the first tenth of a second after each shot (km/h)."""
    fps, speeds = clip.manifest["fps"], {}
    span = round(0.1 * fps)
    for frame, kind in clip.contacts:
        window = slice(frame + _CONTACT_MARGIN, frame + _CONTACT_MARGIN + span + 1)
        points, valid = trajectory.positions[window], trajectory.valid[window]
        if kind == "shot" and len(points) == span + 1 and valid.all():
            speeds[frame] = float(
                np.linalg.norm(points[-1] - points[0]) / span * fps * 3.6
            )
    return speeds


def _turn_offset(uv: NDArray[np.float32], seen: NDArray[np.bool_], frame: int) -> float:
    """Frames from the annotated contact to the turn of one view's pixel track.

    Fits two lines that meet at the turn. NaN if the track has no clear turn.
    """
    times = np.arange(
        max(0, frame - _TURN_WINDOW), min(len(uv), frame + _TURN_WINDOW + 1)
    )
    times = times[seen[times]] - frame
    if (times < -1).sum() < 5 or (times > 1).sum() < 5:
        return np.nan
    best = (np.inf, np.nan, 0.0)
    for turn in np.arange(-_TURN_SEARCH, _TURN_SEARCH + 0.01, 0.25):
        basis = np.stack(
            [np.ones(len(times)), times - turn, np.maximum(times - turn, 0)], axis=1
        )
        line, *_ = np.linalg.lstsq(basis, uv[times + frame], rcond=None)
        error = float(((basis @ line - uv[times + frame]) ** 2).sum(1).mean())
        if error < best[0]:
            best = (error, float(turn), float(np.linalg.norm(line[2])))
    clear = best[0] < 16 and best[2] > 4 and abs(best[1]) < _TURN_SEARCH
    return best[1] if clear else np.nan


def contact_times(
    clips: list[_SavedClip], observed: list[NDArray[np.bool_]], clock: CameraClock
) -> dict[str, Any]:
    """Compare each view's turn of the ball with the annotated contact frame.

    Equal medians after the correction mean that the views agree on one instant.
    A median near zero in the reference camera means that events use its frames.
    """
    raw, corrected = [], []
    for clip, seen in zip(clips, observed, strict=True):
        positions = clock.for_clip(clip.manifest).frame_positions()
        for frame, _ in clip.contacts:
            turns = np.asarray(
                [
                    _turn_offset(uv, row, frame)
                    for uv, row in zip(clip.uv, seen, strict=True)
                ]
            )
            raw.append(turns)
            corrected.append(turns - (positions[:, frame] - frame))
    return {
        name: dict(
            zip(
                clock.camera_ids,
                np.nanmedian(np.stack(rows), axis=0).round(3).tolist(),
                strict=True,
            )
        )
        for name, rows in (("own_frames", raw), ("reference_times", corrected))
    } | {"contacts": np.isfinite(np.stack(raw)).sum(0).tolist()}


def compare_ball(clips: list[_SavedClip], clock: CameraClock) -> dict[str, Any]:
    """Triangulate every clip with and without the clock and compare the results."""
    errors: dict[str, list[NDArray[np.float32]]] = {"before": [], "after": []}
    near: dict[str, list[NDArray[np.float32]]] = {"before": [], "after": []}
    worst = {"before": 0, "after": 0}
    valid = {"before": 0, "after": 0}
    bounce: dict[str, list[float]] = {"before": [], "after": []}
    flights: dict[str, list[float]] = {"before": [], "after": []}
    moved, contact_moved, speed_change, speeds = [], [], [], []
    for clip in clips:
        clip_clock = clock.for_clip(clip.manifest)
        results = {}
        for name, (uv, used) in (
            ("before", (clip.uv, clip.usable)),
            ("after", clip_clock.sample(clip.uv, clip.usable)),
        ):
            results[name] = triangulate_annotation_positions(
                uv, used, clip.cameras
            ).trajectory
        old, new = results["before"], results["after"]
        # Compare the same views and frames. Counts of valid frames show the loss.
        same = (old.inliers == new.inliers).all(0) & old.valid & new.valid
        by_contact: NDArray[np.bool_] = np.zeros(len(same), bool)
        for frame, _ in clip.contacts:
            by_contact[
                max(0, frame - _CONTACT_MARGIN) : frame + _CONTACT_MARGIN + 1
            ] = True
        for name, result in results.items():
            used = result.inliers & same
            errors[name].append(result.reprojection_px[used])
            near[name].append(result.reprojection_px[used & by_contact])
            worst[name] += int(
                ((result.reprojection_px * used).max(0) > _LARGE_ERROR_PX).sum()
            )
            valid[name] += int(result.valid.sum())
        both = old.valid & new.valid
        distance = np.linalg.norm(new.positions - old.positions, axis=1)
        moved.append(distance[both])
        for frame, kind in clip.contacts:
            if both[frame]:
                contact_moved.append(distance[frame])
                if kind == "bounce":
                    for name, result in results.items():
                        bounce[name].append(float(result.positions[frame, 2]))
        for a, b in zip(
            _flight_residuals(clip, old), _flight_residuals(clip, new), strict=True
        ):
            if a is not None and b is not None:
                flights["before"].append(a)
                flights["after"].append(b)
        first, second = _speeds(clip, old), _speeds(clip, new)
        for frame in first.keys() & second.keys():
            speeds.append(first[frame])
            speed_change.append(second[frame] - first[frame])
    return {
        "frames_compared": int(sum(len(row) for row in moved)),
        "valid_frames": valid,
        "reprojection_px": {
            k: _quantiles(np.concatenate(v), (50, 95, 99)) for k, v in errors.items()
        },
        "reprojection_px_near_contacts": {
            k: _quantiles(np.concatenate(v), (50, 95, 99)) for k, v in near.items()
        },
        "frames_above_40_px": worst,
        "moved_m": _quantiles(np.concatenate(moved), (50, 90, 95, 99)),
        "contact_moved_m": _quantiles(np.asarray(contact_moved), (50, 90, 95)),
        "bounces": len(bounce["before"]),
        "bounce_height_m": {
            k: _quantiles(np.asarray(v), (10, 50, 90)) for k, v in bounce.items()
        },
        "flights": len(flights["before"]),
        "flight_residual_m": {
            k: _quantiles(np.asarray(v), (50, 90)) for k, v in flights.items()
        },
        "shots": len(speeds),
        "shot_speed_kmh": _quantiles(np.asarray(speeds), (50,)),
        "shot_speed_change_kmh": _quantiles(np.asarray(speed_change), (5, 50, 95)),
    }


def _read_clip(match: MatchLayout, name: str) -> tuple[_SavedClip, Any]:
    directory = match.clip_dir(name)
    manifest = json.loads(match.clip_json(name).read_text())
    path = match.ball_positions_json(name)
    metadata = json.loads(path.read_text()).get("metadata") or {}
    balls = load_ball_positions(
        path, ClipManifest.load(directory), media_sha256=metadata.get("media_sha256")
    ).observations
    cameras = saved_cameras(StoreReader(match.clip_scene_dir(name) / "scene.json"))
    events = json.loads(match.ball_events_json(name).read_text())["events"]
    contacts = tuple(sorted((event["frame"], event["kind"]) for event in events))
    return (
        _SavedClip(manifest, cameras, balls.triangulation_uv, balls.usable, contacts),
        clock_clip(manifest, balls, cameras),
    )


def _player_summary(inputs: SavedPoseInputs, players_per_side: int) -> dict[str, Any]:
    candidates = reconstruct(inputs.observations)
    tracks = track(
        candidates,
        fps=inputs.observations.source.fps,
        config=TrackingConfig(players_per_side=players_per_side),
    )
    frames: NDArray[np.int64] = np.repeat(
        np.arange(len(tracks.frame_offsets) - 1), np.diff(tracks.frame_offsets)
    )
    variations, jitter, residuals, joints = [], [], [], 0
    for identity in tracks.selection.selected_track_ids:
        rows = np.flatnonzero((tracks.track_ids == identity) & tracks.observed)
        points = tracks.positions_m[rows].astype(np.float64)
        valid = tracks.measured_joints[rows]
        joints += int(valid.sum())
        found = tracks.candidate_indices[rows]
        residuals.append(
            candidates.reprojection_px[found][candidates.reprojection_valid[found]]
        )
        length = np.linalg.norm(
            points[:, _BONES[:, 0]] - points[:, _BONES[:, 1]], axis=-1
        )
        known = valid[:, _BONES[:, 0]] & valid[:, _BONES[:, 1]]
        variations += [
            float(np.std(length[row, i]) / np.mean(length[row, i]))
            for i, row in enumerate(known.T)
            if row.sum() > 50
        ]
        step = np.diff(frames[rows]) == 1
        bend = np.linalg.norm(points[2:] - 2 * points[1:-1] + points[:-2], axis=-1)
        steady = (step[1:] & step[:-1])[:, None] & valid[2:] & valid[1:-1] & valid[:-2]
        jitter.append(bend[steady])
    return {
        "players": len(variations) // len(_BONES),
        "valid_joints": joints,
        "reprojection_px": _quantiles(np.concatenate(residuals), (50, 95)),
        "bone_length_variation": round(float(np.mean(variations)), 4),
        "second_difference_m": round(float(np.concatenate(jitter).mean()), 4),
    }


def compare_players(
    match: MatchLayout, name: str, clock: CameraClock
) -> dict[str, Any]:
    """Rebuild one clip's joints from its saved detections with and without the clock."""
    store = StoreReader(match.clip_scene_dir(name) / "scene.json")
    source = read_scene_source(store.root, store.source)
    inputs = SavedPoseInputs(
        PoseInputs(
            source,
            saved_cameras(store),
            tuple(
                read_payload(
                    store,
                    f"person_detection/{camera}",
                    "person_detections",
                    2,
                    PersonDetectionOutput,
                )
                for camera in source.camera_ids
            ),
            tuple(
                read_payload(
                    store,
                    f"person_pose_features/{camera}",
                    "person_pose_features",
                    2,
                    PersonPoseFeaturesOutput,
                )
                for camera in source.camera_ids
            ),
        ),
        {},
        {},
        ("dino", "vitpose-h"),  # Not used by the reconstruction.
    )
    pins = store.payload("multiview_scene_inputs")[0]["pins"]
    aligned = inputs.at_reference_times(
        clock.for_clip(json.loads(match.clip_json(name).read_text()))
    )
    return {
        "before": _player_summary(inputs, pins["players_per_side"]),
        "after": _player_summary(aligned, pins["players_per_side"]),
    }


def evaluate_match(match: MatchLayout, player_clips: list[str]) -> dict[str, Any]:
    rows = [_read_clip(match, name) for name in match.clip_names()]
    clock = estimate_camera_clock([evidence for _, evidence in rows])
    result: dict[str, Any] = {"clock": clock.document()}
    if clock.applied:
        clips = [clip for clip, _ in rows]
        result["contact_turn_minus_event_frame"] = contact_times(
            clips, [evidence.observed for _, evidence in rows], clock
        )
        result["ball"] = compare_ball(clips, clock)
        result["players"] = {
            name: compare_players(match, name, clock) for name in player_clips
        }
    return result
