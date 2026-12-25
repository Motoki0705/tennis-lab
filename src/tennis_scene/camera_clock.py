"""Estimate how the cameras' clocks drift apart and sample 2D tracks at one instant.

``sync.json`` holds one constant offset per camera, and the clip export takes the
nearest source frame. Both leave the views of a clip frame up to a few frames apart.
The rounding follows from the export's own rule. The annotated ball measures the
remaining delay, one straight line per camera over the whole match.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.ball_positions import STATES, BallPositionObservations
from src.tennis_scene.human_annotation.timeline import source_frame_index
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.utils.geometry.triangulation import (
    PinholeCamera,
    project_multiview,
    triangulate_multiview,
)

LOG = logging.getLogger(__name__)

ClockStatus = Literal[
    "applied",
    "insufficient_data",
    "not_converged",
    "imprecise",
    "not_linear",
    "not_improved",
]
FloatArray: TypeAlias = NDArray[np.float64]
BoolArray: TypeAlias = NDArray[np.bool_]

_CLIP_TIMING = ("num_frames", "fps", "global_start_sec")
_CAMERA_TIMING = (
    "camera_id",
    "offset_sec",
    "source_fps",
    "source_frame_start",
    "source_frame_end",
)
_MIN_VIEWS = 3
_MIN_CLIP_FRAMES = 60
_MIN_CLIPS = 6
_MAX_ACCELERATION_PX = 8.0  # Leaves hits, bounces and annotation jumps out of the fit.
_HUBER_PX = 4.0
_CONVERGED_FRAMES = 0.01  # Under 1 cm for a ball at 50 m/s.
_MAX_CI95_FRAMES = 0.25
_MAX_CLIP_DEVIATION_FRAMES = 0.5
_MAX_DEVIATING_CLIPS = 0.10
_MIN_IMPROVED_CLIPS = 2 / 3


@dataclass(frozen=True)
class ClockClip:
    """The ball of one clip, with the synchronized time assigned to every frame."""

    clip_id: str
    fps: float
    frame_times: FloatArray  # view, frame. Seconds on the match timeline.
    uv: FloatArray  # view, frame, 2
    # Only positions read from the camera's own image. A position inferred from the
    # other views carries their clocks and would hide the delay.
    observed: BoolArray  # view, frame
    cameras: tuple[PinholeCamera, ...]


@dataclass(frozen=True)
class CameraClock:
    """Delay of each camera behind the first one: ``offset_sec + rate * time``.

    The delay adds to the camera's ``offset_sec`` in ``sync.json``. The reference
    camera has zero delay, so scene time is the capture time of its frames.
    """

    camera_ids: tuple[str, ...]
    status: ClockStatus
    offset_sec: tuple[float, ...]
    rate: tuple[float, ...]
    report: dict[str, Any]

    def __post_init__(self) -> None:
        views = len(self.camera_ids)
        if (
            views < 2
            or len(self.offset_sec) != views
            or len(self.rate) != views
            or not np.isfinite((*self.offset_sec, *self.rate)).all()
            or self.offset_sec[0] != 0
            or self.rate[0] != 0
        ):
            raise ValueError("A camera clock needs one finite line per camera")

    @property
    def applied(self) -> bool:
        return self.status == "applied"

    def document(self) -> dict[str, Any]:
        return {
            "schema": "tennis_scene.camera_clock",
            "schema_version": 1,
            "reference_camera": self.camera_ids[0],
            "camera_ids": list(self.camera_ids),
            "status": self.status,
            "offset_sec": list(self.offset_sec),
            "rate": list(self.rate),
            "report": self.report,
        }

    @classmethod
    def from_document(cls, document: Mapping[str, Any]) -> CameraClock:
        clock = cls(
            tuple(document["camera_ids"]),
            document["status"],
            tuple(document["offset_sec"]),
            tuple(document["rate"]),
            document["report"],
        )
        if clock.document() != document:
            raise ValueError("Unsupported camera clock document")
        return clock

    def for_clip(self, manifest: Mapping[str, Any]) -> ClipClock:
        """Bind the match clock to the source frames that the export selected."""
        if tuple(manifest["camera_ids"]) != self.camera_ids:
            raise ValueError("Camera clock and clip camera order differ")
        return ClipClock(
            {
                "clock_sha256": document_digest(self.document()),
                "status": self.status,
                "reference_camera": self.camera_ids[0],
                "offset_sec": list(self.offset_sec),
                "rate": list(self.rate),
                "timing": {
                    **{key: manifest[key] for key in _CLIP_TIMING},
                    "cameras": [
                        {key: camera[key] for key in _CAMERA_TIMING}
                        for camera in manifest["cameras"]
                    ],
                },
            }
        )


@dataclass(frozen=True)
class ClipClock:
    """The match clock with one clip's timing, stored beside every result that uses it."""

    document: dict[str, Any]

    @property
    def applied(self) -> bool:
        return bool(self.document["status"] == "applied")

    def frame_positions(self) -> FloatArray:
        """Fractional frame of each view at the reference camera's frame times.

        Times outside a view's frames are NaN. Without an accepted clock every view
        keeps its own frame.
        """
        timing = self.document["timing"]
        if not self.applied:
            frames: FloatArray = np.arange(timing["num_frames"], dtype=np.float64)
            return np.tile(frames, (len(timing["cameras"]), 1))
        return _positions(
            synchronized_frame_times(timing),
            np.asarray(self.document["offset_sec"]),
            np.asarray(self.document["rate"]),
        )

    def shared_frames(self, visible: BoolArray) -> int:
        """Frames of the clip before two views of the ball can no longer be compared.

        Every view ends at the same frame number, not at the same time. The last
        reference times can lie after another view's footage. A ball seen in that
        frame by two views (``visible``, views by frames) then lacks a second view of
        that instant, although no view lost it.
        """
        filmed = visible & np.isfinite(self.frame_positions())
        ended = (visible.sum(axis=0) >= 2) & (filmed.sum(axis=0) < 2)
        shared = np.flatnonzero(~ended)
        if not shared.size:
            raise ValueError("The views of the ball share no footage in this clip")
        return int(shared[-1]) + 1

    def sample(
        self, uv: NDArray[np.float32], usable: BoolArray
    ) -> tuple[NDArray[np.float32], BoolArray]:
        """Move one 2D point per view and frame to the reference camera's times.

        A view supports a frame only if that frame and both frames around the
        sampled instant are usable, so valid 3D still implies usable input frames.
        """
        if not self.applied:
            return uv, usable
        rows = [
            sample_between_frames(*view)
            for view in zip(uv, usable, self.frame_positions(), strict=True)
        ]
        used = np.stack([row[1] for row in rows]) & usable
        return np.where(used[..., None], np.stack([row[0] for row in rows]), 0).astype(
            np.float32
        ), used


def ball_camera_clock(assembly: Mapping[str, Any]) -> dict[str, Any] | None:
    """Clock behind the annotated ball of a saved scene; None before clocks existed."""
    external = assembly["payload"]["metadata"].get("external_ball")
    clock: dict[str, Any] | None = external.get("camera_clock") if external else None
    return clock


def synchronized_frame_times(timing: Mapping[str, Any]) -> FloatArray:
    """Match time of the source frame that the export chose for each clip frame."""
    frames, fps, start = (timing[key] for key in _CLIP_TIMING)
    rows = []
    for camera in timing["cameras"]:
        name, offset, source_fps, first, last = (camera[key] for key in _CAMERA_TIMING)
        indices = [
            source_frame_index(
                start + k / fps, offset_sec=offset, fps=source_fps, frame_count=last + 1
            )
            for k in range(frames)
        ]
        if (indices[0], indices[-1]) != (first, last) or None in indices:
            raise ValueError(
                f"{name}: exported source frames differ from the synchronized timeline"
            )
        rows.append(np.asarray(indices, np.float64) / source_fps - offset)
    return np.stack(rows)


def clock_clip(
    manifest: Mapping[str, Any],
    balls: BallPositionObservations,
    cameras: tuple[PinholeCamera, ...],
) -> ClockClip:
    """Collect the clock evidence of one clip from its ball annotation."""
    camera_ids = tuple(manifest["camera_ids"])
    if (
        balls.camera_ids != camera_ids
        or tuple(camera.camera_id for camera in cameras) != camera_ids
    ):
        raise ValueError("Ball annotation, cameras and clip camera order differ")
    return ClockClip(
        manifest["clip_id"],
        manifest["fps"],
        synchronized_frame_times(manifest),
        balls.triangulation_uv.astype(np.float64),
        balls.usable & (balls.status == STATES.index("observed")),
        cameras,
    )


def _interval(
    positions: FloatArray,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Frames around each position, the same frame twice for an exact position."""
    low = np.floor(positions).astype(np.int64)
    return low, np.where(positions - low < 1e-6, low, low + 1)


def sample_between_frames(
    values: NDArray[np.floating[Any]], valid: BoolArray, positions: FloatArray
) -> tuple[FloatArray, BoolArray]:
    """Interpolate linearly between two adjacent valid frames, never beyond them.

    ``values`` has shape (frames, ..., channels), ``valid`` (frames, ...).
    """
    known = np.isfinite(positions)
    low, high = _interval(np.where(known, positions, 0))
    fraction = np.where(known, positions - low, 0)
    shape = (-1,) + (1,) * (valid.ndim - 1)
    usable = valid[low] & valid[high] & known.reshape(shape)
    weight = np.where(high > low, fraction, 0).reshape(*shape, 1)
    sampled = values[low] * (1 - weight) + values[high] * weight
    return np.where(usable[..., None], sampled, 0.0), usable


def _positions(times: FloatArray, offset: FloatArray, rate: FloatArray) -> FloatArray:
    frames: FloatArray = np.arange(times.shape[1], dtype=np.float64)
    wanted = times[0] + offset[:, None] + rate[:, None] * times[0]
    rows = [
        np.asarray(np.interp(target, own, frames, left=np.nan, right=np.nan))
        for target, own in zip(wanted[1:], times[1:], strict=True)
    ]
    return np.stack([frames, *rows])


def _sample_views(
    uv: FloatArray, usable: BoolArray, positions: FloatArray
) -> tuple[FloatArray, BoolArray]:
    """Sampled points with the frame axis first, as the triangulation expects."""
    views = [
        sample_between_frames(*view) for view in zip(uv, usable, positions, strict=True)
    ]
    return np.stack([v[0] for v in views], 1), np.stack([v[1] for v in views], 1)


def _steady(clip: ClockClip) -> BoolArray:
    """Frames whose pixels keep nearly the same velocity through both neighbors."""
    result = np.zeros_like(clip.observed)
    triple = clip.observed[:, 2:] & clip.observed[:, 1:-1] & clip.observed[:, :-2]
    bend = np.linalg.norm(
        clip.uv[:, 2:] - 2 * clip.uv[:, 1:-1] + clip.uv[:, :-2], axis=-1
    )
    result[:, 1:-1] = triple & (bend < _MAX_ACCELERATION_PX)
    return result


@dataclass(frozen=True)
class _Normal:
    """Normal equations of one clip for a small extra delay (frames) per view."""

    matrix: FloatArray
    vector: FloatArray
    frames: int


def _normal_equations(clip: ClockClip, offset: FloatArray, rate: FloatArray) -> _Normal:
    positions = _positions(clip.frame_times, offset, rate)
    uv, usable = _sample_views(clip.uv, clip.observed, positions)
    _, steady = _sample_views(clip.uv, _steady(clip), positions)
    # Every view of a selected frame must be steady; a missing view is allowed.
    selected = (usable.sum(1) >= _MIN_VIEWS) & (steady | ~usable).all(1)
    uv, usable = uv[selected], usable[selected]
    matrices = np.stack([camera.matrix for camera in clip.cameras])
    views = len(matrices)
    empty = _Normal(np.zeros((views, views)), np.zeros(views), 0)
    if not len(uv):
        return empty
    fit = triangulate_multiview(
        uv, usable.astype(np.float64), matrices, min_score=0.0, refinement_steps=4
    )
    keep = fit.valid
    uv, usable, points = uv[keep], usable[keep], fit.points[keep]
    if not len(uv):
        return empty
    # Take the velocity from the frames outside the sampled interval. Sharing the
    # sampled frames would correlate its annotation noise with the residual and
    # bias the delay. Steady frames always have these neighbors.
    low, high = _interval(np.nan_to_num(positions[:, selected][:, keep]))
    index = np.arange(views)[:, None]
    before, after = np.maximum(low - 1, 0), np.minimum(high + 1, clip.uv.shape[1] - 1)
    velocity = (clip.uv[index, after] - clip.uv[index, before]) / (
        (after - before)[..., None]
    )
    velocity = np.where(usable[..., None], velocity.transpose(1, 0, 2), 0.0)
    projected, depth = project_multiview(points, matrices)
    residual = np.where(usable[..., None], uv - projected, 0.0)
    jacobian = (
        matrices[None, :, :2, :3] - projected[..., None] * matrices[None, :, 2:3, :3]
    ) / depth[..., None, None]
    jacobian = np.where(usable[..., None, None], jacobian, 0.0)
    # Remove the part of each delay that moving the 3D point would absorb.
    coupling = np.einsum("nvai,nva->niv", jacobian, velocity)
    information = np.einsum("nvai,nvaj->nij", jacobian, jacobian)
    absorbed = np.einsum(
        "niv,niw->nvw", coupling, np.linalg.solve(information, coupling)
    )
    curvature = -absorbed
    curvature[:, np.arange(views), np.arange(views)] += (velocity**2).sum(-1)
    size = np.sqrt((residual**2).sum((1, 2)) / usable.sum(1))
    weight = np.minimum(1.0, _HUBER_PX / np.maximum(size, 1e-9))
    return _Normal(
        np.einsum("n,nvw->vw", weight, curvature),
        -np.einsum("n,nva,nva->v", weight, velocity, residual),
        len(uv),
    )


@dataclass(frozen=True)
class _Line:
    offset: FloatArray
    rate: FloatArray
    normals: tuple[_Normal, ...]


def _solve_line(
    normals: Sequence[_Normal], times: FloatArray, scale: float
) -> FloatArray:
    """Common line (delay at the first clip, change over ``scale``) in frames."""
    free = len(normals[0].vector) - 1
    matrix = np.zeros((2 * free, 2 * free))
    vector = np.zeros(2 * free)
    for normal, time in zip(normals, times / scale, strict=True):
        basis = np.kron([1.0, time], np.eye(free))
        matrix += basis.T @ normal.matrix[1:, 1:] @ basis
        vector += basis.T @ normal.vector[1:]
    return np.asarray(np.linalg.solve(matrix, vector)).reshape(2, free)


def _fit_line(clips: Sequence[ClockClip], scale: float) -> _Line:
    views = len(clips[0].cameras)
    offset, rate = np.zeros(views), np.zeros(views)
    times = np.asarray([clip.frame_times[0].mean() for clip in clips])
    fps = clips[0].fps
    for _ in range(15):
        normals = tuple(_normal_equations(clip, offset, rate) for clip in clips)
        step = _solve_line(normals, times, scale)
        offset[1:] += step[0] / fps
        rate[1:] += step[1] / fps / scale
        if np.abs(step).max() < _CONVERGED_FRAMES:
            return _Line(offset, rate, normals)
    raise np.linalg.LinAlgError("The camera clock fit did not converge")


def _clip_deviation(normal: _Normal) -> FloatArray:
    """Delay in frames that the line leaves in one clip, NaN where it is unknown.

    A camera without the ball has no delay to measure. Without the reference
    camera, a common delay of the others only moves the ball along its path.
    """
    matrix, vector = normal.matrix[1:, 1:], normal.vector[1:]
    deviation: FloatArray = np.full(len(vector), np.nan)
    seen = np.diagonal(matrix) > 0
    if normal.matrix[0, 0] > 0:
        deviation[seen] = np.linalg.solve(matrix[np.ix_(seen, seen)], vector[seen])
    return deviation


def _errors(clip: ClockClip, positions: FloatArray) -> tuple[FloatArray, BoolArray]:
    uv, usable = _sample_views(clip.uv, clip.observed, positions)
    usable &= (usable.sum(1) >= _MIN_VIEWS)[:, None]
    fit = triangulate_multiview(
        uv,
        usable.astype(np.float64),
        np.stack([camera.matrix for camera in clip.cameras]),
        min_score=0.0,
    )
    usable &= fit.valid[:, None]
    return np.linalg.norm(np.nan_to_num(fit.reprojected) - uv, axis=-1), usable


def _held_out(clips: Sequence[ClockClip], scale: float) -> dict[str, Any]:
    """Score each half of the clips with the line fitted to the other half."""
    before, after, improved = [], [], 0
    for fold in (0, 1):
        line = _fit_line(clips[1 - fold :: 2], scale)
        for clip in clips[fold::2]:
            frames: FloatArray = np.arange(clip.uv.shape[1], dtype=np.float64)
            old, old_used = _errors(clip, np.tile(frames, (len(clip.cameras), 1)))
            new, new_used = _errors(
                clip, _positions(clip.frame_times, line.offset, line.rate)
            )
            same = (old_used == new_used).all(1)[:, None] & old_used
            before.append(old[same])
            after.append(new[same])
            improved += bool(np.median(new[same]) < np.median(old[same]))
    uncorrected, corrected = np.concatenate(before), np.concatenate(after)
    return {
        "observations": len(corrected),
        "clips": len(clips),
        "improved_clips": improved,
        "reprojection_px": {
            name: {
                "p50": round(float(np.percentile(values, 50)), 4),
                "p95": round(float(np.percentile(values, 95)), 4),
            }
            for name, values in (("before", uncorrected), ("after", corrected))
        },
    }


def estimate_camera_clock(clips: Sequence[ClockClip]) -> CameraClock:
    """Fit one line per camera and accept it only if held-out clips confirm it."""
    if not clips:
        raise ValueError("Camera clock estimation requires clips")
    camera_ids = tuple(camera.camera_id for camera in clips[0].cameras)
    if any(
        tuple(camera.camera_id for camera in clip.cameras) != camera_ids
        or clip.fps != clips[0].fps
        for clip in clips
    ):
        raise ValueError("Camera clock clips must share their cameras and frame rate")
    views, fps = len(camera_ids), clips[0].fps
    ordered = sorted(clips, key=lambda clip: (clip.frame_times[0, 0], clip.clip_id))
    zero = np.zeros(views)
    starts = [(clip, _normal_equations(clip, zero, zero)) for clip in ordered]
    starts = [row for row in starts if row[1].frames >= _MIN_CLIP_FRAMES]
    used = [clip for clip, _ in starts]
    seen = np.array([np.diagonal(normal.matrix) > 0 for _, normal in starts])
    seen = seen.reshape(-1, views)
    report: dict[str, Any] = {
        "clips": len(clips),
        "used_clips": len(used),
        "camera_clips": dict(zip(camera_ids, seen.sum(0).tolist(), strict=True)),
        "limits": {
            "min_clips": _MIN_CLIPS,
            "max_ci95_frames": _MAX_CI95_FRAMES,
            "max_clip_deviation_frames": _MAX_CLIP_DEVIATION_FRAMES,
            "max_deviating_clips": _MAX_DEVIATING_CLIPS,
            "min_improved_clips": _MIN_IMPROVED_CLIPS,
        },
    }

    def result(status: ClockStatus, line: _Line | None = None) -> CameraClock:
        accepted = line if status == "applied" else None
        if status == "applied":
            LOG.info("Camera clock applied: %s", report["cameras"])
        else:
            LOG.warning(
                "Camera clock not applied (%s): views keep their own frames", status
            )
        return CameraClock(
            camera_ids,
            status,
            (0.0,) * views if accepted is None else tuple(accepted.offset.tolist()),
            (0.0,) * views if accepted is None else tuple(accepted.rate.tolist()),
            report,
        )

    # Each half of the held-out check fits its own line, so both need every camera.
    if min(seen[half::2].sum(0).min() for half in (0, 1)) < _MIN_CLIPS // 2:
        return result("insufficient_data")
    times = np.asarray([clip.frame_times[0].mean() for clip in used])
    scale = float(max(np.ptp(times), 1.0))
    try:
        line = _fit_line(used, scale)
        # Leave one clip out for an uncertainty that includes clip-to-clip changes.
        jackknife = np.stack(
            [
                _solve_line(
                    line.normals[:i] + line.normals[i + 1 :], np.delete(times, i), scale
                )
                for i in range(len(used))
            ]
        )
        deviation = np.stack([_clip_deviation(normal) for normal in line.normals])
        held_out = _held_out(used, scale)
    except np.linalg.LinAlgError as error:
        report["reason"] = str(error)
        return result("not_converged")
    if np.isnan(deviation).all(0).any():
        return result("insufficient_data")

    def ci95(samples: FloatArray) -> FloatArray:
        spread = ((samples - samples.mean(0)) ** 2).sum(0)
        return np.asarray(1.96 * np.sqrt(spread * (len(used) - 1) / len(used)))

    predicted = jackknife[:, None, 0] + jackknife[:, None, 1] * (times / scale)[:, None]
    worst = ci95(predicted).max(0)
    first, last = times[0], times[-1]
    report["frames"] = sum(normal.frames for normal in line.normals)
    report["cameras"] = {
        camera: {
            "delay_frames": [
                round(float((line.offset[v] + line.rate[v] * t) * fps), 4)
                for t in (first, last)
            ],
            "rate_ppm": round(float(line.rate[v] * 1e6), 3),
            "rate_ci95_ppm": round(
                float(ci95(jackknife[:, 1])[v - 1] / fps / scale * 1e6), 3
            ),
            "max_delay_ci95_frames": round(float(worst[v - 1]), 4),
            "clip_deviation_frames": {
                "median_abs": round(
                    float(np.nanmedian(np.abs(deviation[:, v - 1]))), 4
                ),
                "max_abs": round(float(np.nanmax(np.abs(deviation[:, v - 1]))), 4),
            },
        }
        for v, camera in enumerate(camera_ids)
        if v
    }
    report["time_range_sec"] = [round(float(first), 3), round(float(last), 3)]
    deviating = (np.abs(deviation) > _MAX_CLIP_DEVIATION_FRAMES).any(1)
    report["deviating_clips"] = [
        clip.clip_id for clip, bad in zip(used, deviating, strict=True) if bad
    ]
    report["held_out"] = held_out
    pixels = held_out["reprojection_px"]
    if (worst > _MAX_CI95_FRAMES).any():
        return result("imprecise")
    if deviating.mean() > _MAX_DEVIATING_CLIPS:
        return result("not_linear")
    if pixels["after"]["p50"] >= pixels["before"]["p50"] or held_out[
        "improved_clips"
    ] < _MIN_IMPROVED_CLIPS * len(used):
        return result("not_improved")
    return result("applied", line)
