"""Read C7's detector evidence once per chunk and produce label-free candidates."""

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from candidate_tracks import BASELINE, MIN_FRAMES, SINGLES, _config
from diagnose import Chunk
from numpy.typing import NDArray
from src.tennis_scene.pipeline.components.ball.selection.multiview import (
    MultiviewCandidates,
    MultiviewSelectionConfig,
    select_multiview_candidates,
)

from src.tennis_scene.evaluation.ball3d.coverage import BallSamples
from src.tennis_scene.pipeline.components.ball.ball_detection import (
    BallDetectionModule,
    BallDetectionOutput,
)
from src.tennis_scene.pipeline.components.ball.ball_points import (
    BallPointsInput,
    BallPointsModule,
    BallPointsOutput,
)
from src.tennis_scene.pipeline.components.ball.ball_reconstruction import (
    reconstruct_ball,
)
from src.tennis_scene.pipeline.components.ball.selection.candidates import (
    BallCandidateDecoder,
)
from src.tennis_scene.unsegmented.ball import (
    load_component,
    load_detector_points,
    triangulate_clip,
)
from src.utils.geometry.triangulation import PinholeCamera

CONDITIONS = {
    "pair-020": MultiviewSelectionConfig(0.20, 2),
    "pair-035": MultiviewSelectionConfig(0.35, 2),
    "triple-020": MultiviewSelectionConfig(0.20, 3),
    "pair-020-temporal": MultiviewSelectionConfig(0.20, 2, temporal_support=True),
    "pair-010-temporal": MultiviewSelectionConfig(0.10, 2, temporal_support=True),
}
CONTROLS = ("baseline", "score-020")


@dataclass(frozen=True, slots=True)
class Observation:
    before: NDArray[np.float32]
    after: NDArray[np.float32]
    observed: NDArray[np.bool_]

    @classmethod
    def from_points(cls, points: BallPointsOutput) -> "Observation":
        return cls(points.selection.before_loess_uv_px, points.uv_px, points.observed)


@dataclass(frozen=True, slots=True)
class ControlView:
    raw_px: NDArray[np.float32]
    argmax_slots: NDArray[np.bool_]
    threshold: NDArray[np.bool_]
    gate: NDArray[np.bool_]
    baseline: Observation
    score_020: Observation


@dataclass(frozen=True, slots=True)
class ChunkResult:
    candidates: MultiviewCandidates
    control_views: tuple[ControlView, ...]
    selections: dict[str, NDArray[np.int64]]
    balls: dict[str, BallSamples]


def replay_controls(
    chunk: Chunk,
    diagnostic_rows: NDArray[np.intp],
    cameras: tuple[PinholeCamera, ...],
) -> tuple[MultiviewCandidates, tuple[ControlView, ...], dict[str, BallSamples]]:
    source = chunk.source
    runtime = _config()
    config = runtime.ball_detection
    if (
        config is None
        or (config.score_threshold, config.trajectory_gate.enabled)
        != BASELINE.camera_setting
        or config.candidates.max_candidates != 8
        or runtime.ball_points.method != "current"
    ):
        raise ValueError("Require the C7 i935 baseline with eight saved peaks")

    decoder = BallCandidateDecoder(0.0, config.subpixel_refine)
    stock = load_detector_points(chunk.store, source, chunk.references)
    lower_score = BallDetectionModule(
        replace(config, score_threshold=SINGLES["score-020"].score)
    )
    point_module = BallPointsModule(runtime.ball_smoothing)
    control_views = []
    lower_points = {}
    peaks, scores, valid = [], [], []

    for camera_id in source.camera_ids:
        node = f"ball_detection/{camera_id}"
        detector = load_component(
            chunk.store,
            node,
            source,
            chunk.references[node],
            BallDetectionOutput,
            "ball_detections",
            2,
        )
        evidence = detector.evidence
        saved = stock[camera_id]
        if (
            evidence is None
            or evidence.config != config.candidates
            or evidence.source_size_wh != source.size
            or detector.camera_id != camera_id
            or saved.camera_id != camera_id
            or saved.source_size_wh != source.size
            or saved.selection.method != "current"
            or len(detector.frame_indices) != chunk.interval.frames
            or not np.array_equal(saved.smoothing.source_observed, detector.observed)
            or not np.array_equal(
                saved.selection.before_loess_uv_px[saved.observed],
                detector.uv_px[saved.observed],
            )
        ):
            raise ValueError(
                f"{source.clip_id}/{camera_id}: incomplete current acceptance evidence"
            )

        # The C7 replay uses exact saved detector coordinates where the gate
        # passed. It recovers the remaining top-1 coordinates from the heatmap.
        decoded = decoder.decode(evidence, 1)
        peak_scores = decoded.scores[:, 0]
        raw_px = np.where(
            detector.observed[:, None], detector.uv_px, decoded.uv_px[:, 0]
        )
        before_gate = peak_scores >= config.score_threshold
        if (
            not np.array_equal(
                peak_scores[detector.observed], detector.confidence[detector.observed]
            )
            or (detector.observed & ~before_gate).any()
        ):
            raise ValueError(
                f"{source.clip_id}/{camera_id}: detector score disagrees with argmax"
            )

        uv, confidence, observed = lower_score._accept_detections(raw_px, peak_scores)
        replay = replace(
            detector,
            uv_px=uv,
            confidence=confidence,
            observed=observed,
            point_kind=observed.astype(np.uint8),
        )
        lower = point_module.process(BallPointsInput(replay, source.size, source.fps))
        lower_points[camera_id] = lower

        # C9 treats two candidates from different native cells as distinct
        # even when both are geometrically near the same reference point.
        cells = evidence.candidate_cells
        heatmaps = evidence.heatmaps
        argmax_slots = np.zeros(cells.shape[:2], bool)
        for start in range(0, len(diagnostic_rows), 32):
            rows = diagnostic_rows[start : start + 32]
            native = heatmaps[rows].reshape(len(rows), -1)
            flat = native.argmax(axis=1)
            if not np.array_equal(
                native[np.arange(len(rows)), flat], peak_scores[rows]
            ):
                raise ValueError(
                    f"{source.clip_id}/{camera_id}: inconsistent native argmax"
                )
            y, x = np.divmod(flat, heatmaps.shape[2])
            argmax_slots[rows] = (cells[rows] == np.column_stack((x, y))[:, None]).all(
                axis=-1
            )

        peaks.append(evidence.candidate_uv_px)
        scores.append(evidence.candidate_scores)
        valid.append(evidence.candidate_valid)
        control_views.append(
            ControlView(
                raw_px,
                argmax_slots,
                before_gate,
                detector.observed,
                Observation.from_points(saved),
                Observation.from_points(lower),
            )
        )

    controls = {}
    for name, rows in zip(CONTROLS, (stock, lower_points), strict=True):
        track = triangulate_clip(
            source,
            rows,
            cameras,
            reprojection_px=BASELINE.reprojection_px,
            min_frames=MIN_FRAMES,
        ).trajectory
        controls[name] = BallSamples(track.positions, track.valid, track.valid)
    candidates = MultiviewCandidates(
        source.camera_ids,
        source.size,
        np.stack(peaks),
        np.stack(scores),
        np.stack(valid),
    )
    return candidates, tuple(control_views), controls


def predict_chunk(
    chunk: Chunk,
    scheduled: NDArray[np.bool_],
    diagnostic_rows: NDArray[np.intp],
    cameras: tuple[PinholeCamera, ...],
    condition_names: Sequence[str],
) -> ChunkResult:
    candidates, controls, balls = replay_controls(chunk, diagnostic_rows, cameras)
    views, frames, _ = candidates.scores.shape
    if scheduled.shape != (frames,) or scheduled.dtype != bool:
        raise ValueError("The prediction schedule must match the source chunk")
    clock = chunk.interval.start_sec + np.arange(frames) / chunk.interval.fps
    boundaries = np.flatnonzero(np.diff(np.r_[False, scheduled, False]))
    selections = {
        name: np.full((views, frames), -1, np.int64) for name in condition_names
    }
    for start, end in zip(boundaries[::2], boundaries[1::2], strict=True):
        part = slice(start, end)
        evidence = MultiviewCandidates(
            candidates.camera_ids,
            candidates.image_size_wh,
            candidates.uv_px[:, part],
            candidates.scores[:, part],
            candidates.valid[:, part],
        )
        for name, slots in selections.items():
            slots[:, part] = select_multiview_candidates(
                evidence, cameras, clock[part], CONDITIONS[name]
            )
    for name, slots in selections.items():
        track = reconstruct_ball(
            candidates.observations(slots),
            cameras,
            fps=chunk.source.fps,
            min_frames=MIN_FRAMES,
            reprojection_px=BASELINE.reprojection_px
            * chunk.source.pixel_threshold_scale,
        ).trajectory
        balls[name] = BallSamples(track.positions, track.valid, track.valid)
    return ChunkResult(candidates, controls, selections, balls)
