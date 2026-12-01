"""Replay the registered 3D candidates from executed detector artifacts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from numpy.typing import NDArray
from src.tennis_scene.evaluation.ball3d.coverage import BallSamples

from src.tasks.ball_refiner_3d.inference.predictor import RefinerPredictor
from src.tennis_scene.analytics.events import coverage_intervals
from src.tennis_scene.ball_events.rules import analyze_ball_events
from src.tennis_scene.configuration.pipeline import PipelineRuntimeConfig
from src.tennis_scene.pipeline.components.ball.ball_detection import (
    BallDetectionModule,
    BallDetectionOutput,
)
from src.tennis_scene.pipeline.components.ball.ball_points import (
    BallPointsInput,
    BallPointsModule,
    BallPointsOutput,
)
from src.tennis_scene.pipeline.components.ball.selection.candidates import (
    BallCandidateDecoder,
)
from src.tennis_scene.pipeline.contracts import ClipSource
from src.tennis_scene.pipeline.input_assembly.observations import gather_balls
from src.tennis_scene.unsegmented.ball import (
    load_component,
    load_detector_points,
    triangulate_clip,
)
from src.tennis_scene.unsegmented.components import runtime_config
from src.utils.geometry.triangulation import (
    PinholeCamera,
    PointTriangulationConfig,
    TriangulatedPoints,
    reject_excessive_speed,
    triangulate_points,
)

REFINER_PIN = "b0d4399c23bf77bac115f46027cee545f99a41e9957c4e605f0eeb73ed16bde0"
MAX_SPEED = 65.0
MIN_FRAMES = 5


@dataclass(frozen=True)
class BallSetting:
    score: float = 0.50
    gate: bool = True
    reprojection_px: float = 20.0
    pair_30: bool = False
    gap_frames: int = 0
    refiner: Literal["off", "coordinates", "gap"] = "off"

    @property
    def camera_setting(self) -> tuple[float, bool]:
        return self.score, self.gate


BASELINE = BallSetting()
SINGLES = {
    "baseline": BASELINE,
    "score-035": replace(BASELINE, score=0.35),
    "score-020": replace(BASELINE, score=0.20),
    "gate-off": replace(BASELINE, gate=False),
    "pair-30": replace(BASELINE, pair_30=True),
    "reproj-30": replace(BASELINE, reprojection_px=30.0),
    "reproj-40": replace(BASELINE, reprojection_px=40.0),
    "linear-3": replace(BASELINE, gap_frames=3),
    "linear-6": replace(BASELINE, gap_frames=6),
    "refiner-coordinates": replace(BASELINE, refiner="coordinates"),
    "refiner-gap-3": replace(BASELINE, gap_frames=3, refiner="gap"),
}


def _camera_points(
    source: ClipSource,
    store: Path,
    refs: Mapping[str, Any],
    cfg: PipelineRuntimeConfig,
    settings: set[tuple[float, bool]],
) -> dict[tuple[float, bool], dict[str, BallPointsOutput]]:
    stock = load_detector_points(store, source, refs)
    result: dict[tuple[float, bool], dict[str, BallPointsOutput]] = {
        key: {} for key in settings
    }
    result[BASELINE.camera_setting] = stock
    if settings == {BASELINE.camera_setting}:
        return result
    config = cfg.ball_detection
    if (
        config is None
        or (config.score_threshold, config.trajectory_gate.enabled)
        != BASELINE.camera_setting
        or config.candidates.max_candidates != 8
        or cfg.ball_points.method != "current"
    ):
        raise ValueError("Require the fixed i935 baseline with eight saved slots")

    detectors = {
        key: BallDetectionModule(
            replace(
                config,
                score_threshold=key[0],
                trajectory_gate=replace(config.trajectory_gate, enabled=key[1]),
            )
        )
        for key in settings | {BASELINE.camera_setting}
    }
    selector = BallPointsModule(cfg.ball_smoothing)
    decoder = BallCandidateDecoder(0.0, config.subpixel_refine)
    for camera in source.camera_ids:
        node = f"ball_detection/{camera}"
        old = load_component(
            store, node, source, refs[node], BallDetectionOutput, "ball_detections", 2
        )
        if old.evidence is None or old.evidence.config != config.candidates:
            raise ValueError(
                f"{source.clip_id}/{camera}: missing fixed detector evidence"
            )
        decoded = decoder.decode(old.evidence, 1)
        scores = decoded.scores[:, 0]
        if not np.array_equal(scores[old.observed], old.confidence[old.observed]):
            raise ValueError(
                f"{source.clip_id}/{camera}: saved confidence differs from argmax"
            )
        raw_px = np.where(old.observed[:, None], old.uv_px, decoded.uv_px[:, 0])
        for key, detector in detectors.items():
            uv, confidence, observed = detector._accept_detections(raw_px, scores)
            accepted = replace(
                old,
                uv_px=uv,
                confidence=confidence,
                observed=observed,
                point_kind=observed.astype(np.uint8),
            )
            points = selector.process(
                BallPointsInput(accepted, source.size, source.fps)
            )
            if key == BASELINE.camera_setting:
                if not (
                    np.array_equal(observed, old.observed)
                    and np.array_equal(uv, old.uv_px)
                    and np.array_equal(points.observed, stock[camera].observed)
                    and np.array_equal(points.uv_px, stock[camera].uv_px)
                    and np.array_equal(points.confidence, stock[camera].confidence)
                ):
                    raise ValueError(
                        f"{source.clip_id}/{camera}: CPU baseline differs from saved detector/selector"
                    )
            else:
                result[key][camera] = points
    return result


def use_relaxed_pairs(
    normal: TriangulatedPoints, relaxed: TriangulatedPoints
) -> TriangulatedPoints:
    use = ~normal.valid & relaxed.valid & (relaxed.inliers.sum(axis=0) == 2)
    return TriangulatedPoints(
        np.where(use[:, None], relaxed.positions, normal.positions),
        normal.valid | use,
        np.where(use, relaxed.reasons, normal.reasons),
        np.where(use[None, :], relaxed.inliers, normal.inliers),
        np.where(use[None, :], relaxed.reprojection_px, normal.reprojection_px),
    )


def fill_short_gaps(
    samples: BallSamples,
    *,
    fps: float,
    max_frames: int,
    contact_frames: tuple[int, ...],
    proposal: NDArray[np.float32] | None = None,
) -> BallSamples:
    """Admit bounded interior estimates with consistent support on both sides."""
    observed = samples.observed
    xyz = samples.positions
    positions, available = xyz.copy(), observed.copy()
    contact: NDArray[np.bool_] = np.zeros(len(observed), bool)
    for frame in contact_frames:
        contact[max(0, frame - 3) : frame + 4] = True
    for start, end in coverage_intervals(~observed):
        count = end - start
        if (
            count > max_frames
            or start < 3
            or end + 3 > len(observed)
            or not observed[start - 3 : start].all()
            or not observed[end : end + 3].all()
            or contact[start:end].any()
        ):
            continue
        before, after = xyz[start - 1], xyz[end]
        speeds = fps * np.stack(
            (
                (before - xyz[start - 3]) / 2,
                (after - before) / (count + 1),
                (xyz[end + 2] - after) / 2,
            )
        )
        magnitude = np.linalg.norm(speeds, axis=1)
        if np.any(magnitude == 0) or np.any(magnitude > MAX_SPEED):
            continue
        direction = speeds / magnitude[:, None]
        if np.min(direction @ direction.T) < np.cos(np.pi / 6):
            continue
        segment = np.linspace(before, after, count + 2, dtype=np.float32)
        if proposal is not None:
            segment[1:-1] = proposal[start:end]
        net_side = segment[:, 1] > 0
        if (
            np.any(segment[:, 2] <= 0.30)
            or np.any(segment[:, 1] == 0)
            or np.any(net_side != net_side[0])
            or np.any(
                np.linalg.norm(np.diff(segment, axis=0), axis=1) * fps > MAX_SPEED
            )
        ):
            continue
        positions[start:end] = segment[1:-1]
        available[start:end] = True
    return BallSamples(positions, observed, available)


@cache
def _refiner(checkpoint: Path) -> RefinerPredictor:
    return RefinerPredictor.from_checkpoint(checkpoint, device="cpu")


@cache
def _config() -> PipelineRuntimeConfig:
    return runtime_config(Path("ckpt"), "cpu")


def _coordinates(
    checkpoint: Path, samples: BallSamples, fps: float
) -> NDArray[np.float32]:
    result = (
        _refiner(checkpoint)
        .predict(
            torch.from_numpy(samples.positions[None]),
            torch.from_numpy(~samples.observed[None]),
            fps=fps,
            seed=42,
            fps_tolerance=0.06,
        )
        .coordinates[0]
        .numpy()
    )
    if (
        result.shape != samples.positions.shape
        or result.dtype != np.float32
        or not np.isfinite(result).all()
    ):
        raise ValueError(
            "Refiner output differs from the chunk clock or coordinate contract"
        )
    return np.asarray(result, dtype=np.float32)


def build_chunk(
    source: ClipSource,
    store: Path,
    refs: Mapping[str, Any],
    cameras: tuple[PinholeCamera, ...],
    checkpoint: Path,
    settings: Mapping[str, BallSetting],
    *,
    verify_geometry: bool = False,
) -> dict[str, BallSamples]:
    if tuple(camera.camera_id for camera in cameras) != source.camera_ids:
        raise ValueError("Detector and fixed geometry use different camera axes")
    points = _camera_points(
        source,
        store,
        refs,
        _config(),
        {value.camera_setting for value in settings.values()},
    )
    observations = {
        key: gather_balls(
            source, {f"ball_{camera}": row for camera, row in rows.items()}
        )
        for key, rows in points.items()
    }

    @cache
    def solve(key: tuple[float, bool], limit: float) -> TriangulatedPoints:
        obs = observations[key]
        return triangulate_points(
            obs.uv_px[:, :, 0, 0],
            obs.visibility(0.0)[:, :, 0, 0],
            cameras,
            config=PointTriangulationConfig(
                limit * source.pixel_threshold_scale, (-0.2, 20.0)
            ),
            confidence=obs.confidence[:, :, 0, 0],
        )

    @cache
    def base(key: tuple[float, bool], limit: float, pair: bool) -> BallSamples:
        raw = solve(key, limit)
        if pair:
            raw = use_relaxed_pairs(raw, solve(key, 30.0))
        track = reject_excessive_speed(raw, fps=source.fps, max_speed_mps=MAX_SPEED)
        valid = track.valid
        if np.count_nonzero(valid) < MIN_FRAMES:
            valid = np.zeros_like(valid)
        return BallSamples(np.where(valid[:, None], track.positions, 0), valid, valid)

    @cache
    def refine(
        key: tuple[float, bool], limit: float, pair: bool
    ) -> NDArray[np.float32]:
        return _coordinates(checkpoint, base(key, limit, pair), source.fps)

    @cache
    def contact_frames(
        key: tuple[float, bool], limit: float, pair: bool
    ) -> tuple[int, ...]:
        samples = base(key, limit, pair)
        events, _ = analyze_ball_events(samples.positions, samples.observed, source.fps)
        return tuple(event.frame for event in events)

    result = {}
    for name, config in settings.items():
        key = config.camera_setting, config.reprojection_px, config.pair_30
        samples = base(*key)
        if config.refiner == "coordinates":
            xyz = np.where(samples.observed[:, None], refine(*key), 0)
            samples = BallSamples(xyz, samples.observed, samples.available)
        if config.gap_frames:
            samples = fill_short_gaps(
                samples,
                fps=source.fps,
                max_frames=config.gap_frames,
                contact_frames=contact_frames(*key),
                proposal=refine(*key) if config.refiner == "gap" else None,
            )
        result[name] = samples
    if verify_geometry:
        original = triangulate_clip(
            source,
            points[BASELINE.camera_setting],
            cameras,
            reprojection_px=20.0,
            min_frames=MIN_FRAMES,
        ).trajectory
        actual = result["baseline"]
        if not (
            np.array_equal(actual.positions, original.positions)
            and np.array_equal(actual.observed, original.valid)
        ):
            raise ValueError("3D baseline does not match the C6 reconstruction")
    return result
