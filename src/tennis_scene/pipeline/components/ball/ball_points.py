"""Select camera-local detector observations and apply the common coordinate LOESS."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.pipeline.components.ball.ball_detection import BallDetectionOutput
from src.tennis_scene.pipeline.components.ball.selection.candidates import (
    BallCandidateDecoder,
)
from src.tennis_scene.pipeline.components.ball.selection.contracts import (
    BallCandidateSet,
    BallPointsMethod,
    CandidateSelection,
    SelectionReason,
    TrackletSearchCounts,
    missing_reasons,
    validate_timestamps,
)
from src.tennis_scene.pipeline.components.ball.selection.tracklet_dp import (
    TrackletDPConfig,
    select_tracklet_dp,
)
from src.tennis_scene.pipeline.components.ball.selection.wasb import (
    WasbConfig,
    select_wasb,
)
from src.tennis_scene.pipeline.contracts import ComponentIO, InputPort
from src.utils.geometry.temporal_smoothing import (
    DEFAULT_TEMPORAL_SMOOTHING,
    TemporalSmoothingConfig,
    TemporalSmoothingResult,
    smooth_2d_coordinates,
    smooth_2d_trajectory,
)

BALL_POINTS_PORT = InputPort("ball_points", 5)


@dataclass(frozen=True)
class BallPointsConfig:
    method: BallPointsMethod
    max_candidates: int
    wasb: WasbConfig
    tracklet_dp: TrackletDPConfig

    def __post_init__(self) -> None:
        if self.method not in ("current", "wasb", "tracklet_dp"):
            raise ValueError("ball_points.method must be current, wasb or tracklet_dp")
        if type(self.max_candidates) is not int or self.max_candidates not in (1, 8):
            raise ValueError("ball_points.max_candidates must be 1 or 8")

    def identity(self) -> dict[str, object]:
        settings: dict[str, object] = {"method": self.method, "max_candidates": self.max_candidates}
        if self.method != "current":
            settings[self.method] = getattr(self, self.method)
        return settings


@dataclass(frozen=True)
class BallPointsInput:
    detections: BallDetectionOutput
    source_size_wh: tuple[int, int]
    fps: float
    decoder: BallCandidateDecoder | None = None
    timestamps_s: NDArray[np.float64] | None = None

    def __post_init__(self) -> None:
        evidence = self.detections.evidence
        if evidence is not None and evidence.source_size_wh != self.source_size_wh:
            raise ValueError("Ball evidence does not match source image size")
        if self.timestamps_s is not None:
            validate_timestamps(self.timestamps_s, len(self.detections.frame_indices))


@dataclass(frozen=True)
class BallPointsV4:
    """The observed-only projection and the fields stored by historical v4."""

    camera_id: str
    source_size_wh: tuple[int, int]
    frame_indices: NDArray[np.int64]
    uv_px: NDArray[np.float32]
    confidence: NDArray[np.float32]
    observed: NDArray[np.bool_]
    smoothing: TemporalSmoothingResult

    def __post_init__(self) -> None:
        n = len(self.frame_indices)
        if (not self.camera_id or n < 1 or self.frame_indices.dtype != np.int64
                or not np.array_equal(self.frame_indices, np.arange(n))):
            raise ValueError("Ball points require a camera and the full source frame axis")
        if len(self.source_size_wh) != 2 or any(type(x) is not int or x < 2 for x in self.source_size_wh):
            raise ValueError("Ball points require source image size")
        if self.uv_px.shape != (n, 2) or self.confidence.shape != (n,) or self.observed.shape != (n,):
            raise ValueError("Ball point array shape mismatch")
        if self.uv_px.dtype != np.float32 or self.confidence.dtype != np.float32 or self.observed.dtype != bool:
            raise TypeError("Ball points require float32 coordinates/confidence and bool observed")
        if not np.isfinite(self.uv_px).all() or not np.isfinite(self.confidence).all():
            raise ValueError("Ball points and confidence must be finite")
        if np.any((self.confidence < 0) | (self.confidence > 1)):
            raise ValueError("Ball point confidence must be in [0,1]")
        if np.any(self.uv_px[~self.observed] != 0) or np.any(self.confidence[~self.observed] != 0):
            raise ValueError("Missing points must have zero coordinates/confidence")
        if not np.array_equal(self.observed, self.smoothing.accepted):
            raise ValueError("Ball observation mask must equal accepted source measurements")
        if not np.array_equal(self.uv_px[self.observed], self.smoothing.coordinates[self.observed]):
            raise ValueError("Accepted ball coordinates must match the smoothing result")


@dataclass(frozen=True)
class BallSelectionDiagnostics:
    method: BallPointsMethod
    candidates: BallCandidateSet | None  # column 0 is the raw top-1 readout
    selected_index: NDArray[np.int64]  # zero-based candidate index or -1
    selected_rank: NDArray[np.int64]  # one-based candidate rank or 0
    reselected: NDArray[np.bool_]
    reason: NDArray[np.uint8]  # SelectionReason
    before_loess_uv_px: NDArray[np.float32]
    timestamps_s: NDArray[np.float64] | None
    search: TrackletSearchCounts | None
    track_start: NDArray[np.bool_] | None  # Initial acquisition and reacquisition for candidate selectors.

    def __post_init__(self) -> None:
        if self.method not in ("current", "wasb", "tracklet_dp"):
            raise ValueError("Unknown ball candidate selection method")
        n = len(self.selected_index)
        for array, shape, dtype in (
            (self.selected_index, (n,), np.int64), (self.selected_rank, (n,), np.int64),
            (self.reselected, (n,), np.bool_), (self.reason, (n,), np.uint8),
            (self.before_loess_uv_px, (n, 2), np.float32),
        ):
            if array.shape != shape or array.dtype != dtype:
                raise ValueError("Ball selection diagnostic shape/dtype mismatch")
        if (np.any(self.selected_index < -1) or not np.array_equal(self.selected_rank, self.selected_index + 1)
                or not np.array_equal(self.reselected, self.selected_index > 0)):
            raise ValueError("Ball selection indices, ranks and reselection disagree")
        if np.any(self.reason > max(SelectionReason)) or not np.isfinite(self.before_loess_uv_px).all():
            raise ValueError("Invalid ball selection reason or coordinates")
        if self.timestamps_s is not None:
            validate_timestamps(self.timestamps_s, n)
        if self.method != "current" and (self.timestamps_s is None or self.candidates is None):
            raise ValueError("Evidence-based selection diagnostics require candidates and source timestamps")
        if (self.search is not None) != (self.method == "tracklet_dp"):
            raise ValueError("Tracklet selection diagnostics require search counts")
        if (self.track_start is not None) != (self.method != "current"):
            raise ValueError("Track starts are required only for evidence-based selection")
        if self.track_start is not None:
            selected = self.selected_index >= 0
            if (self.track_start.shape != (n,) or self.track_start.dtype != np.bool_
                    or np.any(self.track_start & ~selected)
                    or (selected.any() and not self.track_start[selected.argmax()])):
                raise ValueError("Track starts must mark selected observations including the first one")


@dataclass(frozen=True)
class BallPointsOutput(BallPointsV4):
    """Full frame axis with observed geometry and selection diagnostics."""

    selection: BallSelectionDiagnostics

    def __post_init__(self) -> None:
        super().__post_init__()
        indices = self.selection.selected_index
        picked = indices >= 0
        if (indices.shape != self.observed.shape or np.any(picked & ~self.observed)
                or np.any(self.selection.before_loess_uv_px[~self.observed] != 0)):
            raise ValueError("Selected candidates must be observed before LOESS")
        table = self.selection.candidates
        if table is None:
            if picked.any():
                raise ValueError("Selected indices require saved candidates")
            return
        if len(table.scores) != len(indices) or np.any(indices >= table.scores.shape[1]):
            raise ValueError("Selected indices are outside the candidate table")
        if self.selection.method == "current" and self.selection.reselected.any():
            raise ValueError("Current ball points can only select the original argmax")
        frames, slots = np.flatnonzero(picked), indices[picked]
        if not table.eligible[frames, slots].all() or not np.array_equal(self.confidence[picked], table.scores[frames, slots]):
            raise ValueError("Confidence must come from an eligible selected candidate")
        if self.selection.method != "current" and (
            not np.array_equal(picked, self.observed)
            or not np.array_equal(table.eligible.any(axis=1), self.smoothing.source_observed)
            or not np.array_equal(self.selection.before_loess_uv_px[picked], table.uv_px[frames, slots])
        ):
            raise ValueError("Evidence-based observations must correspond to their selected candidates")


class BallPointsModule:
    io = ComponentIO("ball_points", BallPointsInput, BallPointsOutput,
                     {"detections": InputPort("ball_detections", 2)}, BALL_POINTS_PORT.schema, version=BALL_POINTS_PORT.version)

    def __init__(self, config: TemporalSmoothingConfig = DEFAULT_TEMPORAL_SMOOTHING, *,
                 selection: BallPointsConfig | None = None) -> None:
        self.config, self.selection = config, selection

    def _current(
        self, inputs: BallPointsInput, table: BallCandidateSet | None,
    ) -> tuple[TemporalSmoothingResult, NDArray[np.float32], NDArray[np.float32], CandidateSelection]:
        row = inputs.detections
        smoothing = smooth_2d_trajectory(row.uv_px, row.confidence, row.observed,
            fps=inputs.fps, image_size_wh=inputs.source_size_wh, config=self.config)
        accepted = smoothing.accepted
        indices: NDArray[np.int64] = np.full(len(accepted), -1, np.int64)
        reason: NDArray[np.uint8] = np.zeros(len(accepted), np.uint8)
        if table is not None:
            reason = missing_reasons(table)
            eligible = table.eligible[:, 0]
            reason[eligible & ~row.observed] = SelectionReason.LINEAR_GATE
            picked = eligible & accepted
            # Keep the saved detector coordinates for current. The CPU decode
            # is an independent readout and can round differently from CUDA.
            if (np.any(row.observed & ~eligible & (row.confidence > 0))
                    or not np.array_equal(row.confidence[row.observed], table.scores[row.observed, 0])):
                raise ValueError("Decoded argmax scores or threshold disagree with stored detector observations")
            indices[picked] = 0
        reason[accepted] = SelectionReason.CURRENT_ACCEPTED
        reason[smoothing.rejected] = SelectionReason.CONSENSUS_REJECTED
        reason[smoothing.restored_turn] = SelectionReason.CURRENT_RESTORED_TURN
        return (smoothing, np.where(accepted[:, None], row.uv_px, 0),
                np.where(accepted, row.confidence, 0), CandidateSelection(indices, reason))

    def _select(
        self, inputs: BallPointsInput, table: BallCandidateSet | None, config: BallPointsConfig,
    ) -> tuple[TemporalSmoothingResult, NDArray[np.float32], NDArray[np.float32], CandidateSelection]:
        times = inputs.timestamps_s
        if table is None or times is None:
            raise ValueError(f"ball_points.method={config.method} requires saved model evidence, decoder settings and source timestamps")
        if config.method == "wasb":
            choice = select_wasb(table, times, inputs.source_size_wh, config.wasb)
        else:
            choice = select_tracklet_dp(table, times, inputs.source_size_wh, config.tracklet_dp)
        accepted = choice.indices >= 0
        frames, slots = np.flatnonzero(accepted), choice.indices[accepted]
        uv: NDArray[np.float32] = np.zeros((len(times), 2), np.float32)
        scores: NDArray[np.float32] = np.zeros(len(times), np.float32)
        uv[accepted], scores[accepted] = table.uv_px[frames, slots], table.scores[frames, slots]
        coordinates = smooth_2d_coordinates(
            uv, scores, accepted, fps=inputs.fps, image_size_wh=inputs.source_size_wh,
            config=self.config, segment_starts=choice.track_start,
        )
        source_observed = table.eligible.any(axis=1)
        no_consensus: NDArray[np.bool_] = np.zeros(len(times), bool)
        smoothing = TemporalSmoothingResult(
            coordinates.coordinates, source_observed, accepted, source_observed & ~accepted,
            coordinates.interpolated, coordinates.smoothed, no_consensus, no_consensus.copy(),
        )
        return smoothing, uv, scores, choice

    def process(self, inputs: BallPointsInput) -> BallPointsOutput:
        row = inputs.detections
        config = self.selection
        method = "current" if config is None else config.method
        table = None
        if row.evidence is not None:
            if inputs.decoder is not None:
                table = inputs.decoder.decode(row.evidence, 1 if config is None else config.max_candidates)
            elif config is not None:
                raise ValueError("Model ball evidence requires the detector's threshold and subpixel settings")
        if config is None or config.method == "current":
            smoothing, before_loess, scores, choice = self._current(inputs, table)
        else:
            smoothing, before_loess, scores, choice = self._select(inputs, table, config)
        observed = smoothing.accepted
        return BallPointsOutput(
            row.camera_id, inputs.source_size_wh, row.frame_indices.copy(),
            np.where(observed[:, None], smoothing.coordinates, 0), scores, observed.copy(), smoothing,
            BallSelectionDiagnostics(method, table, choice.indices, choice.indices + 1, choice.indices > 0,
                                     choice.reason, before_loess, inputs.timestamps_s, choice.search, choice.track_start),
        )
