"""Camera-local candidate selection on the full detector timeline."""

from dataclasses import dataclass
from enum import IntEnum
from typing import Literal

import numpy as np
from numpy.typing import NDArray

BallPointsMethod = Literal["current", "wasb", "tracklet_dp"]


class CandidateOrigin(IntEnum):
    MISSING = 0
    ARGMAX = 1
    LOCAL_PEAK = 2


class SelectionReason(IntEnum):
    NO_CANDIDATE = 0
    BELOW_THRESHOLD = 1
    LINEAR_GATE = 2
    CONSENSUS_REJECTED = 3
    CURRENT_ACCEPTED = 4
    CURRENT_RESTORED_TURN = 5
    WASB_INITIALIZED = 6
    WASB_REACQUIRED = 7
    WASB_GATE_ACCEPTED = 8
    WASB_GATE_REJECTED = 9
    TRACKLET_NULL = 10
    TRACKLET_START = 11
    TRACKLET_REACQUIRED = 12
    TRACKLET_SUPPORT = 13
    TRACKLET_CONTINUATION = 14
    TRACKLET_GAP = 15
    TRACKLET_TURN = 16


def validate_timestamps(timestamps_s: NDArray[np.float64], num_frames: int) -> None:
    if (timestamps_s.shape != (num_frames,) or timestamps_s.dtype != np.float64
            or not np.isfinite(timestamps_s).all() or np.any(np.diff(timestamps_s) <= 0)):
        raise ValueError("Candidate selection requires strictly increasing float64 source timestamps in seconds")


@dataclass(frozen=True)
class BallCandidateSet:
    """Pre-threshold candidates in source pixels. Slot 0 is always the raw argmax."""

    uv_px: NDArray[np.float32]
    scores: NDArray[np.float32]
    origin: NDArray[np.uint8]  # CandidateOrigin
    eligible: NDArray[np.bool_]
    local_peak_slot: NDArray[np.int64]  # index in the saved evidence; -1 for argmax/missing
    nms_top1_available: NDArray[np.bool_]
    nms_top1_matches_argmax: NDArray[np.bool_]  # same native cell

    def __post_init__(self) -> None:
        if self.scores.ndim != 2 or self.scores.shape[1] not in (1, 8):
            raise ValueError("Candidate selection requires one or eight slots per frame")
        n, k = self.scores.shape
        for array, shape, dtype in (
            (self.uv_px, (n, k, 2), np.float32), (self.scores, (n, k), np.float32),
            (self.origin, (n, k), np.uint8), (self.eligible, (n, k), np.bool_),
            (self.local_peak_slot, (n, k), np.int64),
            (self.nms_top1_available, (n,), np.bool_), (self.nms_top1_matches_argmax, (n,), np.bool_),
        ):
            if array.shape != shape or array.dtype != dtype:
                raise ValueError("Candidate array shape/dtype mismatch")
        if np.any(self.origin[:, 0] > CandidateOrigin.ARGMAX) or np.any(
            (self.origin[:, 1:] != CandidateOrigin.MISSING) & (self.origin[:, 1:] != CandidateOrigin.LOCAL_PEAK)
        ):
            raise ValueError("Candidate 0 is reserved for argmax and later slots for local peaks")
        valid = self.valid
        if (np.any(valid[:, 1:] & ~valid[:, :-1]) or np.any(self.eligible & ~valid)
                or np.any(self.scores[:, 1:] > self.scores[:, :-1])):
            raise ValueError("Candidates must be packed in descending score order")
        local = self.origin == CandidateOrigin.LOCAL_PEAK
        if np.any(self.local_peak_slot[local] < 0) or np.any(self.local_peak_slot[~local] != -1):
            raise ValueError("Local candidates require an original evidence slot")
        if (not np.isfinite(self.uv_px).all() or not np.isfinite(self.scores).all()
                or np.any(self.scores[valid] <= 0) or np.any(self.scores > 1)
                or np.any(self.uv_px[~valid] != 0) or np.any(self.scores[~valid] != 0)):
            raise ValueError("Invalid or nonzero missing candidate data")
        if np.any(self.nms_top1_matches_argmax & ~(self.nms_top1_available & valid[:, 0])):
            raise ValueError("An NMS match requires both peaks")

    @property
    def valid(self) -> NDArray[np.bool_]:
        return self.origin != CandidateOrigin.MISSING


@dataclass
class TrackletSearchCounts:
    local_proposals: int = 0
    local_motion_rejected: int = 0
    beam_pruned: int = 0
    tracklets_pruned: int = 0
    tracklets_retained: int = 0
    max_tracklets_at_end: int = 0
    transition_pairs: int = 0
    transition_motion_rejected: int = 0
    transitions_pruned: int = 0
    transitions_retained: int = 0
    max_transitions_at_tracklet: int = 0


@dataclass(frozen=True)
class CandidateSelection:
    indices: NDArray[np.int64]  # -1 for null
    reason: NDArray[np.uint8]
    search: TrackletSearchCounts | None = None
    track_start: NDArray[np.bool_] | None = None  # First observation of each selected track.


def missing_reasons(candidates: BallCandidateSet) -> NDArray[np.uint8]:
    """Initial reasons before a temporal strategy accepts or rejects candidates."""
    return np.where(candidates.valid.any(axis=1), SelectionReason.BELOW_THRESHOLD,
                    SelectionReason.NO_CANDIDATE).astype(np.uint8)
