"""Ball supervision derived from source facts, independent of storage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from src.tasks.ball_detection.data.datasets.contracts import Coordinate, inside
from src.tasks.ball_detection.data.datasets.observations import excluded_by_review
from src.tasks.ball_detection.data.datasets.reader import BallSample

Policy = Literal["observed_only", "observed_and_interpolated", "located"]
Entry = Literal["temporal", "convnext"]
_KINDS = {
    "observed_only": {"observed"},
    "observed_and_interpolated": {"observed", "interpolated"},
    "located": {
        "observed",
        "interpolated",
        "occlusion_estimated",
        "candidate_supported",
        "estimated",
    },
}


@dataclass(frozen=True, slots=True)
class Teacher:
    points: tuple[Coordinate, ...]
    heatmap: Literal["positive", "negative", "masked"]
    observed_xy: Coordinate | None
    absence: Literal["reviewed_empty", "out_of_frame"] | None = None

    @property
    def position_valid(self) -> bool:
        return len(self.points) == 1

    @property
    def position_weight(self) -> float:
        return float(self.position_valid)

    @property
    def heatmap_weight(self) -> float:
        return float(self.heatmap != "masked")


_MASKED = Teacher((), "masked", None)
_EMPTY = Teacher((), "negative", None, "reviewed_empty")
_OUT = Teacher((), "negative", None, "out_of_frame")


def teacher(
    sample: BallSample, *, entry: Entry, policy: Policy, endpoints: bool
) -> Teacher:
    """Only training can opt into estimates. Evaluation always refers to observations.

    Meiji 4cam maps endpoint to endpoint. Earlier recordings use a width ratio
    and may have stored coordinates between the last pixel centre and the edge.
    """
    allowed = _KINDS[policy]
    if entry not in ("temporal", "convnext"):
        raise ValueError(f"Unknown training entry: {entry}")
    balls = sample.balls
    if not sample.annotated or sample.reviewed is False or excluded_by_review(sample):
        return _MASKED
    if entry == "temporal" and (not sample.is_target or len(balls) > 1):
        return _MASKED
    if not balls:
        if sample.dataset == "web":
            if sample.notes is None:
                raise ValueError("Web empty-frame evidence requires notes")
            if entry == "temporal" and sample.notes.strip():
                return _MASKED
        elif sample.dataset != "tracknet" or sample.absence_reason != "not_visible":
            return _MASKED
        return _EMPTY
    points = []
    for ball in balls:
        if ball.kind == "out_of_frame":
            continue
        if (
            ball.kind not in allowed
            or (sample.split != "train" and ball.kind != "observed")
            or ball.xy_image is None
            or ball.reported_visibility == "out_of_frame"
            or not inside(ball.xy_image, sample.image_size, pixel_centers=endpoints)
        ):
            return _MASKED
        points.append(ball.xy_image)
    if not points:
        return _OUT
    observed = points[0] if len(balls) == 1 and balls[0].kind == "observed" else None
    return Teacher(tuple(points), "positive", observed)
