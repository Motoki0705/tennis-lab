"""Ball supervision derived from source facts, independent of storage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from src.tasks.ball_detection.data.datasets.contracts import Coordinate, inside
from src.tasks.ball_detection.data.datasets.observations import (
    excluded_by_review,
    unidentified_balls,
)
from src.tasks.ball_detection.data.datasets.reader import BallSample

Policy = Literal["observed_only", "observed_and_interpolated", "located"]
# LATTE-MV positions are automatic reconstructions and its only supervision; selecting
# it requires stating that they are used as positives. Leave it out to not use them.
PseudoLabels = Literal["positive"]
# A frame without a ball is not a reviewed empty frame in these sources.
_WITHOUT_NEGATIVES = frozenset({"meiji", "tta", "tthq", "ball_yolo", "latte_mv"})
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


def preview_pseudo_labels(dataset: str) -> PseudoLabels | None:
    """Previews draw the recorded LATTE-MV positions; training states its own decision."""
    return "positive" if dataset == "latte_mv" else None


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
    sample: BallSample,
    *,
    entry: Entry,
    policy: Policy,
    endpoints: bool,
    pseudo_labels: PseudoLabels | None,
) -> Teacher:
    """Only training can opt into estimates. Evaluation always refers to observations.

    Meiji 4cam and the external releases map endpoint to endpoint. Earlier
    recordings use a width ratio and may have stored coordinates between the last
    pixel centre and the edge.
    LATTE-MV pseudo labels are positives only when ``pseudo_labels`` says so,
    in every split; any other value is an error. Ball-YOLO boxes do not tell
    which of several balls is in play, so a frame with several boxes is masked.
    """
    allowed = _KINDS[policy]
    if entry not in ("temporal", "convnext"):
        raise ValueError(f"Unknown training entry: {entry}")
    if sample.dataset == "latte_mv":
        if pseudo_labels != "positive":
            raise ValueError(
                f"LATTE-MV pseudo labels need pseudo_labels='positive', got {pseudo_labels!r}"
            )
    elif pseudo_labels is not None:
        raise ValueError(f"pseudo_labels applies to LATTE-MV, not {sample.dataset}")
    balls = sample.balls
    if (
        not sample.annotated
        or sample.reviewed is False
        or excluded_by_review(sample)
        or unidentified_balls(sample)
    ):
        return _MASKED
    if entry == "temporal" and (not sample.is_target or len(balls) > 1):
        return _MASKED
    if not balls:
        if sample.dataset == "web":
            if sample.notes is None:
                raise ValueError("Web empty-frame evidence requires notes")
            if entry == "temporal" and sample.notes.strip():
                return _MASKED
        elif sample.dataset == "tracknet":
            if sample.absence_reason != "not_visible":
                return _MASKED
        elif sample.dataset in _WITHOUT_NEGATIVES:
            return _MASKED
        else:
            raise ValueError(f"No empty-frame rule for {sample.dataset}")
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
