"""Global-timeline math shared by Clip Studio and the exporter.

All functions use the project-wide sync convention
``local_time = global_time + offset_sec`` (see :mod:`.project`).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass


def source_frame_index(
    global_sec: float,
    *,
    offset_sec: float,
    fps: float,
    frame_count: int,
) -> int | None:
    """Map a global time to the nearest source frame index.

    Returns:
        The nearest frame index, or ``None`` when the global time falls
        outside the source's coverage.
    """
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    if frame_count < 0:
        raise ValueError(f"frame_count must be non-negative, got {frame_count}")
    index = round((global_sec + offset_sec) * fps)
    if 0 <= index < frame_count:
        return index
    return None


@dataclass(frozen=True)
class ExportFrameGrid:
    """One output frame axis shared by all cuts of a synchronized interval."""

    origin_sec: float
    fps: float

    def frame(self, seconds: float) -> int:
        return round((seconds - self.origin_sec) * self.fps)

    def time(self, frame: int) -> float:
        return self.origin_sec + frame / self.fps

    def source_frame(self, frame: int, offset_sec: float, source_fps: float) -> int:
        if source_fps == self.fps:
            # A half-frame sync offset must resolve the same way at every cut.
            return round((self.origin_sec + offset_sec) * source_fps) + frame
        return round((self.time(frame) + offset_sec) * source_fps)


def source_coverage_sec(
    *, offset_sec: float, duration_sec: float
) -> tuple[float, float]:
    """Global interval ``[start, end]`` covered by a source."""
    if duration_sec < 0:
        raise ValueError(f"duration_sec must be non-negative, got {duration_sec}")
    return (-offset_sec, duration_sec - offset_sec)


def timeline_extent_sec(
    coverages: Iterable[tuple[float, float]],
) -> tuple[float, float]:
    """Union extent of all source coverages on the global timeline."""
    coverage_list = list(coverages)
    if not coverage_list:
        raise ValueError("coverages must contain at least one interval")
    return (
        min(start for start, _ in coverage_list),
        max(end for _, end in coverage_list),
    )


__all__ = [
    "ExportFrameGrid",
    "source_coverage_sec",
    "source_frame_index",
    "timeline_extent_sec",
]
