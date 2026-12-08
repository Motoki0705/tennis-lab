"""Global-timeline math shared by Human Annotation and the exporter.

All functions use the project-wide sync convention
``local_time = global_time + offset_sec`` (see :mod:`.project`).
"""

from __future__ import annotations

from collections.abc import Iterable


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
    "source_coverage_sec",
    "source_frame_index",
    "timeline_extent_sec",
]
